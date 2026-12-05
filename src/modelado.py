"""Utilidades de modelación EV3: datos, pipelines sin fuga, validación agrupada y métricas.

Todo el aprendizaje (vocabulario de géneros, escalado, PCA, codificación) ocurre DENTRO del
pipeline, por lo que cada fold lo ajusta solo con su parte de entrenamiento.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MultiLabelBinarizer, OneHotEncoder, StandardScaler

from src.pipeline import (FEATURES_BIN, FEATURES_CAT, FEATURES_SCALE, FEATURES_TEXT_BIN,
                          FEATURES_TEXT_NUM, aplicar_transformaciones)

SEED = 42
COL_GENERO = "track_genre"
FEATURES_NUM = FEATURES_SCALE + FEATURES_TEXT_NUM
FEATURES_BASE = FEATURES_NUM + FEATURES_CAT + FEATURES_BIN + FEATURES_TEXT_BIN
FEATURES_AUDIO = ["danceability", "energy", "loudness", "valence", "tempo", "acousticness",
                  "speechiness_log", "instrumentalness_log", "liveness_log", "duration_ms_log"]
COLUMNAS_X = FEATURES_BASE + [COL_GENERO]


# ------------------------------------------------------------------ datos
def _umbral(root):
    meta = json.loads((Path(root) / "data/processed/preparacion.json").read_text())
    return meta["threshold_train_p80"]


def cargar_train(root="."):
    """raw_train transformado con el P80 fijo de train. Incluye song_key (grupos) y track_genre."""
    raw = pd.read_csv(Path(root) / "data/raw/train/raw_train.csv")
    df, _ = aplicar_transformaciones(raw, threshold=_umbral(root))
    return df.reset_index(drop=True)


def cargar_test(root="."):
    """raw_test con las mismas transformaciones fijas. Usar SOLO en la evaluación final (05)."""
    raw = pd.read_csv(Path(root) / "data/raw/test/raw_test.csv")
    df, _ = aplicar_transformaciones(raw, threshold=_umbral(root))
    return df.reset_index(drop=True)


# ------------------------------------------------------------------ transformadores
class GeneroMultiHot(BaseEstimator, TransformerMixin):
    """Multi-hot de géneros (separados por '|'). El vocabulario se aprende en fit; los géneros
    desconocidos al transformar se ignoran (vector cero)."""

    def fit(self, X, y=None):
        self.mlb_ = MultiLabelBinarizer().fit(pd.Series(np.ravel(X)).str.split("|"))
        return self

    def transform(self, X):
        conocidos = set(self.mlb_.classes_)
        listas = pd.Series(np.ravel(X)).str.split("|").map(lambda g: [x for x in g if x in conocidos])
        return self.mlb_.transform(listas).astype(np.float32)

    def get_feature_names_out(self, input_features=None):
        return np.array(["genre_" + g for g in self.mlb_.classes_])


class ClusterOneHot(BaseEstimator, TransformerMixin):
    """K-Means (no supervisado) sobre las variables de audio; entrega el segmento como one-hot.
    Escalado y centroides se aprenden solo con el fold de entrenamiento."""

    def __init__(self, k=5, seed=SEED):
        self.k = k
        self.seed = seed

    def fit(self, X, y=None):
        self.esc_ = StandardScaler().fit(X)
        self.km_ = KMeans(n_clusters=self.k, n_init=5, random_state=self.seed).fit(self.esc_.transform(X))
        return self

    def transform(self, X):
        return np.eye(self.k, dtype=np.float32)[self.km_.predict(self.esc_.transform(X))]

    def get_feature_names_out(self, input_features=None):
        return np.array([f"segmento_{i}" for i in range(self.k)])


def _bloque_genero(representacion, k_pca):
    if representacion == "sin_genero":
        return None
    if representacion == "completo":
        return GeneroMultiHot()
    if representacion == "pca":
        return Pipeline([("mh", GeneroMultiHot()), ("pca", PCA(n_components=k_pca, random_state=SEED))])
    raise ValueError(representacion)


def preprocesador(representacion="completo", k_pca=10, k_cluster=0):
    bloques = [
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("esc", StandardScaler())]), FEATURES_NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), FEATURES_CAT),
        ("bin", "passthrough", FEATURES_BIN + FEATURES_TEXT_BIN),
    ]
    g = _bloque_genero(representacion, k_pca)
    if g is not None:
        bloques.append(("genero", g, COL_GENERO))
    if k_cluster:
        bloques.append(("segmento", ClusterOneHot(k_cluster), FEATURES_AUDIO))
    return ColumnTransformer(bloques, verbose_feature_names_out=False)


def crear_pipeline(estimador, representacion="completo", k_pca=10, k_cluster=0):
    return Pipeline([("prep", preprocesador(representacion, k_pca, k_cluster)), ("modelo", estimador)])


# ------------------------------------------------------------------ validación
def folds_agrupados(df, n_splits=5, seed=SEED):
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(cv.split(df, df["hit"], groups=df["song_key"]))


def lift_k(y, p, frac=0.10):
    y = np.asarray(y)
    if np.ptp(np.asarray(p)) == 0:       # puntuación constante: no hay ordenación informativa
        return 1.0
    k = max(1, int(np.ceil(frac * len(y))))
    orden = np.argsort(-np.asarray(p), kind="stable")[:k]
    return float(y[orden].mean() / y.mean())


def precision_k(y, p, frac=0.10):
    y = np.asarray(y)
    if np.ptp(np.asarray(p)) == 0:
        return float(y.mean())
    k = max(1, int(np.ceil(frac * len(y))))
    orden = np.argsort(-np.asarray(p), kind="stable")[:k]
    return float(y[orden].mean())


def metricas(y, p):
    return {"auc": roc_auc_score(y, p), "ap": average_precision_score(y, p),
            "lift10": lift_k(y, p), "prec10": precision_k(y, p)}


def evaluar_cv(estimador, df, folds, representacion="completo", k_pca=10, k_cluster=0, devolver_oof=False):
    """CV agrupada manual: métricas de validación y de train por fold, tiempos y latencia."""
    filas, oof = [], np.full(len(df), np.nan)
    X, y = df[COLUMNAS_X], df["hit"].to_numpy()
    for i, (a, b) in enumerate(folds):
        pipe = crear_pipeline(clone(estimador), representacion, k_pca, k_cluster)
        t0 = time.perf_counter(); pipe.fit(X.iloc[a], y[a]); t_fit = time.perf_counter() - t0
        t0 = time.perf_counter(); pv = pipe.predict_proba(X.iloc[b])[:, 1]; t_pred = time.perf_counter() - t0
        pt = pipe.predict_proba(X.iloc[a])[:, 1]
        m = metricas(y[b], pv)
        m.update({"fold": i, "auc_train": roc_auc_score(y[a], pt), "t_fit_s": t_fit,
                  "lat_ms_por_1000": 1000 * t_pred / len(b) * 1000})
        m["gap_auc"] = m["auc_train"] - m["auc"]
        filas.append(m)
        oof[b] = pv
    tabla = pd.DataFrame(filas)
    return (tabla, oof) if devolver_oof else tabla


def resumen_cv(tabla, columnas=("auc", "ap", "lift10", "prec10", "gap_auc", "t_fit_s", "lat_ms_por_1000")):
    return pd.Series({f"{c}_{s}": getattr(tabla[c], s)(**({"ddof": 1} if s == "std" else {}))
                      for c in columnas for s in ("mean", "std")})


# ------------------------------------------------------------------ catálogo de modelos
def modelo_base(nombre, **params):
    """Modelo con semilla y paralelismo fijos; `params` sobrescribe hiperparámetros."""
    from sklearn.dummy import DummyClassifier
    from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.tree import DecisionTreeClassifier
    fabricas = {
        "Dummy": lambda: DummyClassifier(strategy="prior"),
        "LogisticRegression": lambda: LogisticRegression(max_iter=1000),
        "DecisionTree": lambda: DecisionTreeClassifier(random_state=SEED),
        "RandomForest": lambda: RandomForestClassifier(n_estimators=150, n_jobs=2, random_state=SEED),
        "ExtraTrees": lambda: ExtraTreesClassifier(n_estimators=150, n_jobs=2, random_state=SEED),
        "HistGradientBoosting": lambda: HistGradientBoostingClassifier(random_state=SEED),
    }
    return fabricas[nombre]().set_params(**params)


class MezclaPromedio(BaseEstimator, ClassifierMixin):
    """Ensamble mixto: promedia las probabilidades de varios pipelines completos."""

    def __init__(self, pipelines=None):
        self.pipelines = pipelines

    def fit(self, X, y):
        self.ajustados_ = [clone(p).fit(X, y) for p in self.pipelines]
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        return np.mean([p.predict_proba(X) for p in self.ajustados_], axis=0)

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


MIEMBROS_MIXTO = ["RandomForest", "ExtraTrees", "HistGradientBoosting"]


def construir_modelo_final(nombre, mejores, representacion="completo", k_pca=10, k_cluster=0):
    """Pipeline (o mezcla) sin ajustar, con los hiperparámetros optimizados del notebook 04."""
    if nombre == "EnsambleMixto":
        return MezclaPromedio([crear_pipeline(modelo_base(m, **mejores[m]), representacion, k_pca, k_cluster)
                               for m in MIEMBROS_MIXTO])
    return crear_pipeline(modelo_base(nombre, **mejores[nombre]), representacion, k_pca, k_cluster)

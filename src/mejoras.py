"""Funciones de apoyo para las ampliaciones pedidas en la revisión parcial (EFT); se usan desde los notebooks 03 y 05.

Parte A (usa solo tablas ya generadas; no necesita el dataset):
    matriz_confusion_desde_politicas, graficar_matriz_confusion, graficar_pca_acumulada
Parte B (necesita data/processed y data/raw; reentrena modelos):
    varianza_pca_completa, ap_vs_componentes, sensibilidad_umbral_hit,
    ap_svd_vs_pca, comparar_distancias_kmeans, comparar_eda_train_vs_todo, graficar_eda_cifras,
    graficar_eda_correlaciones, graficar_eda_train_vs_todo, graficar_correlaciones_hit, graficar_pares_colineales,
    graficar_busqueda_hiperparametros
Las funciones que ajustan varios modelos independientes (ap_vs_componentes, sensibilidad_umbral_hit,
ap_svd_vs_pca) aceptan n_jobs: reparten esas tareas entre procesos (ver src/config_recursos.py).
El número de trabajadores solo cambia el tiempo, no las métricas.
"""
import numpy as np
from matplotlib.lines import Line2D
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, normalize

from src import graficos as gr
from src.modelado import (COL_GENERO, COLUMNAS_X, FEATURES_AUDIO, FEATURES_BIN, FEATURES_CAT,
                          FEATURES_NUM, FEATURES_TEXT_BIN, SEED, GeneroMultiHot, crear_pipeline,
                          evaluar_cv, folds_agrupados, metricas, modelo_base, resumen_cv)


# ====================================================================== PARTE A
def _paralelo(tareas, n_jobs=1):
    """Ejecuta tareas independientes (funciones sin argumentos) y devuelve sus resultados en orden.
    Con n_jobs=1 corre todo en este proceso. Con más, cada proceso limita sus hilos internos
    (OpenMP/BLAS) a las CPU que le tocan, para no saturar el equipo con procesos x hilos."""
    n = max(1, min(int(n_jobs), len(tareas)))
    if n == 1:
        return [t() for t in tareas]
    from joblib import Parallel, delayed
    from threadpoolctl import threadpool_limits
    from src.config_recursos import _cpu_disponibles
    hilos = max(1, _cpu_disponibles() // n)

    def correr(tarea):
        with threadpool_limits(limits=hilos):
            return tarea()
    return Parallel(n_jobs=n)(delayed(correr)(t) for t in tareas)


def matriz_confusion_desde_politicas(politicas, n_total, tasa_hit):
    """Reconstruye VP, FP, FN y VN del test a partir de la tabla de políticas de decisión
    (promocionadas_%, precision, recall). Devuelve un DataFrame con una fila por política."""
    n_hits = int(round(n_total * tasa_hit))
    filas = []
    for _, r in politicas.iterrows():
        prom = int(round(r["promocionadas_%"] / 100 * n_total))
        vp = int(round(r["precision"] * prom))
        fp, fn = prom - vp, n_hits - vp
        vn = n_total - vp - fp - fn
        if abs(vp / n_hits - r["recall"]) > 1e-3:       # coherencia con el recall publicado
            raise ValueError(f"La matriz reconstruida no coincide con el recall de '{r['politica']}'")
        filas.append({"politica": r["politica"], "VP": vp, "FP": fp, "FN": fn, "VN": vn})
    return pd.DataFrame(filas)


def _color_texto(rgba):
    """Negro o blanco, el que tenga mayor contraste con el color de fondo de la celda."""
    def lin(c): return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    lum = 0.2126 * lin(rgba[0]) + 0.7152 * lin(rgba[1]) + 0.0722 * lin(rgba[2])
    return "black" if (lum + 0.05) / 0.05 >= 1.05 / (lum + 0.05) else "white"


def graficar_matriz_confusion(cm, nombre="20_matriz_confusion.png"):
    """Una matriz por política: filas = realidad, columnas = decisión del modelo.
    Números grandes y color de texto con contraste automático, para que se lean al proyectarlos."""
    cmap = plt.get_cmap("Greens")
    fig, axes = plt.subplots(1, len(cm), figsize=(7.2 * len(cm), 7), layout="constrained")
    axes = np.atleast_1d(axes)
    for ax, (_, r) in zip(axes, cm.iterrows()):
        m = np.array([[r.VP, r.FN], [r.FP, r.VN]])
        frac = m / m.sum(axis=1, keepdims=True)
        ax.imshow(frac, cmap=cmap, vmin=0, vmax=1.5)          # vmax > 1: los verdes oscuros no tapan el texto
        for i in range(2):
            for j in range(2):
                col = _color_texto(cmap(frac[i, j] / 1.5))
                ax.text(j, i - 0.07, f"{m[i, j]:,}".replace(",", "."), ha="center", va="center",
                        fontsize=30, fontweight="bold", color=col)
                ax.text(j, i + 0.17, f"{frac[i, j]:.0%} de la fila", ha="center", va="center", fontsize=16, color=col)
        ax.set_xticks([0, 1], ["promocionada", "no promocionada"], fontsize=16)
        ax.set_yticks([0, 1], ["hit real", "no hit real"], fontsize=16)
        ax.set_xlabel("decisión del modelo", fontsize=16)
        ax.set_title(r.politica, fontsize=19, pad=12)
        for lado in ax.spines.values(): lado.set_visible(False)
    fig.suptitle("Matriz de confusión en test (18.034 canciones)", fontsize=22)
    gr._save(fig, nombre)


def componentes_para_varianza(tabla, umbral):
    """Menor número de componentes cuya varianza acumulada llega al umbral (p. ej. 0,95)."""
    return int(tabla.loc[tabla.acumulada >= umbral, "componente"].iloc[0])


def graficar_pca_acumulada(tabla, nombre="21_pca_varianza_acumulada.png", cortes=(10, 40), umbrales=()):
    """Varianza por componente (barras) y acumulada (línea).
    Los cortes (n.º de componentes) y los umbrales (p. ej. 0,95) se marcan sobre la curva con un punto y
    se listan en un cuadro de texto, para que ninguna etiqueta se pise con otra."""
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    ax.bar(tabla.componente, tabla.varianza, color=gr.SPOTIFY_GREEN, alpha=.6, label="por componente")
    ax.set(xlabel="número de componentes", ylabel="varianza explicada por componente")
    ax2 = ax.twinx()
    ax2.plot(tabla.componente, tabla.acumulada, color=gr.RED, marker="o", ms=3, label="acumulada")
    ax2.set(ylabel="varianza acumulada", ylim=(0, 1))
    marcas = []
    for c in cortes:
        v = float(tabla.loc[tabla.componente == c, "acumulada"].iloc[0])
        ax2.plot([c], [v], marker="o", ms=8, mfc="none", mec="black", mew=1.2)
        marcas.append((c, v, "o"))
    for u in umbrales:
        n = componentes_para_varianza(tabla, u)
        ax2.plot([n], [u], marker="D", ms=7, mfc="none", mec="black", mew=1.2)
        marcas.append((n, u, "D"))
    if marcas:
        # una sola leyenda, mismo formato en todas las filas: "N comp. → X % de varianza"
        marcas.sort(key=lambda m: m[0])
        handles = [Line2D([], [], ls="", marker=m, ms=7, mfc="none", mec="black", mew=1.2,
                          label=f"{n:>3} comp. → {v:.1%} de la varianza") for n, v, m in marcas]
        ax2.legend(handles=handles, loc="upper left", bbox_to_anchor=(.08, .98), fontsize=8.5,
                   title="○ corte fijo   ◇ umbral de varianza", title_fontsize=8.5, frameon=True, framealpha=.95,
                   prop={"family": "monospace", "size": 8.5})
    ax.set_title("PCA de géneros: varianza explicada y acumulada")
    gr._save(fig, nombre)


# ====================================================================== PARTE B
def varianza_pca_completa(df):
    """PCA del multi-hot de géneros con TODOS los componentes (para decidir dónde cortar)."""
    mh = GeneroMultiHot().fit_transform(df[[COL_GENERO]])
    p = PCA(random_state=SEED).fit(mh)
    return pd.DataFrame({"componente": np.arange(1, len(p.explained_variance_ratio_) + 1),
                         "varianza": p.explained_variance_ratio_,
                         "acumulada": np.cumsum(p.explained_variance_ratio_)})


def ap_vs_componentes(df, folds, ks=(5, 10, 20, 40, 60, 80), estimador=None, n_jobs=1):
    """AP/AUC en CV agrupada según el número de componentes del PCA (más la referencia 'completo').
    Cada número de componentes es una tarea independiente: con n_jobs > 1 se reparten entre procesos."""
    est = estimador if estimador is not None else modelo_base("HistGradientBoosting")

    def una(k):
        if k is None:
            r = resumen_cv(evaluar_cv(est, df, folds, "completo"), ("auc", "ap"))
            return {"representacion": "completo", "n_componentes": np.nan, **r.to_dict()}
        r = resumen_cv(evaluar_cv(est, df, folds, "pca", k_pca=k), ("auc", "ap"))
        return {"representacion": f"pca_{k}", "n_componentes": k, **r.to_dict()}
    return pd.DataFrame(_paralelo([lambda k=k: una(k) for k in (*ks, None)], n_jobs))


def sensibilidad_umbral_hit(df, percentiles=(0.70, 0.80, 0.90), estimador=None, n_splits=3, n_jobs=1):
    """¿Hasta qué punto llamamos 'popular'? Repite la evaluación con otros cortes de popularidad.
    El umbral se calcula con el entrenamiento y los pliegues se rehacen para cada corte.
    Cada corte es una tarea independiente: con n_jobs > 1 se reparten entre procesos."""
    est = estimador if estimador is not None else modelo_base("HistGradientBoosting")

    def uno(p):
        umbral = float(df["popularity"].quantile(p))
        d = df.assign(hit=(df["popularity"] >= umbral).astype(int))
        r = resumen_cv(evaluar_cv(est, d, folds_agrupados(d, n_splits=n_splits), "completo"),
                       ("auc", "ap", "lift10", "prec10"))
        return {"percentil": p, "umbral_popularidad": umbral, "tasa_hit": d.hit.mean(), **r.to_dict()}
    return pd.DataFrame(_paralelo([lambda p=p: uno(p) for p in percentiles], n_jobs))


def _preprocesador_svd(k):
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("esc", StandardScaler())]), FEATURES_NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), FEATURES_CAT),
        ("bin", "passthrough", FEATURES_BIN + FEATURES_TEXT_BIN),
        ("genero", Pipeline([("mh", GeneroMultiHot()), ("svd", TruncatedSVD(n_components=k, random_state=SEED))]), COL_GENERO),
    ], verbose_feature_names_out=False)


def svd_pca_por_fold(df, folds, ks=(20, 40), estimador=None, n_jobs=1):
    """Alternativa a PCA: SVD truncado (no centra los datos, trabaja directo sobre el multi-hot).
    Devuelve el AUC y el AP de cada pliegue para cada (método, componentes), con los mismos pliegues
    para ambos métodos (permite comparar pareado). Cada par es una tarea: con n_jobs > 1 se reparten."""
    est = estimador if estimador is not None else modelo_base("HistGradientBoosting")

    def una(k, nombre):
        filas = []
        for n, (a, b) in enumerate(folds, 1):
            pipe = crear_pipeline(est, "pca", k) if nombre == "pca" else Pipeline(
                [("prep", _preprocesador_svd(k)), ("modelo", est)])
            pipe = pipe.fit(df[COLUMNAS_X].iloc[a], df["hit"].to_numpy()[a])
            m = metricas(df["hit"].to_numpy()[b], pipe.predict_proba(df[COLUMNAS_X].iloc[b])[:, 1])
            filas.append({"metodo": nombre, "n_componentes": k, "fold": n, "auc": m["auc"], "ap": m["ap"]})
        return filas
    tareas = [lambda k=k, n=n: una(k, n) for k in ks for n in ("pca", "svd")]
    return pd.DataFrame([f for filas in _paralelo(tareas, n_jobs) for f in filas])


def resumen_svd_pca(detalle):
    """Promedio y desviación entre pliegues de cada (método, componentes)."""
    g = detalle.groupby(["n_componentes", "metodo"], sort=False)
    r = g.agg(auc_mean=("auc", "mean"), ap_mean=("ap", "mean"), ap_std=("ap", lambda x: x.std(ddof=1))).reset_index()
    return r[["metodo", "n_componentes", "auc_mean", "ap_mean", "ap_std"]]


def comparacion_pareada(detalle):
    """SVD menos PCA pliegue por pliegue (mismos pliegues): diferencia media y su desviación,
    en cuántos pliegues gana el SVD y p-valor de la prueba t pareada (con pocos pliegues es orientativo)."""
    from scipy.stats import ttest_rel
    filas = []
    for k, d in detalle.groupby("n_componentes", sort=False):
        p = d[d.metodo == "pca"].sort_values("fold").ap.to_numpy()
        v = d[d.metodo == "svd"].sort_values("fold").ap.to_numpy()
        dif = v - p
        filas.append({"n_componentes": k, "dif_ap_media": dif.mean(), "dif_ap_std": dif.std(ddof=1),
                      "pliegues_donde_gana_svd": int((dif > 0).sum()), "pliegues": len(dif),
                      "p_valor_t_pareada": float(ttest_rel(v, p).pvalue)})
    return pd.DataFrame(filas)


def graficar_svd_vs_pca(detalle, nombre="23_svd_vs_pca.png"):
    """Barras agrupadas: AP promedio de PCA y SVD por número de componentes, con el valor sobre cada barra
    y, bajo cada grupo, en cuántos pliegues gana el SVD (los pliegues son los mismos para ambos).
    El eje parte de un valor cercano al mínimo para que se vea una diferencia de milésimas."""
    mu = detalle.pivot_table(index="n_componentes", columns="metodo", values="ap")
    p = detalle.pivot_table(index=["n_componentes", "fold"], columns="metodo", values="ap")
    gana = (p["svd"] > p["pca"]).groupby("n_componentes").agg(["sum", "count"])
    x = np.arange(len(mu)); w = .38
    fig, ax = plt.subplots(figsize=(7.5, 4.5), layout="constrained")
    for off, m, c in ((-w / 2, "pca", gr.RED), (w / 2, "svd", gr.SPOTIFY_GREEN)):
        b = ax.bar(x + off, mu[m], w, color=c, alpha=.9, label=m.upper())
        ax.bar_label(b, labels=[f"{v:.3f}" for v in mu[m]], padding=3, fontsize=9)
    ax.set_xticks(x, [f"{k} comp.\nSVD gana en {int(gana.loc[k, 'sum'])} de {int(gana.loc[k, 'count'])}" for k in mu.index])
    piso = np.floor((mu.min().min() - .006) * 100) / 100
    ax.set_ylim(piso, mu.max().max() + .006)
    ax.set(ylabel=f"AP promedio (el eje parte en {piso:.2f})")
    ax.set_title("SVD frente a PCA: AP promedio de la validación cruzada")
    ax.legend(loc="upper left")
    gr._save(fig, nombre)


def ap_svd_vs_pca(df, folds, ks=(20, 40), estimador=None, n_jobs=1):
    """Resumen (promedio y desviación entre pliegues) de svd_pca_por_fold."""
    return resumen_svd_pca(svd_pca_por_fold(df, folds, ks, estimador, n_jobs))


def comparar_distancias_kmeans(df, k=8, n_silueta=10000, seed=SEED):
    """K-Means con distancia euclidiana vs coseno (K-Means esférico: filas normalizadas a norma 1).
    Compara silueta (en su propia métrica), tasa de hit por segmento y acuerdo entre ambos (ARI)."""
    X = StandardScaler().fit_transform(df[FEATURES_AUDIO])
    Xc = normalize(X)
    l_euc = KMeans(k, n_init=5, random_state=seed).fit_predict(X)
    l_cos = KMeans(k, n_init=5, random_state=seed).fit_predict(Xc)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=min(n_silueta, len(X)), replace=False)
    filas = []
    for nombre, lab, metrica, M in (("euclidiana", l_euc, "euclidean", X), ("coseno", l_cos, "cosine", X)):
        tasas = df.groupby(lab).hit.mean()
        filas.append({"distancia": nombre, "k": k,
                      "silueta": silhouette_score(M[idx], lab[idx], metric=metrica),
                      "tasa_hit_min": tasas.min(), "tasa_hit_max": tasas.max(),
                      "ARI_vs_euclidiana": adjusted_rand_score(l_euc, lab)})
    return pd.DataFrame(filas)


# ====================================================================== PARTE C (piloto A/B)
def tamano_muestra_ab(p_control, p_experimento, alpha=0.05, potencia=0.80):
    """Canciones necesarias por grupo para detectar que la tasa de hit del grupo B (experimento)
    difiere de la del grupo A (control) con una prueba bilateral de dos proporciones (aprox. arcoseno)."""
    h = 2 * np.arcsin(np.sqrt(p_experimento)) - 2 * np.arcsin(np.sqrt(p_control))
    if h == 0:
        raise ValueError("Las tasas son iguales: no hay efecto que detectar.")
    return int(np.ceil(((norm.ppf(1 - alpha / 2) + norm.ppf(potencia)) / h) ** 2))


def tabla_tamano_muestra_ab(p_control, objetivos, alpha=0.05, potencia=0.80):
    return pd.DataFrame({"tasa_hit_control": p_control, "tasa_hit_experimento": list(objetivos),
                         "canciones_por_grupo": [tamano_muestra_ab(p_control, o, alpha, potencia) for o in objetivos]})


def comparar_eda_train_vs_todo(train_raw, test_raw):
    """Evidencia de que explorar solo train (EDA) no cambia las cifras frente a explorar todo el dataset.

    Recibe train y test crudos (salida de generar_split_raw) y devuelve una tabla indicador x {train, todo, diferencia}.
    Incluye umbral P80, % de hits, % de popularidad cero, % multigenero, asimetria de duration_ms (original y log1p)
    y la correlacion de cada variable de audio transformada con el hit. No entrena modelos.
    """
    from src.pipeline import aplicar_transformaciones
    dt, ut = aplicar_transformaciones(train_raw)
    da, ua = aplicar_transformaciones(pd.concat([train_raw, test_raw], ignore_index=True))
    cols = [c for c in da.columns if c.endswith("_log")] + [c for c in FEATURES_AUDIO if c in da.columns
                                                              and not f"{c}_log" in da.columns]

    def indicadores(d, u):
        out = {"filas": len(d), "umbral_p80": u, "hits_pct": d["hit"].mean() * 100,
               "popularidad_cero_pct": d["popularity"].eq(0).mean() * 100,
               "multigenero_pct": d["n_generos"].gt(1).mean() * 100,
               "asimetria_duration_ms": d["duration_ms"].skew(),
               "asimetria_duration_ms_log1p": d["duration_ms_log"].skew()}
        out.update({f"corr_hit_{c}": d[c].corr(d["hit"]) for c in cols})
        return pd.Series(out)

    tabla = pd.DataFrame({"train": indicadores(dt, ut), "todo": indicadores(da, ua)})
    tabla["diferencia"] = tabla["todo"] - tabla["train"]
    return tabla.rename_axis("indicador")


_VERDE, _GRIS = "#1DB954", "#8a8f98"


def graficar_eda_cifras(tabla, nombre="24_eda_cifras_train_vs_todo.png"):
    """Barras agrupadas con hits, popularidad cero y multigenero en train y en el dataset completo (etiquetas horizontales)."""
    porc = ["hits_pct", "popularidad_cero_pct", "multigenero_pct"]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    x, w = np.arange(len(porc)), 0.38
    for k, (col, c, et) in enumerate([("train", _VERDE, "Solo train"), ("todo", _GRIS, "Dataset completo")]):
        b = ax.bar(x + (k - .5) * w, tabla.loc[porc, col], w, color=c, label=et)
        ax.bar_label(b, labels=[f"{v:.1f} %".replace(".", ",") for v in tabla.loc[porc, col]], padding=3, fontsize=12)
    ax.set_xticks(x); ax.set_xticklabels(["Hits", "Popularidad 0", "Multigénero"], fontsize=13)
    ax.set_ylim(0, tabla.loc[porc].to_numpy().max() * 1.18); ax.set_ylabel("% de canciones", fontsize=12)
    ax.set_title("EDA con solo train frente al dataset completo", fontsize=14)
    ax.legend(loc="upper right", frameon=False, fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    gr._save(fig, nombre)


def graficar_eda_correlaciones(tabla, nombre="25_eda_correlaciones_train_vs_todo.png"):
    """Barras agrupadas con la correlacion de cada variable con el hit, en train y en el dataset completo."""
    corr = [i for i in tabla.index if i.startswith("corr_hit_")]
    nom = [i.replace("corr_hit_", "").replace("_log", " (log)") for i in corr]
    fig, ax = plt.subplots(figsize=(8, 5.2))
    y, w = np.arange(len(corr)), 0.38
    for k, (col, c, et) in enumerate([("train", _VERDE, "Solo train"), ("todo", _GRIS, "Dataset completo")]):
        ax.barh(y + (k - .5) * w, tabla.loc[corr, col], w, color=c, label=et)
    ax.set_yticks(y); ax.set_yticklabels(nom, fontsize=11); ax.invert_yaxis(); ax.axvline(0, color="black", lw=.8)
    dif = tabla.loc[corr, "diferencia"].abs().max()
    ax.set_xlabel("Correlación con el hit", fontsize=12)
    ax.set_title(f"Correlación con el hit (diferencia máxima {dif:.3f})".replace(".", ","), fontsize=14)
    ax.legend(loc="lower left", frameon=False, fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    gr._save(fig, nombre)


def graficar_eda_train_vs_todo(tabla):
    """Genera los dos graficos separados (cifras y correlaciones)."""
    graficar_eda_cifras(tabla)
    graficar_eda_correlaciones(tabla)


def _matriz_corr(corr):
    c = corr.copy()
    if c.columns[0].startswith("Unnamed") or c.columns[0] == "":
        c = c.set_index(c.columns[0])
    return c


def graficar_correlaciones_hit(corr, nombre="26_correlacion_con_hit.png"):
    """Barras horizontales con la correlacion de cada variable predictora con el hit, ordenadas por tamano.
    Recibe la matriz de correlaciones del EDA (tabla 07_correlaciones_train.csv). Muestra que ninguna pasa de |r| = 0,10."""
    c = _matriz_corr(corr)
    r = c["hit"].drop(["hit", "popularity"], errors="ignore")
    r = r.reindex(r.abs().sort_values(ascending=False).index)
    fig, ax = plt.subplots(figsize=(7.5, 6))
    colores = [_VERDE if v > 0 else "#d9534f" for v in r]
    ax.barh(range(len(r)), r.values, color=colores)
    ax.set_yticks(range(len(r))); ax.set_yticklabels(r.index, fontsize=11); ax.invert_yaxis()
    ax.axvline(0, color="black", lw=.8)
    lim = 0.15
    ax.set_xlim(-lim, lim)
    for x in (-0.10, 0.10):
        ax.axvline(x, color=_GRIS, ls="--", lw=1)
    ax.text(0.10, -0.9, "|r| = 0,10", ha="center", fontsize=10, color=_GRIS)
    ax.set_xlabel("Correlación con el hit (train)", fontsize=12)
    ax.set_title("Ninguna variable supera |r| = 0,10\n(r = coeficiente de correlación)", fontsize=14)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    gr._save(fig, nombre)


def graficar_pares_colineales(corr, n=6, nombre="27_pares_colineales.png"):
    """Barras con los n pares de variables predictoras mas correlacionadas entre si (colinealidad)."""
    c = _matriz_corr(corr).drop(index=["hit", "popularity"], errors="ignore").drop(columns=["hit", "popularity"], errors="ignore")
    pares = [(a, b, c.loc[a, b]) for i, a in enumerate(c.index) for b in c.columns[i + 1:]]
    pares = sorted(pares, key=lambda t: -abs(t[2]))[:n]
    fig, ax = plt.subplots(figsize=(7.5, 6))
    et = [f"{a} y\n{b}" for a, b, _ in pares]
    ax.barh(range(len(pares)), [v for *_, v in pares], color=[_VERDE if v > 0 else "#d9534f" for *_, v in pares])
    for k, (*_, v) in enumerate(pares):
        ax.text(v + (0.02 if v > 0 else -0.02), k, f"{v:.2f}".replace(".", ","), va="center", ha="left" if v > 0 else "right", fontsize=12)
    ax.set_yticks(range(len(pares))); ax.set_yticklabels(et, fontsize=10); ax.invert_yaxis()
    ax.axvline(0, color="black", lw=.8); ax.set_xlim(-1, 1)
    ax.set_xlabel("Correlación entre variables (train)", fontsize=12)
    ax.set_title("Variables muy correlacionadas entre sí", fontsize=14)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    gr._save(fig, nombre)


def graficar_busqueda_hiperparametros(busqueda, modelo="RandomForest", nombre="28_busqueda_hiperparametros.png"):
    """Barras con el AP de cada configuracion probada para un modelo (tabla 29_busqueda_resultados.csv), la elegida en verde.
    El eje parte de un valor fijo para que se vean las diferencias; el titulo del eje lo dice."""
    import ast
    d = busqueda[busqueda["modelo"] == modelo].sort_values("mean_test_score", ascending=False).reset_index(drop=True)
    par = d["params"].apply(ast.literal_eval).apply(lambda p: {k.replace("modelo__", ""): v for k, v in p.items()})
    etiquetas = [", ".join(f"{k} = {('libre' if v is None else str(v).replace('.', ','))}" for k, v in p.items()) for p in par]
    # nombres cortos para que quepan
    etiquetas = [e.replace("min_samples_leaf", "hoja").replace("max_features", "vars").replace("max_depth", "prof.") for e in etiquetas]
    piso = max(0, np.floor(d["mean_test_score"].min() * 50) / 50 - 0.02)
    fig, ax = plt.subplots(figsize=(8.5, 5.4))
    y = np.arange(len(d))
    ax.barh(y, d["mean_test_score"] - piso, left=piso, color=[_VERDE] + [_GRIS] * (len(d) - 1))
    for k, v in enumerate(d["mean_test_score"]):
        ax.text(v + 0.0008, k, f"{v:.3f}".replace(".", ","), va="center", fontsize=11)
    ax.set_yticks(y); ax.set_yticklabels(etiquetas, fontsize=10); ax.invert_yaxis()
    ax.set_xlim(piso, d["mean_test_score"].max() + 0.012)
    ax.set_xlabel(f"AP en validación cruzada (el eje parte de {piso:.2f})".replace(".", ","), fontsize=12)
    ax.set_title(f"{modelo}: {len(d)} configuraciones probadas", fontsize=14)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    gr._save(fig, nombre)

import os
import json
import hashlib
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import MultiLabelBinarizer

# Directorios
RAW_TRAIN_DIR  = os.path.join("data", "raw", "train")
RAW_TEST_DIR   = os.path.join("data", "raw", "test")
PROC_TRAIN_DIR = os.path.join("data", "processed", "train")
PROC_TEST_DIR  = os.path.join("data", "processed", "test")

SEED = 42
TEST_SIZE = 0.20
HIT_PERCENTILE = 0.80

FEATURES_SCALE = ["danceability", "energy", "loudness", "valence", "tempo", "acousticness", "speechiness_log", "instrumentalness_log", "liveness_log", "duration_ms_log"]
FEATURES_CAT = ["key", "time_signature"]
FEATURES_BIN = ["explicit", "mode"]
# Variables simples del texto: sin identidad del artista
FEATURES_TEXT_NUM = ["n_artistas", "t_palabras"]
FEATURES_TEXT_BIN = ["t_remix", "t_live", "t_feat"]
TARGET = "hit"
GENRE_PREFIX = "genre_"

DATASET_URL = "https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset/resolve/main/dataset.csv"


def obtener_csv():
    path = Path("data/raw/Spotify_Tracks_Dataset.csv")
    if path.is_file():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        provisional = Path(tmp.name)
    try:
        with urlopen(DATASET_URL, timeout=60) as respuesta, provisional.open("wb") as dest:
            copyfileobj(respuesta, dest)
        leer_csv_raw(provisional)
        provisional.replace(path)
    except OSError as exc:
        raise OSError(f"No se pudo descargar el CSV. Puedes guardarlo en {path}.") from exc
    finally:
        provisional.unlink(missing_ok=True)
    return path


def cargar_datos_raw():
    print("[pipeline] Cargando raw data...")
    return leer_csv_raw(obtener_csv())


def leer_csv_raw(path):
    df = pd.read_csv(path)
    required = {"track_id", "artists", "track_name", "album_name", "track_genre", "popularity", *FEATURES_CAT, *FEATURES_BIN, "danceability", "energy", "loudness", "valence", "tempo", "acousticness", "speechiness", "instrumentalness", "liveness", "duration_ms"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Faltan columnas: {sorted(missing)}")
    return df.loc[:, ~df.columns.str.startswith("Unnamed:")]

def pre_procesar_basico(df):
    """
    Limpieza + deduplicacion agregada: una fila por track_id, sin perder generos.
    Sin multi-hot: la codificación se ajusta después del split, solo con train.

    Columnas resultantes relevantes:
      - popularity : maximo entre las copias del track_id
      - track_genre: todos los generos de la cancion unidos con '|'
      - n_generos  : cantidad de generos de la cancion
      - song_key   : artists + track_name normalizados (clave del split)
      - grupo      : alias de song_key (lo usa el notebook 01_datos_eda)
    """
    print("[pipeline] Eliminando nulos criticos...")
    # Regla fija de calidad: descartar nulos en campos críticos.
    df = df.dropna(subset=["artists", "album_name", "track_name", "track_id", "track_genre", "popularity"]).copy()

    # Popularidad 0 no se borra.

    print("[pipeline] Construyendo song_key para el split (artists + track_name)...")
    df["song_key"] = df["artists"].str.lower().str.strip() + "||" + df["track_name"].str.lower().str.strip()

    print("[pipeline] Agrupando generos y calculando max popularity por track_id...")
    if not df["popularity"].between(0, 100).all():
        raise ValueError("Popularidad fuera de [0, 100]. Revisar la fuente.")
    for col in ["speechiness", "instrumentalness", "liveness", "duration_ms"]:
        if (df[col].dropna() < 0).any():
            raise ValueError(f"Valores negativos no admitidos en {col}")
    generos = df.groupby("track_id")["track_genre"].apply(lambda s: sorted(set(s)))
    df_pop = df.groupby("track_id")["popularity"].max().astype(int)

    df_unique = df.drop_duplicates(subset=["track_id"], keep="first").copy()
    df_unique["popularity"] = df_unique["track_id"].map(df_pop)
    lista = df_unique["track_id"].map(generos)
    df_unique["track_genre"] = lista.apply("|".join)
    df_unique["n_generos"] = lista.apply(len)
    df_unique["grupo"] = df_unique["song_key"]
    return df_unique

def split_raw_data(df):
    print("[pipeline] Haciendo split agrupado (GroupShuffleSplit) sobre song_key...")
    gss = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=SEED)
    train_idx, test_idx = next(gss.split(df, groups=df["song_key"]))
    train_raw = df.iloc[train_idx].copy()
    test_raw = df.iloc[test_idx].copy()
    
    os.makedirs(RAW_TRAIN_DIR, exist_ok=True)
    os.makedirs(RAW_TEST_DIR, exist_ok=True)
    train_raw.to_csv(os.path.join(RAW_TRAIN_DIR, "raw_train.csv"), index=False)
    test_raw.to_csv(os.path.join(RAW_TEST_DIR, "raw_test.csv"), index=False)
    print(f"[pipeline] Raw Train: {len(train_raw)}, Raw Test: {len(test_raw)}")
    return train_raw, test_raw

def variables_texto(df):
    """
    Variables del texto que no identifican al artista: numero de artistas (colaboraciones)
    y marcas en el titulo (remix, live, feat., cantidad de palabras). No usan el target.
    """
    t = df["track_name"].fillna("").str.lower()
    return pd.DataFrame({
        "n_artistas": df["artists"].fillna("").str.count(";") + 1,
        "t_remix":    t.str.contains(r"remix|\bmix\b", regex=True).astype(int),
        "t_live":     t.str.contains(r"\blive\b|en vivo", regex=True).astype(int),
        "t_feat":     t.str.contains(r"feat\.?|\bft\.|\bwith\b", regex=True).astype(int),
        "t_palabras": t.str.split().str.len().fillna(0).astype(int),
    }, index=df.index)

def aplicar_transformaciones(df, threshold=None):
    """ Aplica log1p, agrega variables de texto y define target (hit) """
    df = df.copy()
    log_vars = ["speechiness", "instrumentalness", "liveness", "duration_ms"]
    for v in log_vars:
        df[f"{v}_log"] = np.log1p(df[v])
    df = pd.concat([df, variables_texto(df)], axis=1)
    
    if threshold is None:
        threshold = df["popularity"].quantile(HIT_PERCENTILE)
        print(f"[pipeline] Umbral de popularidad (P80) calculado en TRAIN: {threshold}")
        
    df[TARGET] = (df["popularity"] >= threshold).astype(int)
    return df, threshold

def guardar_processed(train, test, genre_cols):
    print("[pipeline] Guardando datos procesados...")
    os.makedirs(PROC_TRAIN_DIR, exist_ok=True)
    os.makedirs(PROC_TEST_DIR, exist_ok=True)

    ALL_FEATURES = FEATURES_SCALE + FEATURES_CAT + FEATURES_BIN + FEATURES_TEXT_NUM + FEATURES_TEXT_BIN + genre_cols

    # Train
    train[ALL_FEATURES].to_csv(os.path.join(PROC_TRAIN_DIR, "X_train.csv"), index=False)
    train[[TARGET]].to_csv(os.path.join(PROC_TRAIN_DIR, "y_train.csv"), index=False)
    train[["song_key"]].to_csv(os.path.join(PROC_TRAIN_DIR, "g_train.csv"), index=False)
    train[["track_id"]].to_csv(os.path.join(PROC_TRAIN_DIR, "id_train.csv"), index=False)

    # Test
    test[ALL_FEATURES].to_csv(os.path.join(PROC_TEST_DIR, "X_test.csv"), index=False)
    test[[TARGET]].to_csv(os.path.join(PROC_TEST_DIR, "y_test.csv"), index=False)
    test[["song_key"]].to_csv(os.path.join(PROC_TEST_DIR, "g_test.csv"), index=False)
    test[["track_id"]].to_csv(os.path.join(PROC_TEST_DIR, "id_test.csv"), index=False)

    pd.Series(ALL_FEATURES).to_csv(os.path.join("data", "processed", "feature_names.csv"), index=False, header=["feature"])

    print(f"[pipeline] Processed Train: {len(train)}, Processed Test: {len(test)}")

# ----------------------------------------------------------------------------------------------
# ETAPAS DEL PIPELINE
#   Etapa 1 (inicio del EDA): generar_split_raw()  -> data/raw/train|test
#   Etapa 2 (cierre del EDA): generar_processed()  -> data/processed/train|test
#   Modelacion: NO divide ni transforma; solo consume data/processed (verificar_processed()).
# El split processed son LAS MISMAS FILAS (mismo orden) que el split raw, ya transformadas.
# ----------------------------------------------------------------------------------------------

def _rutas_raw():
    return (os.path.join(RAW_TRAIN_DIR, "raw_train.csv"),
            os.path.join(RAW_TEST_DIR, "raw_test.csv"))

def generar_split_raw(forzar=False):
    """
    Etapa 1: limpieza + deduplicacion agregada + split agrupado por song_key; sin codificar.
    Guarda data/raw/train/raw_train.csv y data/raw/test/raw_test.csv.
    Si ya existen y forzar=False se reutilizan (el split es determinista, random_state=42);
    usa forzar=True si cambiaste la limpieza o el split.
    """
    ruta_tr, ruta_te = _rutas_raw()
    source = obtener_csv()
    fingerprint = hashlib.sha256(source.read_bytes()).hexdigest()
    manifest_path = Path("data/raw/split_manifest.json")
    expected = {"source_sha256": fingerprint, "seed": SEED, "test_size": TEST_SIZE,
                "group": "song_key", "pipeline_version": "ev3-eda-1"}
    existing = [Path(ruta_tr).exists(), Path(ruta_te).exists(), manifest_path.exists()]
    if any(existing) and not forzar:
        if not all(existing):
            raise ValueError("Split incompleto: usa forzar=True para regenerarlo conscientemente.")
        manifest = json.loads(manifest_path.read_text())
        if any(manifest.get(k) != v for k, v in expected.items()):
            raise ValueError("Cambió la fuente/configuración; revisa antes de usar forzar=True.")
        for name, path in [("train_sha256", ruta_tr), ("test_sha256", ruta_te)]:
            if manifest[name] != hashlib.sha256(Path(path).read_bytes()).hexdigest():
                raise ValueError("Split modificado: no se reutiliza silenciosamente.")
        train, test = pd.read_csv(ruta_tr), pd.read_csv(ruta_te)
        verificar_separacion(train, test)
        return train, test
    clean = pre_procesar_basico(cargar_datos_raw())
    train, test = split_raw_data(clean)
    verificar_separacion(train, test)
    expected.update({"n_train": len(train), "n_test": len(test),
        "train_sha256": hashlib.sha256(Path(ruta_tr).read_bytes()).hexdigest(),
        "test_sha256": hashlib.sha256(Path(ruta_te).read_bytes()).hexdigest()})
    manifest_path.write_text(json.dumps(expected, indent=2))
    return train, test


def verificar_separacion(train, test):
    for col in ["track_id", "song_key"]:
        if set(train[col]) & set(test[col]):
            raise AssertionError(f"Solapamiento entre train y test: {col}")
    if not train.track_id.is_unique or not test.track_id.is_unique:
        raise AssertionError("track_id no único después de deduplicar")


def codificar_generos_train(train, test):
    """Vocabulario aprendido solo con train; desconocidos en test no añaden columnas."""
    mlb = MultiLabelBinarizer()
    tr_lists = train.track_genre.str.split("|")
    tr_values = mlb.fit_transform(tr_lists)
    known = set(mlb.classes_)
    te_values = mlb.transform(test.track_genre.str.split("|").map(lambda gs: [g for g in gs if g in known]))
    cols = [GENRE_PREFIX + g for g in mlb.classes_]
    train, test = train.copy(), test.copy()
    train = pd.concat([train, pd.DataFrame(tr_values, columns=cols, index=train.index)], axis=1)
    test = pd.concat([test, pd.DataFrame(te_values, columns=cols, index=test.index)], axis=1)
    return train, test, cols


def generar_processed():
    """
    Etapa 2: lee SOLO raw_train.csv y raw_test.csv (no vuelve a dividir), aplica log1p, calcula
    el umbral P80 con TRAIN, define el target y guarda data/processed/train|test.
    El StandardScaler NO se aplica aqui: va dentro del Pipeline de train.py (se ajusta en cada fold).
    """
    ruta_tr, ruta_te = _rutas_raw()
    if not (os.path.exists(ruta_tr) and os.path.exists(ruta_te)):
        raise FileNotFoundError("Faltan data/raw/train|test. Ejecuta antes generar_split_raw() "
                                "(inicio del notebook 01_datos_eda o python main.py).")
    train_raw = pd.read_csv(ruta_tr)
    test_raw = pd.read_csv(ruta_te)

    verificar_separacion(train_raw, test_raw)
    train_raw, test_raw, genre_cols = codificar_generos_train(train_raw, test_raw)

    print("[pipeline] Aplicando transformaciones a Train...")
    train_proc, threshold = aplicar_transformaciones(train_raw)
    print("[pipeline] Aplicando transformaciones a Test...")
    test_proc, _ = aplicar_transformaciones(test_raw, threshold=threshold)

    guardar_processed(train_proc, test_proc, genre_cols)
    Path("data/processed/preparacion.json").write_text(json.dumps({
        "threshold_train_p80": float(threshold), "genre_columns": genre_cols,
        "scaler_fitted": False, "pca_fitted": False,
        "nota": "Imputación, escalado y PCA se ajustan dentro de cada fold. Géneros desconocidos: vector cero."
    }, indent=2, ensure_ascii=False))

    # Trazabilidad: processed son las mismas filas, en el mismo orden, que raw
    ids_tr = pd.read_csv(os.path.join(PROC_TRAIN_DIR, "id_train.csv"))["track_id"]
    ids_te = pd.read_csv(os.path.join(PROC_TEST_DIR, "id_test.csv"))["track_id"]
    assert len(ids_tr) == len(train_raw) and (ids_tr.values == train_raw["track_id"].values).all(), "processed train no coincide con raw train"
    assert len(ids_te) == len(test_raw) and (ids_te.values == test_raw["track_id"].values).all(), "processed test no coincide con raw test"
    print("[pipeline] Trazabilidad OK: processed = mismas filas que raw (mismo orden).")
    return {"train_proc": train_proc, "test_proc": test_proc, "genre_cols": genre_cols, "threshold": threshold}

def verificar_processed():
    """Para Modelacion: comprueba que existe data/processed; si no, avisa que hay que correr el EDA/main."""
    req = [os.path.join(PROC_TRAIN_DIR, f) for f in ("X_train.csv", "y_train.csv", "g_train.csv")] + \
          [os.path.join(PROC_TEST_DIR, f) for f in ("X_test.csv", "y_test.csv")]
    faltan = [r for r in req if not os.path.exists(r)]
    if faltan:
        raise FileNotFoundError("Falta data/processed (" + ", ".join(os.path.basename(f) for f in faltan) +
                                "). Ejecuta el notebook 01_datos_eda completo o python main.py.")
    print("[pipeline] data/processed disponible.")

def run(forzar_raw=False):
    """Etapa 1 + etapa 2 (lo usa main.py)."""
    print("=" * 60)
    print("PIPELINE - Preprocesamiento Spotify (Raw & Processed)")
    print("=" * 60)
    generar_split_raw(forzar=forzar_raw)
    res = generar_processed()
    print("[pipeline] Finalizado exitosamente.")
    return res

if __name__ == "__main__":
    run()


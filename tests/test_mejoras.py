"""Pruebas de humo de src/mejoras.py. Ejecutar desde la raiz: python tests/test_mejoras.py"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import mejoras as mj
from src.modelado import FEATURES_AUDIO, FEATURES_BIN, FEATURES_CAT, FEATURES_NUM, FEATURES_TEXT_BIN, folds_agrupados, modelo_base

ROOT = Path(__file__).resolve().parents[1]


def test_matriz_confusion():
    pol = pd.read_csv(ROOT / "output/tablas/05_evaluacion/41_politicas_decision.csv")
    cm = mj.matriz_confusion_desde_politicas(pol, 18034, 0.20527891760008873)
    assert (cm[["VP", "FP", "FN", "VN"]].sum(axis=1) == 18034).all()
    assert (cm.VP + cm.FN == cm.VP.iloc[0] + cm.FN.iloc[0]).all()      # mismos hits reales en ambas politicas
    print(cm)


def df_sintetico(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame(rng.normal(size=(n, len(FEATURES_NUM))), columns=FEATURES_NUM)
    for c in FEATURES_CAT: d[c] = rng.integers(0, 4, n)
    for c in FEATURES_BIN + FEATURES_TEXT_BIN: d[c] = rng.integers(0, 2, n)
    for c in FEATURES_AUDIO:
        if c not in d: d[c] = rng.normal(size=n)
    gen = np.array(["pop", "rock", "jazz", "metal", "samba", "folk", "latin", "edm"])
    d["track_genre"] = ["|".join(rng.choice(gen, rng.integers(1, 3), replace=False)) for _ in range(n)]
    d["popularity"] = np.clip((d["danceability"] * 15 + rng.normal(size=n) * 15 + 40).round(), 0, 100)
    d["song_key"] = np.arange(n)
    d["hit"] = (d["popularity"] >= d["popularity"].quantile(.8)).astype(int)
    return d


def test_parte_b():
    d = df_sintetico(); f = folds_agrupados(d, 3)
    est = modelo_base("LogisticRegression")
    v = mj.varianza_pca_completa(d); assert v.acumulada.iloc[-1] > 0.999 and len(v) <= 8
    a = mj.ap_vs_componentes(d, f, ks=(2, 4), estimador=est); assert len(a) == 3 and a.ap_mean.between(0, 1).all()
    s = mj.sensibilidad_umbral_hit(d, (0.7, 0.9), est); assert len(s) == 2 and s.tasa_hit.iloc[0] > s.tasa_hit.iloc[1]
    c = mj.ap_svd_vs_pca(d, f, ks=(4,), estimador=est); assert set(c.metodo) == {"pca", "svd"}
    det = mj.svd_pca_por_fold(d, f, ks=(4,), estimador=est); assert len(det) == 2 * len(f)
    mj.graficar_svd_vs_pca(det, "zz_test_svd.png")
    pa = mj.comparacion_pareada(det); assert pa.pliegues.iloc[0] == len(f) and 0 <= pa.p_valor_t_pareada.iloc[0] <= 1
    pd.testing.assert_frame_equal(mj.resumen_svd_pca(det).reset_index(drop=True), c.reset_index(drop=True), atol=1e-9)
    k = mj.comparar_distancias_kmeans(d, k=4, n_silueta=500); assert len(k) == 2 and k.ARI_vs_euclidiana.iloc[0] == 1
    print(a, s, c, k, sep="\n")


def test_paralelo_igual_a_serial():
    """n_jobs reparte tareas pero no cambia las métricas (los tiempos sí)."""
    d = df_sintetico(1200); f = folds_agrupados(d, 3)
    for est in (modelo_base("LogisticRegression"), modelo_base("HistGradientBoosting", max_iter=30)):
        a1 = mj.ap_vs_componentes(d, f, ks=(2, 4), estimador=est, n_jobs=1)
        a2 = mj.ap_vs_componentes(d, f, ks=(2, 4), estimador=est, n_jobs=2)
        pd.testing.assert_frame_equal(a1[["representacion", "auc_mean", "ap_mean", "ap_std"]], a2[["representacion", "auc_mean", "ap_mean", "ap_std"]], atol=1e-9)
        s1 = mj.sensibilidad_umbral_hit(d, (0.7, 0.9), est, n_jobs=1)
        s2 = mj.sensibilidad_umbral_hit(d, (0.7, 0.9), est, n_jobs=2)
        pd.testing.assert_frame_equal(s1[["percentil", "tasa_hit", "auc_mean", "ap_mean"]], s2[["percentil", "tasa_hit", "auc_mean", "ap_mean"]], atol=1e-9)
        v1 = mj.ap_svd_vs_pca(d, f, ks=(4,), estimador=est, n_jobs=1)
        v2 = mj.ap_svd_vs_pca(d, f, ks=(4,), estimador=est, n_jobs=2)
        pd.testing.assert_frame_equal(v1, v2, atol=1e-9)
    assert mj._paralelo([lambda: 1, lambda: 2, lambda: 3], 8) == [1, 2, 3]      # n_jobs mayor que las tareas
    print("n_jobs=2 coincide con n_jobs=1")


def test_tamano_muestra_ab():
    base = 0.20527891760008873
    assert [mj.tamano_muestra_ab(base, o) for o in (0.25, 0.30, 0.40, 0.732)] == [689, 164, 43, 7]
    assert mj.tamano_muestra_ab(base, 0.30, potencia=0.9) > mj.tamano_muestra_ab(base, 0.30)   # mas potencia, mas muestra
    assert mj.tamano_muestra_ab(base, 0.25) == mj.tamano_muestra_ab(0.25, base)               # simetrica


def gr_dir():
    from src import graficos
    return graficos.OUTPUT_DIR


def test_comparar_eda_train_vs_todo():
    import os
    from src.pipeline import RAW_TRAIN_DIR, RAW_TEST_DIR
    rt, re_ = (os.path.join(RAW_TRAIN_DIR, "raw_train.csv"), os.path.join(RAW_TEST_DIR, "raw_test.csv"))
    if not (os.path.exists(rt) and os.path.exists(re_)):
        print("sin data/raw: se omite test_comparar_eda_train_vs_todo")
        return
    tr, te = pd.read_csv(rt).sample(3000, random_state=0), pd.read_csv(re_).sample(800, random_state=0)
    tabla = mj.comparar_eda_train_vs_todo(tr, te)
    assert list(tabla.columns) == ["train", "todo", "diferencia"]
    assert tabla.loc["filas", "todo"] == len(tr) + len(te) and tabla.loc["filas", "train"] == len(tr)
    assert np.allclose(tabla["todo"] - tabla["train"], tabla["diferencia"])
    assert 0 < tabla.loc["hits_pct", "train"] < 50
    assert tabla.filter(like="corr_hit", axis=0).abs().max().max() < 1
    mj.graficar_eda_cifras(tabla, "zz_test_eda1.png")
    mj.graficar_eda_correlaciones(tabla, "zz_test_eda2.png")
    for n in ("zz_test_eda1.png", "zz_test_eda2.png"):
        (Path(gr_dir()) / n).unlink()


def test_busqueda_hiperparametros():
    import os
    ruta = Path("output/tablas/04_optimizacion/29_busqueda_resultados.csv")
    if not ruta.exists():
        print("sin tabla 29: se omite test_busqueda_hiperparametros"); return
    b = pd.read_csv(ruta)
    mj.graficar_busqueda_hiperparametros(b, "RandomForest", "zz_test_busq.png")
    (Path(gr_dir()) / "zz_test_busq.png").unlink()
    assert b[b.modelo == "RandomForest"].sort_values("mean_test_score").iloc[-1]["params"].count("modelo__") == 3


if __name__ == "__main__":
    test_matriz_confusion(); test_tamano_muestra_ab(); test_parte_b(); test_paralelo_igual_a_serial(); test_comparar_eda_train_vs_todo(); test_busqueda_hiperparametros(); print("OK")

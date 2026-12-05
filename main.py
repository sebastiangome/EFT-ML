"""Prepara los datos de EV3 o ejecuta los notebooks seleccionados."""
import argparse
import os
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
NOTEBOOKS = ["01_datos_eda", "02_benchmark_lazypredict", "03_genero_pca_segmentacion",
             "04_modelos_optimizacion", "05_evaluacion_conclusiones", "06_mejoras_docente"]

def ejecutar_notebooks(etapas):
    import nbformat
    from nbclient import NotebookClient

    for nombre in NOTEBOOKS:
        if etapas and nombre[:2] not in etapas:
            continue
        ruta = RAIZ / "notebooks" / f"{nombre}.ipynb"
        nb = nbformat.read(ruta, as_version=4)
        t0 = time.perf_counter()
        NotebookClient(nb, timeout=7200, kernel_name="python3",
                       resources={"metadata": {"path": str(ruta.parent)}}).execute()
        nbformat.write(nb, ruta)
        print(f"[ok] {nombre}: {time.perf_counter() - t0:.0f} s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    comandos = parser.add_subparsers(dest="comando")
    comandos.add_parser("datos", help="Preparar los datos (acción por defecto)")
    notebooks = comandos.add_parser("notebooks", help="Ejecutar todos los notebooks o solo algunas etapas")
    notebooks.add_argument("etapas", nargs="*", metavar="NN", help="Etapas de 01 a 06, en orden de ejecución")
    args = parser.parse_args()
    os.chdir(RAIZ)
    if args.comando == "notebooks":
        disponibles = {nombre[:2] for nombre in NOTEBOOKS}
        if set(args.etapas) - disponibles:
            notebooks.error("Usa números de etapa entre 01 y 06.")
        ejecutar_notebooks(args.etapas)
    else:
        from src.pipeline import run
        run()


if __name__ == "__main__":
    main()

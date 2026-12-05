"""Número de trabajadores para las búsquedas de hiperparámetros, según el equipo donde se ejecute.

Solo cambia cuántos ajustes corren a la vez: no cambia datos, pliegues, semillas, espacios de
búsqueda ni métricas. Los resultados no dependen del número de trabajadores; los tiempos sí.
"""
import os

GB_POR_TRABAJADOR = 2.0   # estimación conservadora: copia de los datos + un bosque en memoria
MAX_TRABAJADORES = 8      # más allá de 8 la ganancia es pequeña para estas búsquedas


def _cpu_disponibles() -> int:
    """CPU lógicas que el proceso puede usar (respeta la afinidad en Linux y los contenedores)."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:                      # Windows y macOS
        return os.cpu_count() or 1


def _hardware():
    """(CPU lógicas, núcleos físicos o None, RAM libre en GB o None). psutil es opcional."""
    logicos, fisicos, ram_libre = _cpu_disponibles(), None, None
    try:
        import psutil
        fisicos = psutil.cpu_count(logical=False)
        ram_libre = psutil.virtual_memory().available / 1024**3
    except ImportError:
        pass
    return logicos, fisicos, ram_libre


def calcular_trabajadores(logicos: int, fisicos: int | None, ram_libre_gb: float | None) -> int:
    """Regla: dejar un núcleo físico libre para el sistema, y 2 GB de RAM libre por trabajador."""
    nucleos = min(fisicos, logicos) if fisicos else max(1, logicos // 2)
    por_cpu = nucleos - 1 if nucleos >= 4 else nucleos
    por_ram = max(1, int(ram_libre_gb // GB_POR_TRABAJADOR)) if ram_libre_gb else MAX_TRABAJADORES
    return max(1, min(por_cpu, por_ram, MAX_TRABAJADORES))


def configurar_recursos(n_jobs_manual: int | None = None, verbose: bool = True) -> int:
    """Devuelve el número de trabajadores. Prioridad: argumento manual > variable EV3_N_JOBS > automático."""
    if n_jobs_manual is None and os.environ.get("EV3_N_JOBS"):
        try:
            n_jobs_manual = int(os.environ["EV3_N_JOBS"])
        except ValueError:
            raise ValueError("EV3_N_JOBS debe ser un entero positivo") from None
    if n_jobs_manual is not None and (isinstance(n_jobs_manual, bool) or not isinstance(n_jobs_manual, int)
                                      or n_jobs_manual < 1):
        raise ValueError("el número de trabajadores debe ser un entero positivo")
    logicos, fisicos, ram_libre = _hardware()
    n = n_jobs_manual if n_jobs_manual is not None else calcular_trabajadores(logicos, fisicos, ram_libre)
    if verbose:
        ram = f"{ram_libre:.1f} GB libres" if ram_libre else "RAM no medida (psutil no instalado)"
        print(f"CPU lógicas: {logicos} | núcleos físicos: {fisicos or 'n/d'} | {ram}")
        print(f"Trabajadores de la búsqueda: {n} ({'manual' if n_jobs_manual is not None else 'automático'})")
    return n

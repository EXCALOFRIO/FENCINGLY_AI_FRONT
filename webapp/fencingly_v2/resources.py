"""Recursos de la maquina (Colab o local): GPU, RAM, CPU; recomendaciones de paralelismo y limpieza de memoria.

Colab tiene una GPU (T4 16 GB / L4 24 GB / A100 40 GB), 2-8 nucleos de CPU y 12-50 GB de RAM. El cuello de botella al
procesar video NO suele ser la GPU sino decodificar el mp4 y leer el overlay (CPU): por eso `recommend()` reparte el
trabajo en hilos de CPU (decodificacion, luces, audio) mientras la GPU detecta poses por lotes, y dimensiona los lotes
segun la memoria libre de la GPU. `free_memory()` limpia RAM y GPU entre fases.
"""
from __future__ import annotations
import gc, os, shutil
import numpy as np


def gpu_info() -> dict:
    try:
        import torch
        if not torch.cuda.is_available():
            return {"available": False}
        free, total = torch.cuda.mem_get_info()
        p = torch.cuda.get_device_properties(0)
        return {"available": True, "name": p.name, "total_gb": round(total / 2**30, 1), "free_gb": round(free / 2**30, 1),
                "used_gb": round((total - free) / 2**30, 1), "capability": f"{p.major}.{p.minor}",
                "bf16": torch.cuda.is_bf16_supported()}
    except Exception as e:
        return {"available": False, "error": repr(e)}


def ram_info() -> dict:
    try:
        import psutil
        vm = psutil.virtual_memory()
        return {"total_gb": round(vm.total / 2**30, 1), "free_gb": round(vm.available / 2**30, 1), "used_pct": vm.percent}
    except Exception:
        try:
            pages = os.sysconf("SC_PHYS_PAGES"); ps = os.sysconf("SC_PAGE_SIZE")
            return {"total_gb": round(pages * ps / 2**30, 1), "free_gb": None, "used_pct": None}
        except Exception:
            return {"total_gb": None, "free_gb": None, "used_pct": None}


def cpu_info() -> dict:
    n = os.cpu_count() or 1
    try:
        import psutil
        load = psutil.cpu_percent(interval=0.2)
    except Exception:
        load = None
    return {"cores": n, "load_pct": load}


def disk_info(path: str = ".") -> dict:
    u = shutil.disk_usage(path)
    return {"total_gb": round(u.total / 2**30, 1), "free_gb": round(u.free / 2**30, 1)}


def report(path: str = ".") -> dict:
    r = {"gpu": gpu_info(), "ram": ram_info(), "cpu": cpu_info(), "disk": disk_info(path)}
    g = r["gpu"]
    gtxt = "no" if not g.get("available") else "%s %s/%s GB libres" % (g["name"], g["free_gb"], g["total_gb"])
    print("GPU: %s | RAM: %s/%s GB libres | CPU: %s nucleos | disco: %s GB libres" % (
        gtxt, r["ram"]["free_gb"], r["ram"]["total_gb"], r["cpu"]["cores"], r["disk"]["free_gb"]))
    return r


def recommend(res: dict | None = None) -> dict:
    """Parametros de proceso segun los recursos: modelo de pose, imgsz, lote de la GPU, hilos de CPU, lote de entrenamiento."""
    res = res or {"gpu": gpu_info(), "ram": ram_info(), "cpu": cpu_info()}
    g, cores = res["gpu"], res["cpu"]["cores"]
    if g.get("available"):
        free = g.get("free_gb", 8)
        rec = {"device": "cuda", "pose_weights": "yolo11m-pose.pt", "pose_imgsz": 960,
               "pose_batch": int(np.clip(free * 4, 8, 64)),            # ~0.25 GB por imagen 960x352 en fp16 con margen
               "half": True, "train_batch": int(np.clip(free * 32, 64, 512)), "amp": True}
    else:
        rec = {"device": "cpu", "pose_weights": "yolo11s-pose.pt", "pose_imgsz": 640, "pose_batch": 8, "half": False,
               "train_batch": 32, "amp": False}
    # hilos de CPU para decodificar/luces/audio en paralelo con la GPU; dejar un nucleo para el proceso principal
    rec["cpu_workers"] = int(np.clip(cores - 1, 1, 6))
    rec["train_workers"] = int(np.clip(cores - 1, 0, 4))
    ram_free = res["ram"].get("free_gb") or 8
    rec["prefetch_clips"] = int(np.clip(ram_free // 1.5, 2, 8))       # clips decodificados en cola (~0.5-1 GB cada uno en 1080p)
    return rec


def free_memory(verbose: bool = True) -> dict:
    """Libera RAM (gc) y memoria de la GPU (cache de PyTorch). Llamar entre fases o tras un OOM."""
    gc.collect()
    before = gpu_info()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache(); torch.cuda.ipc_collect()
    except Exception:
        pass
    after = gpu_info()
    if verbose and after.get("available"):
        print(f"GPU libre: {before.get('free_gb')} -> {after.get('free_gb')} GB | RAM libre: {ram_info().get('free_gb')} GB")
    return after


def auto_batch(fn, start: int, min_batch: int = 1, shrink: float = 0.5):
    """Ejecuta fn(batch_size) reduciendo el lote a la mitad si hay OOM de CUDA. Devuelve (resultado, batch usado)."""
    import torch
    b = start
    while True:
        try:
            return fn(b), b
        except torch.cuda.OutOfMemoryError:
            free_memory(verbose=False)
            nb = max(min_batch, int(b * shrink))
            if nb == b:
                raise
            print(f"OOM con lote {b} -> reintento con {nb}")
            b = nb

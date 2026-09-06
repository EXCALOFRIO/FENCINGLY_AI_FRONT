"""Estandarizacion por rasgo con estadisticas de TRAIN guardadas en JSON.

Por que hace falta aunque el modelo empiece con nn.LayerNorm(n_features): LayerNorm normaliza CADA frame a lo
largo de los rasgos (media/varianza del vector de 50 rasgos en ese instante), no cada rasgo a lo largo del dataset.
Si un rasgo tiene desviacion 30 (velocidades en torso/s) y otro 0.05 (hip_x_abs), el primero domina la media y la
varianza del frame y el segundo queda aplastado; ademas, la primera capa lineal ve entradas con escalas dispares y
AdamW tarda mas. Estandarizar por rasgo con estadisticas de train (nunca de val/test) resuelve esto.

Variantes:
  * "zscore": (x - media) / desv
  * "robust": (x - mediana) / (1.4826 * MAD)  -> insensible a colas (picos de velocidad/aceleracion por errores de pose)
Los canales binarios (luces, bits de contexto) y los ya acotados ([0,1] / [-1,1]) NO se normalizan (skip por nombre).
Tras normalizar se recorta a +-clip (por defecto 8 desviaciones) para que un pico absurdo no reviente la red.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

DEFAULT_SKIP_PREFIXES = ("light_", "ctx_")          # bits de luces y contexto (ya en [0,1] o [-1,1])


class FeatureNormalizer:
    def __init__(self, method: str = "robust", clip: float = 8.0, skip_prefixes=DEFAULT_SKIP_PREFIXES, eps: float = 1e-6):
        assert method in ("zscore", "robust")
        self.method, self.clip, self.skip_prefixes, self.eps = method, clip, tuple(skip_prefixes), eps
        self.names: list[str] = []; self.center = None; self.scale = None; self.skip = None
        self.stats: dict = {}

    # ---------------------------------------------------------------- fit / transform
    def fit(self, Xs: list[np.ndarray], names: list[str], masks: list[np.ndarray] | None = None) -> "FeatureNormalizer":
        """Xs: lista de (T_i, F) de TRAIN. masks: opcional, (T_i,) 1 = frame valido (para no contar padding)."""
        if masks is not None:
            A = np.concatenate([x[m > 0.5] for x, m in zip(Xs, masks)], 0)
        else:
            A = np.concatenate(Xs, 0).astype(np.float64)
        A = A.astype(np.float64)
        self.names = list(names)
        F_ = A.shape[1]
        assert F_ == len(names), (F_, len(names))
        if self.method == "zscore":
            center = A.mean(0); scale = A.std(0)
        else:
            center = np.median(A, 0); scale = 1.4826 * np.median(np.abs(A - center), 0)
            # si MAD = 0 (rasgo casi constante en train) caemos a la desviacion tipica para no dividir por ~0
            z = scale < self.eps
            if z.any():
                scale[z] = A[:, z].std(0)
        scale = np.where(scale < self.eps, 1.0, scale)
        self.skip = np.array([n.startswith(self.skip_prefixes) for n in names], bool)
        center[self.skip] = 0.0; scale[self.skip] = 1.0
        self.center, self.scale = center.astype(np.float32), scale.astype(np.float32)
        # estadisticas descriptivas para el informe (escalas dispares)
        self.stats = {"mean": A.mean(0).tolist(), "std": A.std(0).tolist(), "median": np.median(A, 0).tolist(),
                      "mad": (1.4826 * np.median(np.abs(A - np.median(A, 0)), 0)).tolist(),
                      "p01": np.percentile(A, 1, axis=0).tolist(), "p99": np.percentile(A, 99, axis=0).tolist(), "n_frames": int(A.shape[0])}
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self.center is not None, "normalizer sin ajustar: llama a fit() o load()"
        Z = (X - self.center) / self.scale
        if self.clip:
            # el clip solo a los rasgos normalizados (los bits quedan tal cual)
            Z = np.where(self.skip, Z, np.clip(Z, -self.clip, self.clip))
        return Z.astype(np.float32)

    def __call__(self, X: np.ndarray) -> np.ndarray:
        return self.transform(X)

    # ---------------------------------------------------------------- persistencia
    def save(self, path: str | Path) -> None:
        d = {"method": self.method, "clip": self.clip, "skip_prefixes": list(self.skip_prefixes), "eps": self.eps,
             "names": self.names, "center": self.center.tolist(), "scale": self.scale.tolist(), "skip": self.skip.tolist(), "stats": self.stats}
        Path(path).write_text(json.dumps(d, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "FeatureNormalizer":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        n = cls(d["method"], d["clip"], tuple(d["skip_prefixes"]), d["eps"])
        n.names = d["names"]; n.center = np.array(d["center"], np.float32); n.scale = np.array(d["scale"], np.float32)
        n.skip = np.array(d["skip"], bool); n.stats = d.get("stats", {})
        return n

    # ---------------------------------------------------------------- diagnostico
    def scale_report(self, top: int = 8) -> str:
        """Tabla de las escalas (desv. tipica) mas grandes y mas pequenas de los rasgos de train: mide la disparidad."""
        std = np.array(self.stats["std"]); names = np.array(self.names)
        keep = ~self.skip & (std > 1e-6)          # sin bits ni rasgos constantes (p.ej. audio a 0 si no hay audio)
        order = np.argsort(std[keep]); nm, sd = names[keep][order], std[keep][order]
        lines = [f"rasgos normalizados: {(~self.skip).sum()} / {len(names)} (no constantes: {keep.sum()}) | ratio desv max/min = {sd[-1] / max(sd[0], 1e-9):.0f}x",
                 "  mas pequenos: " + ", ".join(f"{a}={b:.3g}" for a, b in zip(nm[:top], sd[:top])),
                 "  mas grandes:  " + ", ".join(f"{a}={b:.3g}" for a, b in zip(nm[-top:][::-1], sd[-top:][::-1]))]
        return "\n".join(lines)

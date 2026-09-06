"""Entrenamiento y evaluacion HONESTA.

  * splits explicitos y rechazo de solapamientos conocidos; la independencia no se presume por el nombre del split;
  * aumentacion a nivel de POSE (augment.AugmentConfig): espejo (invierte la etiqueta), time-warp uniforme, recorte del
    inicio, dropout/jitter de keypoints, zoom/desplazamiento/rotacion de camara; la invariancia de prioridad es una
    hipotesis de entrenamiento, no una garantia; auxiliares cacheados solo validos sin cambios o bajo espejo;
  * normalizacion robusta por rasgo con estadisticas de TRAIN (normalizer.FeatureNormalizer), sin tocar los bits;
  * label smoothing, AdamW + OneCycle, early stopping por val_loss (solo si hay validacion), TTA por simetria;
  * metricas estratificadas: global, 1 luz, 2 luces, |dt| < 100 ms, calibracion (ECE) y curva de abstencion.
Sin scikit-learn a proposito (numpy puro): igual en local y en Colab.
"""
from __future__ import annotations
import json, math, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from . import dataset as D
from . import feature_contract as FC
from .augment import AugmentConfig
from .normalizer import FeatureNormalizer
from .models import TemporalNet, count_params

OK_STATUS = ("ok", "cached")
BUNDLE_ENTRY_LIMITS = {"model.pt": 64 * 1024 ** 2, "meta.json": 2 * 1024 ** 2, "normalizer.json": 2 * 1024 ** 2}
MAX_MODEL_PARAMETERS = 8_000_000


def load_split(index_csv: str | Path, npz_dir: str | Path, split: str | None, only_ok: bool = True, min_coverage: float = 0.6,
               wav_dir: str | Path | None = None) -> list[dict]:
    """Muestras de un split explicito y existente; split=None devuelve todas solo para exploracion, sin validar independencia."""
    df = pd.read_csv(index_csv, low_memory=False)
    df = df.iloc[FC.select_split_indices(df, split)]
    df = df[df["status"].isin(OK_STATUS)]
    if only_ok and "label_ok" in df.columns:
        df = df[df["label_ok"].astype(str).str.lower() == "true"]
    df = df[(df["coverage_L"].astype(float) >= min_coverage) & (df["coverage_R"].astype(float) >= min_coverage)]
    samples = []
    selection = {"requested_split": split, "purpose": "exploratory" if split is None else "declared_partition",
                 "index_sha256": FC.file_sha256(index_csv)}
    for _, r in df.iterrows():
        p = Path(npz_dir) / f"{r.clip_id}.npz"
        y = r.get("y", -1)
        if p.is_file() and y in (0, 1):
            s = D.load_sample(p); s["y"] = int(y); s["row"] = r.to_dict(); s["selection"] = dict(selection); samples.append(s)
    return samples


class _StoreView:
    """Lista perezosa de muestras sobre un store.Store (memmap): s[i] carga solo esa muestra."""
    def __init__(self, store, idx, split=None):
        self.store, self.idx = store, np.asarray(idx, int)
        self.selection = {"requested_split": split, "purpose": "exploratory" if split is None else "declared_partition"}
    def __len__(self): return len(self.idx)
    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(len(self)))]
        sample = self.store.sample(int(self.idx[i])); sample["selection"] = dict(self.selection)
        return sample
    def __iter__(self):
        for i in range(len(self)): yield self[i]


def from_store(store, split: str | None):
    """Partición explícita, incluida una vista externa verificada; no certifica independencia."""
    view = _StoreView(store, store.indices(split), split)
    provenance = getattr(store, "selection_provenance", None)
    if provenance is not None:
        view.selection = {**dict(provenance), **view.selection}
    return view


def _sample_rows(samples):
    if isinstance(samples, _StoreView):
        return samples.store.meta.iloc[samples.idx].to_dict("records")
    rows = []
    for sample in samples:
        row = dict(sample.get("row") or {})
        meta = sample.get("meta") or {}
        for key in ("clip_id", "tournament_id", "bout_id", "video_sha256", "input_npz_sha256", "split"):
            if key not in row and key in meta:
                row[key] = meta[key]
        rows.append(row)
    return rows


def _label(value):
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    return text if text else None


def _split_diagnostics(rows):
    from collections import Counter
    from .split_contract import SPLITS, validate_splits
    labels = [_label(row.get("split")) for row in rows]
    counts = dict(sorted(Counter(label for label in labels if label is not None).items()))
    missing = labels.count(None)
    unknown = sorted(set(counts) - set(SPLITS))
    if not rows:
        mode = "empty"
    elif missing or unknown:
        mode = "exploratory_unverified_labels"
    elif len(counts) > 1:
        mode = "exploratory_mixed_splits"
    else:
        mode = "training_partition" if "train" in counts else "declared_partition_only"
    out = {"labels": sorted(counts), "counts": counts, "unlabeled_count": missing, "unknown_labels": unknown,
           "mode": mode, "independence": "not_established", "independent_evaluation": False,
           "scope": "provided_rows_only_not_audit_of_training_or_external_partitions"}
    try:
        checked = validate_splits(pd.DataFrame(rows), require=())
        out["metadata_validation"] = {"status": "passed_for_provided_rows", **checked}
    except ValueError as error:
        out["metadata_validation"] = {"status": "unverified_or_inconsistent", "reason": str(error)}
    return out


def _training_split_diagnostics(train_s, val_s):
    from .split_contract import SPLITS, validate_splits
    tr, va = _sample_rows(train_s), _sample_rows(val_s)
    if len(val_s) and train_s is val_s:
        raise FC.ContractError("Mismas muestras compartidas por train/val; particiones invalidas")
    for role, rows in (("train", tr), ("val", va)):
        for row in rows:
            label = _label(row.get("split"))
            if label is not None and (label not in SPLITS or label != role):
                raise FC.ContractError(f"split declarado {label!r} incompatible con particion {role}")
    shared = {}
    for key in ("clip_id", "tournament_id", "bout_id", "video_sha256", "input_npz_sha256"):
        a = {_label(row.get(key)) for row in tr} - {None}
        b = {_label(row.get(key)) for row in va} - {None}
        shared[key] = len(a & b)
        if shared[key]:
            raise FC.ContractError(f"particiones train/val con {shared[key]} {key} compartidos")
    out = {"train": _split_diagnostics(tr), "val": _split_diagnostics(va), "shared_known_ids": shared,
           "independence": "not_established"}
    assigned = pd.DataFrame([dict(row, split=role) for role, rows in (("train", tr), ("val", va)) for row in rows])
    try:
        out["provided_partition_metadata"] = validate_splits(assigned, require=())
    except ValueError as error:
        out["metadata_limitation"] = str(error)
    return out


class SeqData(torch.utils.data.Dataset):
    """Cada __getitem__ recalcula la muestra (aumentada) desde la pose; las no aumentadas se cachean.
    aux_names (opcional): etiquetas debiles auxiliares (aux_targets) que se devuelven junto a (X, M, y, i) como
    (codes (K,), conf (K,)); bajo el espejo se transforman con aux_targets.flip_aux_arrays. Sin aux_names, identico al de siempre."""
    def __init__(self, samples, T_max: int = 135, cfg: AugmentConfig | None = None, normalizer: FeatureNormalizer | None = None, seed: int = 0,
                 aux_names: list[str] | None = None):
        self.s, self.T, self.cfg, self.norm = samples, T_max, cfg, normalizer
        self.rng = np.random.default_rng(seed); self.cache = {}
        if type(T_max) is not int or not 1 <= T_max <= FC.MAX_TIMESTEPS:
            raise ValueError("T_max invalido")
        self.names = None
        self.aux_names = list(aux_names) if aux_names else None
        self._aux_transform_safe = cfg is None or not any(getattr(cfg, n, 0) > 0 for n in
            ("p_timewarp", "p_crop_start", "p_end_jitter", "p_camera", "p_rotate", "p_jitter", "p_dropout"))
        self._aux_perm = None
        if self.aux_names:
            from .aux_targets import flip_permutation
            self._aux_perm = flip_permutation(self.aux_names)

    def __len__(self): return len(self.s)

    def aux(self, i: int, flip: bool = False):
        """(codes (K,) int64 con -1 = no disponible, conf (K,) float32) de la muestra i en el marco L/R (espejado si flip)."""
        from .aux_targets import AUX_VERSION, SCHEMA_BY_NAME, neutral_analysis_frame
        K = len(self.aux_names)
        s = self.s[i]
        codes = np.full(K, -1, np.int64); conf = np.zeros(K, np.float32)
        if s.get("aux_version") != AUX_VERSION or str(s.get("aux_temporal_valid", False)).lower() not in ("true", "1") or not self._aux_transform_safe:
            return codes, conf
        length = len(self.raw(i)[0])
        if length > self.T:
            return codes, conf
        anchor = neutral_analysis_frame(s, n_frames=length)
        cached_anchor = neutral_analysis_frame({"meta": {"analysis_touch_frame": s.get("aux_analysis_touch_frame")}}, n_frames=length)
        if anchor is None or cached_anchor != anchor or not self.raw_data(i)["observed_valid"][anchor]:
            return codes, conf
        from . import sample_time as ST
        timing = ST.time_reliability(s)
        if not bool(np.asarray(timing["supported"]).all()) or any(flag in timing["flags"] for flag in ("camera_cuts", "long_gap", "frame_count_mismatch", "empty_sample")):
            return codes, conf
        if s.get("aux_time_sha256") != FC.array_sha256(ST.prepared_time_axis(s)):
            return codes, conf
        a, c, names = s.get("aux"), s.get("aux_conf"), s.get("aux_names")
        if a is not None and c is not None and names is not None:
            if len(names) != len(set(names)) or np.shape(a) != (len(names),) or np.shape(c) != (len(names),):
                raise ValueError("Arrays auxiliares no alineados con aux_names")
            pos = {n: k for k, n in enumerate(names)}
            for k, n in enumerate(self.aux_names):
                if n in pos:
                    v, w = float(a[pos[n]]), float(c[pos[n]])
                    if np.isfinite(v) and v.is_integer() and 0 <= v < SCHEMA_BY_NAME[n]["n_classes"] and np.isfinite(w) and 0 < w <= 1:
                        codes[k] = int(v); conf[k] = w
        if flip:
            perm, inv = self._aux_perm
            codes = codes[perm].copy(); conf = conf[perm].copy(); m = inv & (codes >= 0); codes[m] = 1 - codes[m]
        return codes, conf

    def _record_names(self, X, names):
        names = FC.validate_names(names, X.shape[1])
        if self.names is not None and names != self.names:
            raise FC.ContractError("Nombres/orden de rasgos distintos entre muestras")
        FC.validate_normalizer(self.norm, names)
        self.names = names

    def raw_data(self, i: int, flip: bool = False):
        key = (i, flip)
        if key not in self.cache:
            s = self.s[i]
            FC.validate_sample(s)
            data = D.to_feature_data(s, flip=flip, y=s["y"])
            self._record_names(data["X"], data["names"]); self.cache[key] = data
        return self.cache[key]

    def raw(self, i: int, flip: bool = False):
        data = self.raw_data(i, flip)
        return data["X"], data["y"]

    def features_with_mask(self, i: int, flip: bool = False):
        data = self.raw_data(i, flip)
        return D.normalize_feature_data(data, self.norm), data["y"], data["valid"]

    def features(self, i: int, flip: bool = False):
        X, y, _ = self.features_with_mask(i, flip)
        return X, y

    def label(self, i: int) -> int:
        return int(self.s[i]["y"])

    def __getitem__(self, i):
        if self.cfg is not None:
            s = self.s[i]
            FC.validate_sample(s)
            data = D.to_feature_data(s, cfg=self.cfg, rng=self.rng, y=s["y"])
            self._record_names(data["X"], data["names"])
            X, y, valid = D.normalize_feature_data(data, self.norm), data["y"], data["valid"]
        else:
            X, y, valid = self.features_with_mask(i)
        Xp, M = D.pad_batch([X], self.T, masks=[valid])
        if self.aux_names:
            # el espejo es la UNICA aumentacion que cambia y -> flip = (y != y original); asi no se consume RNG extra
            flipped = int(y) != int(self.s[i]["y"])
            codes, conf = self.aux(i, flip=flipped)
            if len(X) > self.T:
                codes[:] = -1; conf[:] = 0
            return torch.from_numpy(Xp[0]), torch.from_numpy(M[0]), torch.tensor(int(y)), i, torch.from_numpy(codes), torch.from_numpy(conf)
        return torch.from_numpy(Xp[0]), torch.from_numpy(M[0]), torch.tensor(int(y)), i


def fit_normalizer(samples, method: str = "robust") -> FeatureNormalizer:
    Xs, masks, observed_masks, names, n_frames, n_observed_frames = [], [], [], None, 0, 0
    for s in samples:
        FC.validate_sample(s)
        data = D.to_feature_data(s, y=s["y"])
        X, current_names = data["X"], data["names"]
        FC.validate_names(current_names, X.shape[1])
        if names is not None and names != current_names:
            raise FC.ContractError("Nombres/orden de rasgos distintos al ajustar normalizer")
        names = current_names; Xs.append(X); masks.append(data["feature_mask"] & data["valid"][:, None])
        observed_masks.append(data["observed_mask"] & data["valid"][:, None])
        n_frames += int(data["valid"].sum()); n_observed_frames += int(data["observed_valid"].sum())
    if names is None:
        raise ValueError("normalizer sin muestras ni esquema")
    values = np.concatenate(Xs, axis=0); valid = np.concatenate(masks, axis=0)
    norm = FeatureNormalizer(method=method, clip=8.0)
    norm.names = list(names); norm.center = np.zeros(len(names), np.float32); norm.scale = np.ones(len(names), np.float32)
    norm.skip = np.array([name.startswith(norm.skip_prefixes) for name in names], bool)
    stats = {key: [] for key in ("mean", "std", "median", "mad", "p01", "p99")}
    counts = valid.sum(axis=0).astype(int)
    for k, name in enumerate(names):
        column = values[valid[:, k], k]
        if len(column):
            fitted = FeatureNormalizer(method=method, clip=norm.clip).fit([column[:, None]], [name])
            norm.center[k], norm.scale[k] = fitted.center[0], fitted.scale[0]
            for key in stats:
                stats[key].append(fitted.stats[key][0])
        else:
            for key in stats:
                stats[key].append(0.)
    observed_counts = np.concatenate(observed_masks, axis=0).sum(axis=0).astype(int)
    norm.stats = {**stats, "n_frames": n_frames, "n_observed_frames": n_observed_frames, "valid_counts": counts.tolist(),
                  "observed_counts": observed_counts.tolist(), "supported_estimate_counts": (counts - observed_counts).tolist(),
                  "mask_policy": FC.FEATURE_MASK_POLICY, "empty_columns": [name for name, count in zip(names, counts) if count == 0]}
    return norm


def train_model(train_s, val_s, T_max=135, epochs=30, lr=2e-3, bs=32, d=96, seed=0, device=None, log=print,
                label_smoothing=0.05, patience=6, cfg: AugmentConfig | None = None, normalizer: FeatureNormalizer | None = None,
                num_workers: int = 0, amp: bool | None = None, writer=None, dropout: float = 0.2, weight_decay: float = 1e-2,
                trial=None, eval_every: int = 1, tag: str = "", aux_weight: float = 0.0, aux_names: list[str] | None = None,
                aux_min_conf: float = 0.0, *, training_intent: str = FC.TRAINING_INTENT, weapon: str = "foil",
                provenance: dict | None = None, checkpoint_dir=None, resume_from=None, on_epoch_checkpoint=None,
                experimental_cuda_resume: bool = False):
    """Native fit, optionally resumed at a committed epoch boundary without warm-start fallback.

    Checkpoints require num_workers=0 and no external Optuna trial state. The
    total epochs/OneCycle plan, batch, data/selection, normalizer and runtime must
    match. CUDA optimizer continuation needs an explicit experimental opt-in.
    """
    from . import epoch_checkpoint as EC
    checkpointing = checkpoint_dir is not None or resume_from is not None
    if len(train_s) == 0:
        raise ValueError("train vacio")
    for name, value in (("epochs", epochs), ("bs", bs), ("patience", patience), ("eval_every", eval_every)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} debe ser entero positivo")
    if not math.isfinite(aux_weight) or aux_weight < 0:
        raise ValueError("aux_weight debe ser no negativo y finito")
    if type(experimental_cuda_resume) is not bool or amp is not None and type(amp) is not bool:
        raise ValueError("AMP/resume requieren booleanos explicitos")
    if checkpointing and (num_workers != 0 or trial is not None):
        raise EC.CheckpointError("Exact epoch resume requires num_workers=0 and no external Optuna trial state")
    if on_epoch_checkpoint is not None and checkpoint_dir is None:
        raise EC.CheckpointError("Epoch callbacks require a checkpoint directory")
    split_audit = _training_split_diagnostics(train_s, val_s)
    device = str(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp = device.startswith("cuda") if amp is None else bool(amp and device.startswith("cuda"))
    if resume_from is not None and device.startswith("cuda") and not experimental_cuda_resume:
        raise EC.CheckpointError("CUDA epoch resume is experimental, not GPU-verified; set experimental_cuda_resume=True explicitly")
    restored = EC.load(resume_from) if resume_from is not None else None
    if checkpoint_dir is not None:
        latest = EC.latest_checkpoint(checkpoint_dir)
        if latest is not None and (resume_from is None or latest.resolve() != Path(resume_from).resolve()):
            raise EC.CheckpointError("Checkpoint directory already has a trajectory; resume its latest checkpoint or use a NEW directory")
    torch.manual_seed(seed); np.random.seed(seed)
    cfg = AugmentConfig() if cfg is None else cfg
    if restored is not None:
        old = restored["binding"]
        if not isinstance(old, dict) or "feature_contract" not in old or "normalizer" not in old:
            raise EC.CheckpointError("Checkpoint lacks contract/normalizer binding")
        FC.validate_contract(old["feature_contract"])
        norm = _load_normalizer(json.dumps(old["normalizer"], allow_nan=False), old["feature_contract"]["feature_names"])
        if normalizer is not None and _normalizer_dict(normalizer) != _normalizer_dict(norm):
            raise EC.CheckpointError("Supplied normalizer differs from checkpoint")
    else:
        norm = normalizer or fit_normalizer(train_s)
    aux_heads, aux_w = {}, None
    if aux_weight > 0:
        aux_heads, aux_names = _aux_heads_for(train_s, aux_names)
        if not aux_heads:
            log("aux_weight > 0 pero las muestras no traen etiquetas auxiliares: se entrena sin cabezas auxiliares")
        else:
            from .aux_targets import SCHEMA_BY_NAME
            aux_w = torch.tensor([float(SCHEMA_BY_NAME.get(n, {}).get("weight", 1.0)) for n in aux_names], device=device)
    tr = SeqData(train_s, T_max, cfg=cfg, normalizer=norm, seed=seed, aux_names=(aux_names if aux_heads else None))
    va = SeqData(val_s, T_max, cfg=None, normalizer=norm, aux_names=(aux_names if aux_heads else None)) if len(val_s) else None
    n_feat = tr.features(0)[0].shape[1]
    origin = {"train": FC.sample_digest(train_s), "val": FC.sample_digest(val_s), "seed": seed,
              "normalizer_fit": "supplied_by_caller" if normalizer is not None else "train_only", "split_diagnostics": split_audit,
              "configuration": {"T_max": T_max, "epochs": epochs, "lr": lr, "bs": bs, "d": d, "dropout": dropout,
                                "weight_decay": weight_decay, "label_smoothing": label_smoothing, "patience": patience,
                                "aux_weight": aux_weight, "aux_names": aux_names, "aux_min_conf": aux_min_conf,
                                "augmentation": cfg.to_dict()}, "caller": provenance}
    c = FC.make_contract(tr.names, T_max, training_intent, weapon=weapon, provenance=origin)
    binding = None
    if checkpointing:
        binding = json.loads(json.dumps({"checkpoint_schema": EC.SCHEMA, "feature_contract": c,
            "normalizer": _normalizer_dict(norm), "data": {"train": origin["train"], "val": origin["val"]},
            "configuration": {**origin["configuration"], "seed": seed, "device": device, "amp": amp,
                "num_workers": num_workers, "eval_every": eval_every, "training_intent": training_intent,
                "weapon": weapon, "normalizer_fit": origin["normalizer_fit"], "batches_per_epoch": math.ceil(len(tr) / bs),
                "onecycle_total_steps": epochs * math.ceil(len(tr) / bs), "caller": provenance},
            "runtime": EC.runtime_signature(device)}, allow_nan=False))
        if restored is not None and restored["binding"] != binding:
            raise EC.CheckpointError("Exact resume rejected: data/selection/configuration/batch/T_max/epoch plan/code/runtime differ; not a warm start")
    model = TemporalNet(n_feat, d=d, dropout=dropout, aux_heads=(aux_heads or None)).to(device)
    model.feature_contract = c; model.feature_names = list(tr.names); model.normalizer = norm
    no_valid_training = normalizer is None and norm.stats["n_frames"] == 0
    if no_valid_training and not checkpointing:
        model.train_info = {"status": "skipped_no_valid_training_samples", "optimizer_updates": 0, "epochs_run": 0,
                            "n_train": len(train_s), "n_val": len(val_s), "T_max": T_max, "aux_weight": aux_weight,
                            "split_diagnostics": split_audit, "mask_policy": FC.FEATURE_MASK_POLICY}
        log("entrenamiento omitido: ninguna observacion valida de ambos tiradores")
        return model.eval(), [], norm
    if aux_heads and not tr._aux_transform_safe:
        log("aux experimental: configuracion no certificada mas alla del espejo; objetivos cacheados enmascarados")
    log(f"modelo: {count_params(model):,} parametros | features={n_feat} | train={len(tr)} val={len(val_s)} | device={device} amp={amp}")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps = epochs * math.ceil(len(tr) / bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    lossf = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    dl = torch.utils.data.DataLoader(tr, batch_size=bs, shuffle=True, num_workers=num_workers, persistent_workers=num_workers > 0,
                                     pin_memory=device.startswith("cuda"), drop_last=False)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    best, best_state, best_epoch, bad, hist = None, None, None, 0, []
    optimizer_updates = skipped_samples = amp_skipped_updates = start_epoch = 0
    elapsed_before = 0.0
    stop_reason = "no_valid_training" if no_valid_training else "running"
    last_checkpoint = str(resume_from) if resume_from is not None else None
    if restored is not None:
        state = restored["state"]
        EC.restore_training(state, binding, model, opt, sched, scaler, tr, va)
        best, best_state, best_epoch, bad = state["best_loss"], state["best_state"], state["best_epoch"], state["bad"]
        hist, start_epoch = state["history"], state["next_epoch"]
        optimizer_updates, skipped_samples = state["optimizer_updates"], state["skipped_samples"]
        amp_skipped_updates, elapsed_before, stop_reason = state["amp_skipped_updates"], state["elapsed_seconds"], state["stop_reason"]
    t_start = time.perf_counter()

    def commit_epoch(next_epoch):
        nonlocal last_checkpoint
        if checkpoint_dir is None:
            return
        if EC.runtime_signature(device) != binding["runtime"]:
            raise EC.CheckpointError("Runtime/thread/code budget changed during fit; keep the prior committed checkpoint")
        rng = EC.capture_rng(tr, va, cuda=device.startswith("cuda"))
        state = {"current": model.state_dict(), "best_state": best_state, "best_loss": best, "best_epoch": best_epoch,
                 "bad": bad, "history": hist, "next_epoch": next_epoch, "optimizer_updates": optimizer_updates,
                 "skipped_samples": skipped_samples, "amp_skipped_updates": amp_skipped_updates,
                 "optimizer": opt.state_dict(), "scheduler": sched.state_dict(), "scaler": scaler.state_dict(),
                 "rng": rng, "stop_reason": stop_reason, "elapsed_seconds": elapsed_before + time.perf_counter() - t_start,
                 "model_training": model.training}
        path = EC.save(checkpoint_dir, binding, state)
        last_checkpoint = str(path)
        if on_epoch_checkpoint is not None:
            try:
                on_epoch_checkpoint({"path": str(path), "next_epoch": next_epoch, "stop_reason": stop_reason,
                                     "optimizer_updates": optimizer_updates, "binding_sha256": EC.digest(binding)})
            finally:
                EC.restore_rng(rng, tr, va, cuda=device.startswith("cuda"))

    if restored is None:
        commit_epoch(0)
    if stop_reason not in EC.TERMINAL:
        for ep in range(start_epoch, epochs):
            model.train(); tl = n = 0; tla = 0.0; t_ep = time.perf_counter()
            order = []
            for batch in dl:
                order.extend(int(i) for i in batch[3])
                keep = batch[1].sum(1) > 0
                skipped_samples += int((~keep).sum())
                if not bool(keep.any()):
                    continue
                X, M, y = batch[0][keep].to(device, non_blocking=True), batch[1][keep].to(device, non_blocking=True), batch[2][keep].to(device, non_blocking=True)
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                    if aux_heads:
                        logits, _, aux_out = model(X, M, return_aux=True)
                        loss = lossf(logits.float(), y)
                        la = aux_loss(aux_out, batch[4][keep].to(device), batch[5][keep].to(device), aux_names, aux_w, aux_min_conf)
                        loss = loss + aux_weight * la; tla += float(la.item()) * len(y)
                    else:
                        logits, _ = model(X, M)
                        loss = lossf(logits.float(), y)
                if not bool(torch.isfinite(loss)):
                    raise ValueError("Nonfinite training loss; prior epoch checkpoint preserved")
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward(); scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                previous_scale = scaler.get_scale()
                scaler.step(opt); scaler.update()
                if not amp or scaler.get_scale() >= previous_scale:
                    optimizer_updates += 1
                    sched.step()
                else:
                    amp_skipped_updates += 1
                tl += loss.item() * len(y); n += len(y)
            rec = {"epoch": ep, "train_loss": tl / n if n else None, "n_scored": n, "skipped_samples": skipped_samples,
                   "lr": opt.param_groups[0]["lr"], "sec": round(time.perf_counter() - t_ep, 1),
                   "optimizer_updates": optimizer_updates, "amp_skipped_updates": amp_skipped_updates,
                   "sample_order_sha256": EC.digest(order), "n_presented": len(order)}
            if n == 0:
                log(f"ep {ep:02d}: omitida, ninguna muestra con frames validos")
            else:
                if aux_heads:
                    rec["train_aux_loss"] = tla / n
                if va is not None and (ep % eval_every == 0 or ep == epochs - 1):
                    ev = evaluate(model, va, device)
                    rec.update(val_loss=ev["loss"], val_acc=ev["acc"], val_acc_2l=ev.get("acc_2l"), val_n_scored=ev.get("n_scored", 0))
                    if ev["loss"] is None:
                        log(f"ep {ep:02d}: validacion sin muestras utilizables; no hay mejor checkpoint por validacion")
                    else:
                        if not math.isfinite(ev["loss"]):
                            raise ValueError("Nonfinite validation loss; prior epoch checkpoint preserved")
                        if ev.get("aux_acc"):
                            rec["val_aux_acc"] = ev["aux_acc"]
                            values = [value for value in ev["aux_acc"].values() if value is not None]
                            rec["val_aux_acc_mean"] = float(np.mean(values)) if values else None
                        if best is None or ev["loss"] < best - 1e-4:
                            best, best_epoch, bad = ev["loss"], ep, 0
                            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                        else:
                            bad += 1
                        if trial is not None:
                            trial.report(ev["loss"], ep)
                            if trial.should_prune():
                                hist.append(rec); _tb(writer, rec, tag)
                                import optuna
                                raise optuna.TrialPruned()
                        if bad >= patience:
                            stop_reason = "early_stopped"
                        log(f"ep {ep:02d} train_loss {rec['train_loss']:.3f} | val_loss {ev['loss']:.3f} | {rec['sec']} s")
                else:
                    log(f"ep {ep:02d} train_loss {rec['train_loss']:.3f} | {rec['sec']} s")
            hist.append(rec); _tb(writer, rec, tag)
            if stop_reason == "running" and ep + 1 == epochs:
                stop_reason = "complete"
            commit_epoch(ep + 1)
            if stop_reason == "early_stopped":
                log("early stopping")
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    if no_valid_training:
        model.eval()
    model.normalizer = norm
    model.train_info = {"epochs_run": len(hist), "optimizer_updates": optimizer_updates, "skipped_samples": skipped_samples,
                        "status": "trained" if optimizer_updates else "skipped_no_valid_training_samples", "mask_policy": FC.FEATURE_MASK_POLICY,
                        "best_val_loss": best, "best_epoch": best_epoch, "seconds": round(elapsed_before + time.perf_counter() - t_start, 1),
                        "n_train": len(train_s), "n_val": len(val_s), "d": d, "lr": lr, "bs": bs, "dropout": dropout, "aug": cfg.to_dict(),
                        "T_max": T_max, "feature_schema_version": c["feature_schema_version"], "training_intent": training_intent,
                        "weapon": c["weapon"], "aux_weight": aux_weight, "aux_loss_reduction": "batch_x_all_configured_head_weights",
                        "split_diagnostics": split_audit, "amp_skipped_updates": amp_skipped_updates, "stop_reason": stop_reason,
                        "resumed_from_epoch": start_epoch if restored is not None else None, "epoch_checkpoint": last_checkpoint,
                        "epoch_resume_scope": "same_runtime_num_workers_0" if checkpointing else None,
                        "cuda_resume_experimental": bool(restored is not None and device.startswith("cuda"))}
    if aux_heads:
        model.train_info.update({"aux_weight": aux_weight, "aux_names": list(aux_names), "aux_min_conf": aux_min_conf})
    return model, hist, norm


def _aux_heads_for(samples, aux_names: list[str] | None = None) -> tuple[dict, list[str]]:
    """{nombre: n_clases} de las etiquetas auxiliares presentes en las muestras (Store con aux.npy) segun aux_targets.AUX_SCHEMA."""
    try:
        from .aux_targets import SCHEMA_BY_NAME
    except Exception:
        return {}, []
    s0 = samples[0] if len(samples) else {}
    present = list(s0.get("aux_names") or [])
    if not present:
        return {}, []
    names = [n for n in (aux_names or present) if n in present and n in SCHEMA_BY_NAME]
    return {n: int(SCHEMA_BY_NAME[n]["n_classes"]) for n in names}, names


def aux_loss(aux_out: dict, codes: torch.Tensor, conf: torch.Tensor, names: list[str], weights: torch.Tensor | None = None,
             min_conf: float = 0.0) -> torch.Tensor:
    """CE con pesos heuristicos no calibrados; denominador B * suma de pesos de TODAS las cabezas configuradas.
    La cobertura baja y el peso bajo reducen la contribucion; no se renormalizan a una cabeza/lote completos.
    Codigos ausentes/fuera de rango y pesos no finitos o fuera de [0,1] se enmascaran. Cero conserva gradiente."""
    if codes.ndim != 2 or codes.shape != conf.shape or codes.shape[1] != len(names) or len(set(names)) != len(names):
        raise ValueError("aux_loss: dimensiones/nombres no alineados")
    if not math.isfinite(min_conf) or not 0 <= min_conf <= 1:
        raise ValueError("aux_min_conf debe estar en [0,1]")
    if weights is not None and tuple(weights.shape) != (len(names),):
        raise ValueError("aux_loss: pesos de cabezas no alineados")
    total = sum((v.float().reshape(-1)[:0].sum() for v in aux_out.values()), codes.new_zeros((), dtype=torch.float32))
    if not aux_out:
        total.requires_grad_(True)
    wsum = 0.0
    for k, n in enumerate(names):
        wk = float(weights[k]) if weights is not None else 1.0
        if not math.isfinite(wk) or wk < 0:
            raise ValueError("aux_loss: peso de cabeza invalido")
        wsum += wk
        if n not in aux_out or wk == 0:
            continue
        logits = aux_out[n].float()
        if logits.ndim != 2 or logits.shape[0] != codes.shape[0]:
            raise ValueError("aux_loss: logits no alineados")
        c = codes[:, k]; w = conf[:, k].float()
        m = (c >= 0) & (c < logits.shape[1]) & (c == c.long()) & torch.isfinite(w) & (w > 0) & (w >= min_conf) & (w <= 1)
        m = m & torch.isfinite(logits).all(-1)
        if bool(m.any()):
            ce = Fn.cross_entropy(logits[m], c[m].long(), reduction="none")
            total = total + wk * (ce * w[m]).sum()
    denominator = codes.shape[0] * wsum
    return total / denominator if denominator > 0 else total


def _tb(writer, rec: dict, tag: str = ""):
    if writer is None:
        return
    pre = f"{tag}/" if tag else ""
    for k, v in rec.items():
        if k != "epoch" and v is not None and isinstance(v, (int, float)) and not (isinstance(v, float) and math.isnan(v)):
            writer.add_scalar(pre + k, v, rec["epoch"])
    writer.flush()


def _predict_view(model, data, idx, flip, device, contract):
    items = [data.features_with_mask(i, flip) for i in idx]
    Xs, masks = [item[0] for item in items], [item[2] for item in items]
    for X in Xs:
        FC.validate_features(X, data.names, contract)
    Xp, M = D.pad_batch(Xs, data.T, masks=masks)
    keep = M.sum(1) > 0
    probs = np.full((len(items), 2), np.nan, np.float32)
    if keep.any():
        logits = model(torch.from_numpy(Xp[keep]).to(device), torch.from_numpy(M[keep]).to(device))[0].float()
        probs[keep] = torch.softmax(logits, -1).cpu().numpy()
    return probs


@torch.no_grad()
def predict(model, data: SeqData, device=None, tta_flip: bool = True, bs: int = 256, *, temperature=None,
            allow_legacy: bool = False, legacy_contract: dict | None = None) -> np.ndarray:
    """Probabilidades (N,2), NaN en muestras omitidas; ninguna mascara vacia llega al modelo. Temperatura tras TTA."""
    c = FC.resolve_contract(model, data.T, allow_legacy=allow_legacy, legacy_contract=legacy_contract)
    if data.norm is None:
        data.norm = getattr(model, "normalizer", None)
    FC.validate_normalizer(data.norm, c["feature_names"])
    temperature = FC.resolve_temperature(model, temperature)
    device = device or next(model.parameters()).device
    from .portable_contract import validate_prediction_request
    validate_prediction_request(model, device, data.norm, temperature)
    model.eval(); N = len(data)
    probs = np.full((N, 2), np.nan, np.float32)
    if FC.model_training_skipped(model):
        return probs
    for s0 in range(0, N, bs):
        idx = range(s0, min(N, s0 + bs))
        p = _predict_view(model, data, idx, False, device, c)
        if tta_flip:
            pf = _predict_view(model, data, idx, True, device, c)[:, ::-1]
            p = (p + pf) / 2
        keep = np.isfinite(p).all(axis=1)
        if keep.any():
            p[keep] = FC.scale_probabilities(p[keep], temperature)
        probs[s0:s0 + len(idx)] = p
    return probs


def evaluate(model, data: SeqData, device=None) -> dict:
    split_diagnostics = _split_diagnostics(_sample_rows(data.s))
    if len(data) == 0:
        return {"loss": None, "acc": None, "n_scored": 0, "n_abstained": 0, "split_diagnostics": split_diagnostics}
    probs = predict(model, data, device, tta_flip=False, temperature=1.0)
    y = np.array([data.label(i) for i in range(len(data))])
    keep = np.isfinite(probs).all(axis=1)
    out = {"loss": float(-np.mean(np.log(probs[keep, y[keep]] + 1e-7))) if keep.any() else None,
           "acc": float((probs[keep].argmax(1) == y[keep]).mean()) if keep.any() else None,
           "n_scored": int(keep.sum()), "n_abstained": int((~keep).sum()), "split_diagnostics": split_diagnostics}
    try:
        nl = np.array([_num(data.s[i]["row"].get("n_valid_lights")) or 0 for i in range(len(data))])
        m2 = (nl == 2) & keep
        out["acc_2l"] = float((probs.argmax(1)[m2] == y[m2]).mean()) if m2.sum() >= 1 else None
    except Exception:
        out["acc_2l"] = None
    if getattr(model, "aux_heads", None):
        try:
            out["aux_acc"] = {k: v["acc"] for k, v in aux_accuracy(model, data, device).items()}
        except Exception as e:
            out["aux_acc"] = None; out["aux_error"] = repr(e)
    return out


@torch.no_grad()
def aux_accuracy(model, data: SeqData, device=None, bs: int = 256) -> dict:
    """Acuerdo con detectores experimentales (sin espejo), no accuracy gold ni prueba de ausencia de fuga.
    Devuelve n/acc por compatibilidad y explicita target_kind. Solo cuentan objetivos cubiertos y temporalmente validos."""
    heads = getattr(model, "aux_heads", None) or {}
    if not heads or len(data) == 0 or FC.model_training_skipped(model):
        return {}
    contract = FC.resolve_contract(model, data.T)
    if data.norm is None:
        data.norm = getattr(model, "normalizer", None)
    names = list(heads.keys())
    if not data.aux_names or any(n not in data.aux_names for n in names):
        data = SeqData(data.s, data.T, cfg=None, normalizer=data.norm, aux_names=names)
    device = device or next(model.parameters()).device
    model.eval(); N = len(data)
    hit = {n: 0 for n in names}; cnt = {n: 0 for n in names}
    for s0 in range(0, N, bs):
        idx = range(s0, min(N, s0 + bs))
        items = [data.features_with_mask(i, False) for i in idx]
        Xs = [item[0] for item in items]
        for X in Xs: FC.validate_features(X, data.names, contract)
        Xp, M = D.pad_batch(Xs, data.T, masks=[item[2] for item in items])
        keep = M.sum(1) > 0
        if not keep.any():
            continue
        codes = np.stack([data.aux(i, False)[0] for i in idx])[keep]
        _, _, aux = model(torch.from_numpy(Xp[keep]).to(device), torch.from_numpy(M[keep]).to(device), return_aux=True)
        for n in names:
            k = data.aux_names.index(n); c = codes[:, k]; m = c >= 0
            if m.any():
                pred = aux[n].float().argmax(-1).cpu().numpy()
                hit[n] += int((pred[m] == c[m]).sum()); cnt[n] += int(m.sum())
    return {n: {"n": cnt[n], "acc": (hit[n] / cnt[n] if cnt[n] else None), "target_kind": "experimental_detector_not_gold"} for n in names}


def optuna_search(train_s, val_s, n_trials: int = 20, timeout: float | None = None, T_max: int = 135, epochs: int = 20, device=None,
                  writer=None, log=print, seed: int = 0, bs_default: int = 64):
    """Busqueda de hiperparametros con Optuna (TPE + poda por mediana) sobre val_loss. Devuelve el estudio."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    from .augment import AugmentConfig as AC

    def objective(trial):
        d = trial.suggest_categorical("d", [48, 64, 96, 128])
        lr = trial.suggest_float("lr", 3e-4, 5e-3, log=True)
        dropout = trial.suggest_float("dropout", 0.05, 0.4)
        wd = trial.suggest_float("weight_decay", 1e-4, 5e-2, log=True)
        ls = trial.suggest_float("label_smoothing", 0.0, 0.15)
        p_tw = trial.suggest_float("p_timewarp", 0.0, 0.8); p_do = trial.suggest_float("p_dropout", 0.0, 0.8); jit = trial.suggest_float("jitter", 0.0, 0.04)
        cfg = AC(p_timewarp=p_tw, p_dropout=p_do, p_jitter=1.0 if jit > 0 else 0.0, jitter_torso_frac=max(jit, 1e-3))
        model, hist, _ = train_model(train_s, val_s, T_max=T_max, epochs=epochs, lr=lr, bs=bs_default, d=d, seed=seed, device=device,
                                     label_smoothing=ls, cfg=cfg, dropout=dropout, weight_decay=wd, trial=trial, log=lambda *_: None,
                                     writer=writer, tag=f"trial{trial.number}")
        best = min((h["val_loss"] for h in hist if h.get("val_loss") is not None), default=float("inf"))
        trial.set_user_attr("val_acc", max((h["val_acc"] for h in hist if h.get("val_acc") is not None), default=None))
        trial.set_user_attr("epochs", len(hist))
        log(f"trial {trial.number}: val_loss {best:.3f} | d={d} lr={lr:.1e} do={dropout:.2f} | {trial.user_attrs}")
        return best

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=4, n_warmup_steps=3))
    study.optimize(objective, n_trials=n_trials, timeout=timeout, gc_after_trial=True)
    return study


def cfg_from_params(params: dict) -> tuple[AugmentConfig, dict]:
    """Traduce los parametros de un trial de Optuna a (AugmentConfig, kwargs de train_model)."""
    from .augment import AugmentConfig as AC
    jit = params.get("jitter", 0.02)
    cfg = AC(p_timewarp=params.get("p_timewarp", 0.5), p_dropout=params.get("p_dropout", 0.5), p_jitter=1.0 if jit > 0 else 0.0, jitter_torso_frac=max(jit, 1e-3))
    kw = {k: params[k] for k in ("d", "lr", "dropout", "weight_decay", "label_smoothing") if k in params}
    return cfg, kw


def _strict_json(payload):
    def pairs(items):
        out = {}
        for k, v in items:
            if k in out:
                raise FC.ContractError(f"Clave JSON duplicada: {k}")
            out[k] = v
        return out
    def invalid(value):
        raise FC.ContractError(f"Valor JSON no finito: {value}")
    def finite_float(text):
        value = float(text)
        if not math.isfinite(value):
            invalid(text)
        return value
    def bounded_int(text):
        if len(text.lstrip("-")) > 20:
            raise FC.ContractError("Entero JSON fuera de limites")
        return int(text)
    try:
        value = json.loads(payload, object_pairs_hook=pairs, parse_constant=invalid, parse_float=finite_float, parse_int=bounded_int)
    except (ValueError, UnicodeError, RecursionError) as error:
        raise FC.ContractError(f"JSON invalido: {error}") from error
    if not isinstance(value, dict):
        raise FC.ContractError("El objeto JSON debe ser un diccionario")
    stack, nodes = [(value, 0)], 0
    while stack:
        item, depth = stack.pop(); nodes += 1
        if depth > 64 or nodes > 2_000_000:
            raise FC.ContractError("JSON excede limites de profundidad/nodos")
        if isinstance(item, dict):
            if any(len(key) > 4096 for key in item):
                raise FC.ContractError("Clave JSON demasiado larga")
            stack.extend((v, depth + 1) for v in item.values())
        elif isinstance(item, list):
            stack.extend((v, depth + 1) for v in item)
    return value


def _bundle_entries(path):
    import stat, zipfile, zlib
    from . import portable_contract as PC
    path = Path(path)
    if path.stat().st_size > max(sum(BUNDLE_ENTRY_LIMITS.values()), sum(PC.ENTRY_LIMITS.values())) + 65536:
        raise FC.ContractError("Bundle demasiado grande")
    try:
        with zipfile.ZipFile(path) as z:
            entries = z.infolist()
            names = [entry.filename for entry in entries]
            portable = "weights.bin" in names or "attestation.json" in names or "conformance.json" in names
            limits = PC.ENTRY_LIMITS if portable else BUNDLE_ENTRY_LIMITS
            required = set(PC.REQUIRED_ENTRIES) if portable else {"model.pt", "meta.json"}
            if len(names) != len(set(names)) or not required <= set(names) or not set(names) <= set(limits):
                raise FC.ContractError("Entradas ZIP no permitidas, duplicadas o incompletas")
            if path.stat().st_size > sum(limits.values()) + 65536 or sum(entry.file_size for entry in entries) > sum(limits.values()):
                raise FC.ContractError("ZIP descomprimido demasiado grande")
            for entry in entries:
                mode = stat.S_IFMT(entry.external_attr >> 16)
                if entry.is_dir() or mode not in (0, stat.S_IFREG) or entry.flag_bits & 1:
                    raise FC.ContractError("ZIP con directorio, enlace o cifrado no permitido")
                if entry.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
                    raise FC.ContractError("Compresion ZIP no permitida")
                limit = limits[entry.filename]
                if entry.file_size < 1 or entry.file_size > limit or entry.file_size > max(1, entry.compress_size) * 1000:
                    raise FC.ContractError("Limite de tamano o expansion ZIP excedido")
            out = {}
            for entry in entries:
                with z.open(entry) as stream:
                    payload = stream.read(limits[entry.filename] + 1)
                if len(payload) != entry.file_size:
                    raise FC.ContractError("Tamano ZIP inconsistente")
                out[entry.filename] = payload
            return out
    except (zipfile.BadZipFile, EOFError, zlib.error) as error:
        raise FC.ContractError("ZIP corrupto") from error


def _load_weights(payload):
    import io, stat, zipfile
    from pathlib import PurePosixPath
    if len(payload) > BUNDLE_ENTRY_LIMITS["model.pt"]:
        raise FC.ContractError("Checkpoint excede limite de tamano")
    buffer = io.BytesIO(payload)
    if zipfile.is_zipfile(buffer):
        with zipfile.ZipFile(buffer) as z:
            entries = z.infolist()
            names = [entry.filename for entry in entries]
            if len(entries) > 4096 or len(set(names)) != len(names):
                raise FC.ContractError("Checkpoint ZIP con entradas duplicadas o excesivas")
            if sum(entry.file_size for entry in entries) > BUNDLE_ENTRY_LIMITS["model.pt"]:
                raise FC.ContractError("Checkpoint ZIP descomprimido excede limite de tamano")
            for entry in entries:
                name = PurePosixPath(entry.filename)
                if (name.is_absolute() or ".." in name.parts or "\\" in entry.filename or ":" in entry.filename
                        or stat.S_IFMT(entry.external_attr >> 16) not in (0, stat.S_IFREG) or entry.flag_bits & 1
                        or entry.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)):
                    raise FC.ContractError("Checkpoint ZIP contiene una entrada insegura")
        buffer.seek(0)
    return torch.load(buffer, map_location="cpu", weights_only=True)


def _model_class(arch):
    if not isinstance(arch, str):
        raise FC.ContractError("arch debe ser texto")
    if arch == "temporalnet":
        return TemporalNet
    from .models_zoo import MODEL_ZOO
    if arch not in MODEL_ZOO:
        raise FC.ContractError(f"Arquitectura no permitida: {arch}")
    return MODEL_ZOO[arch]


def _architecture(model):
    import inspect
    arch = getattr(model, "arch_name", "temporalnet")
    cls = _model_class(arch)
    if type(model) is not cls:
        raise FC.ContractError("La clase real no coincide con arch; no se serializan wrappers desconocidos")
    kw = dict(getattr(model, "model_kw", {}) or {})
    if arch == "temporalnet":
        actual = {"d": model.inp[1].out_features, "n_classes": model.head[1].out_features,
                  "tcn_dilations": [b.conv1.dilation[0] for b in model.tcn], "n_tf_layers": len(model.tf.layers),
                  "n_heads": model.tf.layers[0].self_attn.num_heads, "dropout": model.head[0].p,
                  "aux_heads": dict(model.aux_heads)}
        kw.update(actual)
    else:
        for name, parameter in inspect.signature(cls).parameters.items():
            if name not in ("n_features", "names") and parameter.default is not inspect.Parameter.empty and parameter.kind != inspect.Parameter.VAR_KEYWORD:
                kw.setdefault(name, parameter.default)
        kw["d"] = model.head[-1].in_features
        kw["dropout"] = model.head[0].p
        kw["n_classes"] = model.head[-1].out_features
    return arch, json.loads(json.dumps(kw, allow_nan=False))


def _checked_model(arch, n_features, kw, names, state):
    import inspect
    cls = _model_class(arch)
    allowed = {n for n, p in inspect.signature(cls).parameters.items() if n not in ("n_features", "names") and p.kind != inspect.Parameter.VAR_KEYWORD}
    if not isinstance(kw, dict) or set(kw) - allowed:
        raise FC.ContractError("model_kw contiene parametros desconocidos; no se ignoran")
    if type(n_features) is not int or not 1 <= n_features <= FC.MAX_FEATURES:
        raise FC.ContractError("n_features invalido")
    for name, value in kw.items():
        if name == "aux_heads":
            if not isinstance(value, dict) or len(value) > 64 or any(not isinstance(k, str) or not k.replace("_", "").isalnum() or type(v) is not int or not 2 <= v <= 256 for k, v in value.items()):
                raise FC.ContractError("aux_heads invalido")
        elif name == "tcn_dilations":
            if not isinstance(value, (list, tuple)) or not 1 <= len(value) <= 16 or any(type(v) is not int or not 1 <= v <= 256 for v in value):
                raise FC.ContractError("tcn_dilations invalido")
        elif name == "dropout":
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value < 1:
                raise FC.ContractError("dropout invalido")
        elif isinstance(value, bool):
            if name not in ("input_norm", "share_fencer", "causal_conv", "bidirectional"):
                raise FC.ContractError(f"model_kw.{name} invalido")
        elif value is not None and (type(value) is not int or not 1 <= value <= (16 if name in ("n_layers", "n_blocks", "n_tf_layers", "n_heads", "expand", "ff_mult") else 1024)):
            raise FC.ContractError(f"model_kw.{name} fuera de limites")
    if kw.get("n_classes", 2) != 2:
        raise FC.ContractError("El contrato requiere dos clases ordenadas left/right")
    if not isinstance(state, dict) or not state or any(not isinstance(k, str) or not isinstance(v, torch.Tensor) or v.layout != torch.strided for k, v in state.items()):
        raise FC.ContractError("state_dict invalido")
    if sum(v.numel() * v.element_size() for v in state.values()) > BUNDLE_ENTRY_LIMITS["model.pt"]:
        raise FC.ContractError("state_dict demasiado grande")
    try:
        with torch.device("meta"):
            model = cls(n_features, **kw) if arch == "temporalnet" else cls(n_features, names=names, **kw)
    except (TypeError, ValueError, AssertionError, RuntimeError, IndexError, OverflowError) as error:
        raise FC.ContractError(f"Arquitectura/model_kw no construible: {error}") from error
    if sum(v.numel() for v in model.parameters()) > MAX_MODEL_PARAMETERS:
        raise FC.ContractError("Arquitectura excede el limite de parametros")
    expected = model.state_dict()
    if expected.keys() != state.keys() or any(expected[k].shape != state[k].shape or expected[k].dtype != state[k].dtype for k in expected):
        raise FC.ContractError("state_dict no corresponde a arch/model_kw")
    if any((v.is_floating_point() or v.is_complex()) and not bool(torch.isfinite(v).all()) for v in state.values()):
        raise FC.ContractError("Pesos no finitos")
    model = model.to_empty(device="cpu")
    model.load_state_dict(state, strict=True)
    model.arch_name = arch; model.model_kw = dict(kw); model.n_features = n_features; model.d_model = kw.get("d")
    return model


def _normalizer_dict(norm):
    return {"method": norm.method, "clip": norm.clip, "skip_prefixes": list(norm.skip_prefixes), "eps": norm.eps,
            "names": norm.names, "center": norm.center.tolist(), "scale": norm.scale.tolist(), "skip": norm.skip.tolist(), "stats": norm.stats}


def _load_normalizer(payload, names):
    d = _strict_json(payload)
    required = {"method", "clip", "skip_prefixes", "eps", "names", "center", "scale", "skip"}
    if not required <= set(d) or set(d) - required - {"stats"} or d.get("method") not in ("robust", "zscore"):
        raise FC.ContractError("normalizer invalido/incompleto")
    if (not isinstance(d["skip"], list) or len(d["skip"]) != len(names) or any(type(v) is not bool for v in d["skip"])
            or d["names"] != list(names) or not isinstance(d["skip_prefixes"], list) or len(d["skip_prefixes"]) > 128
            or any(not isinstance(v, str) or len(v) > 256 for v in d["skip_prefixes"]) or not isinstance(d.get("stats", {}), dict)):
        raise FC.ContractError("normalizer: nombres/orden/skip invalidos")
    for key in ("clip", "eps"):
        if type(d[key]) not in (int, float) or not math.isfinite(d[key]):
            raise FC.ContractError(f"normalizer.{key} invalido")
    for key in ("center", "scale"):
        if (not isinstance(d[key], list) or len(d[key]) != len(names)
                or any(type(v) not in (int, float) or not math.isfinite(v) or abs(v) > np.finfo(np.float32).max for v in d[key])):
            raise FC.ContractError(f"normalizer.{key} invalido")
    norm = FeatureNormalizer(d["method"], d["clip"], tuple(d["skip_prefixes"]), d["eps"])
    norm.names = d["names"]; norm.center = np.asarray(d["center"], np.float32); norm.scale = np.asarray(d["scale"], np.float32)
    norm.skip = np.asarray(d["skip"], bool); norm.stats = d.get("stats", {})
    FC.validate_normalizer(norm, names)
    return norm


def save_bundle(path_zip: str | Path, model, meta: dict | None = None, *, feature_contract: dict | None = None,
                portable: bool = False) -> Path:
    """New bundle, never overwrite. Default v2 stays exact-runtime (including custom F).

    portable=True opts into standard-78 v3 AST/spec + CPU-eval conformance, with
    numeric-only weights and the original training contract preserved. It is not
    a legacy upgrade, training evidence, authenticity check or GPU certificate.
    """
    import io, zipfile, datetime, hashlib
    if type(portable) is not bool:
        raise FC.ContractError("portable debe ser booleano explicito")
    if portable:
        from .portable_contract import export_portable_bundle
        return export_portable_bundle(path_zip, model, meta, feature_contract=feature_contract)
    if hasattr(model, "portable_attestation") or hasattr(model, "portable_verification"):
        raise FC.ContractError("No se rebautiza un bundle portable importado como entrenamiento nativo; conserve sus bytes y certificado")
    path_zip = Path(path_zip)
    if path_zip.exists():
        raise FileExistsError(path_zip)
    if getattr(model, "legacy_unverified", False):
        raise FC.ContractError("No se puede convertir un modelo legacy en uno verificado al volver a guardarlo")
    meta = dict(meta or {})
    contracts = [c for c in (feature_contract, getattr(model, "feature_contract", None), meta.get("feature_contract"),
                            (getattr(model, "meta", {}) or {}).get("feature_contract")) if c is not None]
    c = FC.validate_contract(contracts[0] if contracts else None)
    if any(FC.validate_contract(other) != c for other in contracts[1:]):
        raise FC.ContractError("Contratos de modelo/metadatos contradictorios")
    for names in (getattr(model, "feature_names", None), meta.get("feature_names")):
        if names is not None and list(names) != c["feature_names"]:
            raise FC.ContractError("feature_names u orden no coinciden con el contrato")
    if meta.get("feature_names") is not None:
        meta["feature_names"] = list(meta["feature_names"])
    if getattr(model, "n_features", c["n_features"]) != c["n_features"]:
        raise FC.ContractError("n_features no coincide con el contrato")
    norm = getattr(model, "normalizer", None); FC.validate_normalizer(norm, c["feature_names"])
    arch, model_kw = _architecture(model)
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    _checked_model(arch, c["n_features"], model_kw, c["feature_names"], state)
    aux_heads = dict(getattr(model, "aux_heads", {}) or {})
    reserved = {"arch": arch, "model_kw": model_kw, "n_features": c["n_features"], "d": model_kw["d"],
                "feature_schema_version": c["feature_schema_version"], "feature_names": c["feature_names"], "feature_contract": c}
    for key, value in reserved.items():
        if key in meta and meta[key] != value:
            raise FC.ContractError(f"Metadato contradictorio: {key}")
    meta.update(reserved); meta["params"] = count_params(model); meta["bundle_format_version"] = 2
    meta.setdefault("created", datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"))
    if aux_heads:
        meta["aux_heads"] = aux_heads     # cabezas auxiliares (etiquetas debiles, aux_targets); vacio/ausente = modelo de siempre
    meta.setdefault("train_info", getattr(model, "train_info", None))
    meta.setdefault("temperature", FC.resolve_temperature(model))
    if meta.get("temperature_application", "post_tta_probability_power") != "post_tta_probability_power":
        raise FC.ContractError("Metodo de temperatura incompatible")
    meta["temperature_application"] = "post_tta_probability_power"
    FC.resolve_temperature(model, meta["temperature"])
    model_data = io.BytesIO()
    torch.save({"state_dict": state, "n_features": c["n_features"], "d": model_kw["d"], "arch": arch,
                "model_kw": model_kw, "feature_contract": c, "bundle_format_version": 2}, model_data)
    payloads = {"model.pt": model_data.getvalue()}
    if norm is not None:
        payloads["normalizer.json"] = json.dumps(_normalizer_dict(norm), allow_nan=False).encode("utf-8")
    meta["artifact_sha256"] = {name: hashlib.sha256(value).hexdigest() for name, value in payloads.items()}
    payloads["meta.json"] = json.dumps(meta, ensure_ascii=False, indent=1, allow_nan=False).encode("utf-8")
    if any(len(payload) > BUNDLE_ENTRY_LIMITS[name] for name, payload in payloads.items()):
        raise FC.ContractError("Bundle excede los limites de tamano")
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for name, payload in payloads.items():
            z.writestr(name, payload)
    path_zip.parent.mkdir(parents=True, exist_ok=True)
    with path_zip.open("xb") as stream:
        stream.write(archive.getvalue())
    return path_zip


def load_bundle(path_zip: str | Path, device=None, *, allow_legacy: bool = False, legacy_contract: dict | None = None,
                expected_contract: dict | None = None):
    """Safe load without extraction: exact-runtime v2, or CPU-conformant portable v3.

    v3 defaults to CPU even on a CUDA host; its original training contract stays
    unchanged and model.portable_verification holds the separate local receipt.
    Legacy still requires opt-in and remains unverified, never portable by opt-in.
    """
    import hashlib, warnings
    payloads = _bundle_entries(path_zip)
    meta = _strict_json(payloads["meta.json"])
    if meta.get("bundle_format_version") == 3 or "weights.bin" in payloads:
        from .portable_contract import load_portable_bundle
        return load_portable_bundle(payloads, meta, device=device, expected_contract=expected_contract)
    c = meta.get("feature_contract")
    if c is not None and not isinstance(c, dict):
        raise FC.ContractError("feature_contract debe ser un diccionario")
    legacy = c is None or "feature_schema_version" not in c
    if legacy:
        warnings.warn("Legacy bundle sin version de rasgos: compatibilidad semantica desconocida", FC.LegacyContractWarning, stacklevel=2)
        if not allow_legacy:
            raise FC.ContractError("Legacy bundle rechazado por defecto; reentrene o use opt-in explicito")
        c = FC.validate_contract(legacy_contract) if legacy_contract is not None else None
    else:
        c = FC.validate_contract(c)
        if meta.get("bundle_format_version") != 2 or meta.get("feature_schema_version") != c["feature_schema_version"]:
            raise FC.ContractError("Version del bundle/metadatos contradictoria")
        hashes = meta.get("artifact_sha256", {})
        if set(hashes) != set(payloads) - {"meta.json"} or any(hashlib.sha256(payloads[name]).hexdigest() != digest for name, digest in hashes.items()):
            raise FC.ContractError("Hash/contenido de artefactos inconsistente")
    if expected_contract is not None:
        expected = FC.validate_contract(expected_contract)
        if c is None or any(c[key] != expected[key] for key in expected if key != "provenance"):
            raise FC.ContractError("El bundle no coincide con expected_contract")
    ck = _load_weights(payloads["model.pt"])
    if not isinstance(ck, dict):
        raise FC.ContractError("Checkpoint invalido")
    arch = ck.get("arch", "temporalnet")
    kw = dict(ck.get("model_kw") or {}); kw.setdefault("d", ck.get("d"))
    if legacy and meta.get("aux_heads") and "aux_heads" not in kw:
        kw["aux_heads"] = meta["aux_heads"]
    names = c["feature_names"] if c is not None else meta.get("feature_names")
    if names is not None:
        FC.validate_names(names, ck.get("n_features"))
    if c is not None and (ck.get("n_features") != c["n_features"] or (meta.get("feature_names") is not None and meta["feature_names"] != names)):
        raise FC.ContractError("Nombres/tamano de metadatos no coinciden con el contrato")
    if not legacy:
        if ck.get("feature_contract") != c or ck.get("bundle_format_version") != 2:
            raise FC.ContractError("Contrato de checkpoint y meta.json contradictorios")
        for key in ("arch", "model_kw", "n_features", "d"):
            if ck.get(key) != meta.get(key):
                raise FC.ContractError(f"Checkpoint y meta.json difieren en {key}")
        if "d" not in kw or kw["d"] != ck.get("d"):
            raise FC.ContractError("d y model_kw.d contradictorios")
    model = _checked_model(arch, ck.get("n_features"), kw, names, ck.get("state_dict"))
    if "normalizer.json" in payloads:
        if names is None:
            raise FC.ContractError("No se puede validar el normalizer sin nombres explicitos")
        model.normalizer = _load_normalizer(payloads["normalizer.json"], names)
    model.feature_names = names; model.meta = meta
    model.legacy_unverified = legacy
    if legacy:
        model.legacy_contract = c
        model.meta["legacy_unverified"] = True
    else:
        model.feature_contract = c
        FC.resolve_contract(model)
    model.temperature = FC.resolve_temperature(model)
    return model.to(device or ("cuda" if torch.cuda.is_available() else "cpu")).eval(), meta


def ece(probs, y, n_bins=10) -> float:
    conf = probs.max(1); pred = probs.argmax(1); bins = np.linspace(0, 1, n_bins + 1); e = 0.0
    for a, b in zip(bins[:-1], bins[1:]):
        m = (conf > a) & (conf <= b)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def fit_temperature(logits_or_probs: np.ndarray, y: np.ndarray, probs: bool = True) -> float:
    """Temperature scaling 1-D (busqueda en rejilla log, acotada) minimizando la NLL. Con pocas muestras, no calibra."""
    if len(y) < 30:
        return 1.0
    z = np.log(np.clip(logits_or_probs, 1e-7, 1)) if probs else logits_or_probs
    best_T, best_nll = 1.0, float("inf")
    for T in np.exp(np.linspace(np.log(0.25), np.log(4.0), 60)):
        s = z / T; s = s - s.max(1, keepdims=True); p = np.exp(s) / np.exp(s).sum(1, keepdims=True)
        nll = -np.mean(np.log(p[np.arange(len(y)), y] + 1e-7))
        if nll < best_nll:
            best_nll, best_T = nll, float(T)
    return best_T


def _num(v):
    try:
        f = float(v); return None if np.isnan(f) else f
    except (TypeError, ValueError):
        return None


def report(model, samples, T_max=None, device=None, normalizer: FeatureNormalizer | None = None, temperature: float | None = None,
           *, allow_legacy: bool = False, legacy_contract: dict | None = None) -> dict:
    """Metricas con contrato y splits declarados; independencia no establecida automaticamente, tampoco para un split 'test'."""
    rows = _sample_rows(samples)
    split_diagnostics = _split_diagnostics(rows)
    selection = getattr(samples, "selection", None)
    if selection is not None:
        split_diagnostics["selection"] = dict(selection)
    c = FC.resolve_contract(model, T_max, allow_legacy=allow_legacy, legacy_contract=legacy_contract)
    temperature = FC.resolve_temperature(model, temperature)
    norm = normalizer or getattr(model, "normalizer", None)
    data = SeqData(samples, c["temporal"]["T_max"], cfg=None, normalizer=norm)
    if len(data) == 0:
        return {"n": 0, "n_scored": 0, "n_abstained": 0, "acc": None, "ece": None, "per_clip": [], "split_diagnostics": split_diagnostics}
    probs = predict(model, data, device, tta_flip=True, temperature=temperature, allow_legacy=allow_legacy, legacy_contract=legacy_contract)
    y = np.array([s["y"] for s in samples]); pred = probs.argmax(1); conf = probs.max(1)
    keep = np.isfinite(probs).all(axis=1)
    nl = np.array([_num(r.get("n_valid_lights")) or np.nan for r in rows], float)
    dt = np.array([abs(_num(r.get("dt_ms"))) if _num(r.get("dt_ms")) is not None else np.nan for r in rows], float)
    out = {"n": int(len(y)), "n_scored": int(keep.sum()), "n_abstained": int((~keep).sum()),
           "acc": float((pred[keep] == y[keep]).mean()) if keep.any() else None,
           "ece": ece(probs[keep], y[keep]) if keep.any() else None, "temperature": temperature,
           "split_diagnostics": split_diagnostics, "mask_policy": FC.FEATURE_MASK_POLICY,
           "model_training_skipped": FC.model_training_skipped(model)}
    for name, m in (("1_luz", nl == 1), ("2_luces", nl == 2), ("2_luces_dt<100ms", (nl == 2) & (dt < 100)), ("2_luces_dt>=100ms", (nl == 2) & (dt >= 100))):
        scored = m & keep
        out[name] = {"n": int(m.sum()), "n_scored": int(scored.sum()), "n_abstained": int((m & ~keep).sum()),
                     "acc": float((pred[scored] == y[scored]).mean()) if scored.any() else None}
    out["abstencion"] = {str(thr): {"coverage": float((conf >= thr).mean()),
                                     "acc": float((pred[conf >= thr] == y[conf >= thr]).mean()) if (conf >= thr).any() else None}
                         for thr in (0.5, 0.6, 0.7, 0.8, 0.9)}
    out["per_clip"] = [{"clip_id": r.get("clip_id"), "split": _label(r.get("split")), "y": int(yy),
                        "p_right": float(p[1]) if np.isfinite(p).all() else None, "abstained": not bool(np.isfinite(p).all()),
                        "n_lights": (None if np.isnan(n) else int(n)),
                        "dt_ms": (None if np.isnan(d) else float(d))} for r, yy, p, n, d in zip(rows, y, probs, nl, dt)]
    if getattr(model, "aux_heads", None):      # precision de cada cabeza auxiliar frente a su etiqueta debil (si las muestras la traen)
        try:
            out["aux"] = aux_accuracy(model, data, device)
        except Exception as e:
            out["aux"] = {"error": repr(e)}
    return out


def save_model(model, path: str | Path, names: list[str] | None = None, *, feature_contract: dict | None = None):
    metadata = {"feature_names": list(names)} if names is not None else None
    return save_bundle(path, model, metadata, feature_contract=feature_contract)


def load_model(path: str | Path, device=None, *, allow_legacy: bool = False, legacy_contract: dict | None = None):
    import zipfile, warnings
    path = Path(path)
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            is_bundle = "meta.json" in z.namelist() or "model.pt" in z.namelist()
        if is_bundle:
            return load_bundle(path, device, allow_legacy=allow_legacy, legacy_contract=legacy_contract)[0]
    warnings.warn("Legacy checkpoint sin contrato: carga desactivada por defecto", FC.LegacyContractWarning, stacklevel=2)
    if not allow_legacy:
        raise FC.ContractError("Legacy checkpoint: reentrene o use opt-in explicito para inspeccion")
    if path.stat().st_size > BUNDLE_ENTRY_LIMITS["model.pt"]:
        raise FC.ContractError("Checkpoint demasiado grande")
    ck = _load_weights(path.read_bytes())
    if not isinstance(ck, dict):
        raise FC.ContractError("Checkpoint invalido")
    c = FC.validate_contract(legacy_contract) if legacy_contract is not None else None
    kw = dict(ck.get("model_kw") or {}); kw.setdefault("d", ck.get("d"))
    names = c["feature_names"] if c is not None else None
    if c is not None and ck.get("n_features") != c["n_features"]:
        raise FC.ContractError("n_features legacy no coincide con contrato explicito")
    model = _checked_model(ck.get("arch", "temporalnet"), ck.get("n_features"), kw, names, ck.get("state_dict"))
    np_ = path.with_suffix(".norm.json")
    if np_.is_file():
        if np_.stat().st_size > BUNDLE_ENTRY_LIMITS["normalizer.json"] or names is None:
            raise FC.ContractError("normalizer legacy requiere nombres explicitos y tamano acotado")
        model.normalizer = _load_normalizer(np_.read_bytes(), names)
    model.legacy_unverified = True; model.legacy_contract = c; model.feature_names = names
    model.meta = {"legacy_unverified": True}
    return model.to(device or ("cuda" if torch.cuda.is_available() else "cpu")).eval()

"""Entrenamiento con el zoo de arquitecturas, reutilizando fencingly_v2.train (SeqData, evaluate, fit_normalizer).

`train_model_zoo` es `train.train_model` con dos cambios: (1) `model_name` + `model_kw` -> models_zoo.build_model, pasando
los nombres de columnas (`names`) al modelo; (2) grupos de parametros sin weight decay para los kernels SSM (S4D).
`optuna_arch_search` incluye la ARQUITECTURA como hiperparametro categorico (espacio condicional por arquitectura).
Diff conceptual para train.py en REPORT.md.
"""
from __future__ import annotations
import math, time
import numpy as np
import torch
import torch.nn as nn
from . import train as TR
from . import dataset as D
from .augment import AugmentConfig
from .models_zoo import build_model, count_params, MODEL_ZOO, ARCH_SPACES


def train_model_zoo(train_s, val_s, model_name: str = "temporalnet", model_kw: dict | None = None, T_max=90, epochs=30, lr=2e-3, bs=32,
                    d=96, seed=0, device=None, log=print, label_smoothing=0.05, patience=6, cfg: AugmentConfig | None = None,
                    normalizer=None, dropout: float = 0.2, weight_decay: float = 1e-2, trial=None, eval_every: int = 1,
                    train_data=None, val_data=None, check_nan: bool = True):
    """Devuelve (model, history, normalizer). train_data/val_data: SeqData ya construidos (cache de rasgos compartida entre
    semillas/modelos en los smoke tests); si se pasan, se ignoran cfg/normalizer."""
    torch.manual_seed(seed); np.random.seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if train_data is None:
        cfg = AugmentConfig() if cfg is None else cfg
        norm = normalizer or TR.fit_normalizer(train_s)
        tr = TR.SeqData(train_s, T_max, cfg=cfg, normalizer=norm, seed=seed)
        va = TR.SeqData(val_s, T_max, cfg=None, normalizer=norm) if len(val_s) else None
    else:
        tr, va = train_data, val_data; norm = tr.norm
    X0, _ = tr.features(0); n_feat = X0.shape[1]; names = tr.names
    kw = dict(d=d, dropout=dropout); kw.update(model_kw or {})
    model = build_model(model_name, n_feat, names=names, **kw).to(device)
    model.arch_name = model_name; model.model_kw = dict(kw); model.feature_names = list(names) if names is not None else None
    model.n_features = n_feat; model.d_model = kw.get('d')
    log(f"[{model_name}] {count_params(model):,} parametros | features={n_feat} | train={len(tr)} val={len(va) if va else 0} | device={device}")
    groups = model.ssm_param_groups() if hasattr(model, "ssm_param_groups") else model.parameters()
    opt = torch.optim.AdamW(groups, lr=lr, weight_decay=weight_decay)
    steps = max(1, epochs * math.ceil(len(tr) / bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    lossf = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    dl = torch.utils.data.DataLoader(tr, batch_size=bs, shuffle=True, num_workers=0, drop_last=False)
    best, best_state, bad, hist = float("inf"), None, 0, []
    t_start = time.time(); nan_events = 0
    for ep in range(epochs):
        model.train(); tl = n = 0; t_ep = time.time(); t_model = 0.0
        for X, M, y, _ in dl:
            X, M, y = X.to(device), M.to(device), y.to(device)
            t0 = time.time()
            logits, _ = model(X, M)
            loss = lossf(logits.float(), y)
            if check_nan and not torch.isfinite(loss):
                nan_events += 1; opt.zero_grad(set_to_none=True); continue
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            t_model += time.time() - t0
            try: sched.step()
            except Exception: pass
            tl += loss.item() * len(y); n += len(y)
        rec = {"epoch": ep, "train_loss": tl / max(n, 1), "lr": opt.param_groups[0]["lr"], "sec": round(time.time() - t_ep, 2),
               "sec_model": round(t_model, 2), "nan_events": nan_events}
        if va is not None and (ep % eval_every == 0 or ep == epochs - 1):
            ev = TR.evaluate(model, va, device); rec.update(val_loss=ev["loss"], val_acc=ev["acc"], val_acc_2l=ev.get("acc_2l"))
            log(f"  ep {ep:02d} train_loss {rec['train_loss']:.3f} | val_loss {ev['loss']:.3f} val_acc {ev['acc']:.3f} | {rec['sec']} s (modelo {rec['sec_model']} s)")
            if ev["loss"] < best - 1e-4:
                best, bad, best_state = ev["loss"], 0, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
            if trial is not None:
                trial.report(ev["loss"], ep)
                if trial.should_prune():
                    hist.append(rec); import optuna; raise optuna.TrialPruned()
            if bad >= patience:
                log("  early stopping"); hist.append(rec); break
        else:
            log(f"  ep {ep:02d} train_loss {rec['train_loss']:.3f} | {rec['sec']} s")
        hist.append(rec)
    if best_state is not None:
        model.load_state_dict(best_state)
    model.normalizer = norm
    model.train_info = {"model_name": model_name, "model_kw": kw, "epochs_run": len(hist), "best_val_loss": (None if best == float("inf") else best),
                        "seconds": round(time.time() - t_start, 1), "n_train": len(tr), "n_val": (len(va) if va else 0), "lr": lr, "bs": bs, "nan_events": nan_events}
    return model, hist, norm


def sample_arch_kw(trial, arch: str) -> dict:
    """Hiperparametros condicionales por arquitectura (ARCH_SPACES en models_zoo). Prefijo arch_ para evitar colisiones."""
    kw = {}
    for pname, spec in ARCH_SPACES.get(arch, {}).items():
        key = f"{arch}__{pname}"
        if spec[0] == "int":
            kw[pname] = trial.suggest_int(key, spec[1], spec[2])
        elif spec[0] == "cat":
            kw[pname] = trial.suggest_categorical(key, spec[1])
        elif spec[0] == "float":
            kw[pname] = trial.suggest_float(key, spec[1], spec[2], log=bool(spec[3]) if len(spec) > 3 else False)
    return kw


def optuna_arch_search(train_s, val_s, n_trials: int = 20, timeout: float | None = None, T_max: int = 90, epochs: int = 20, device=None,
                       log=print, seed: int = 0, bs_default: int = 64, archs: list[str] | None = None, train_data=None, val_data=None,
                       cfg: AugmentConfig | None = None):
    """Busqueda TPE (Optuna) con la arquitectura como hiperparametro categorico + espacio condicional por arquitectura
    + hiperparametros comunes (d, lr, dropout, weight_decay, label_smoothing). Objetivo: mejor val_loss. Devuelve el estudio.
    Nota: TPE multivariante trata bien los espacios condicionales (los parametros arch__* solo existen en su rama); con
    pocos trials por arquitectura, la comparacion entre arquitecturas es ruidosa: usar >= 8-10 trials por arquitectura."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    archs = archs or sorted(MODEL_ZOO)

    def objective(trial):
        arch = trial.suggest_categorical("arch", archs)
        d = trial.suggest_categorical("d", [48, 64, 96, 128])
        lr = trial.suggest_float("lr", 3e-4, 5e-3, log=True)
        dropout = trial.suggest_float("dropout", 0.05, 0.4)
        wd = trial.suggest_float("weight_decay", 1e-4, 5e-2, log=True)
        ls = trial.suggest_float("label_smoothing", 0.0, 0.15)
        kw = sample_arch_kw(trial, arch)
        model, hist, _ = train_model_zoo(train_s, val_s, model_name=arch, model_kw=kw, T_max=T_max, epochs=epochs, lr=lr, bs=bs_default, d=d,
                                         seed=seed, device=device, label_smoothing=ls, dropout=dropout, weight_decay=wd, trial=trial,
                                         log=lambda *_: None, train_data=train_data, val_data=val_data, cfg=cfg)
        best = min(h.get("val_loss", float("inf")) for h in hist)
        trial.set_user_attr("val_acc", max((h.get("val_acc") or 0) for h in hist))
        trial.set_user_attr("params", count_params(model)); trial.set_user_attr("epochs", len(hist))
        trial.set_user_attr("sec_per_epoch", float(np.mean([h["sec"] for h in hist])))
        log(f"trial {trial.number}: {arch} val_loss {best:.3f} | d={d} lr={lr:.1e} do={dropout:.2f} {kw} | {trial.user_attrs}")
        return best

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed, multivariate=True, group=True),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=4, n_warmup_steps=3))
    study.optimize(objective, n_trials=n_trials, timeout=timeout, gc_after_trial=True)
    return study

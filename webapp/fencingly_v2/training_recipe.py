"""Small native TCN/Transformer recipe, shared with the React application's loader.

This is orchestration, not another model/trainer. Native TemporalNet, SeqData,
normalization, masks and bundle gates remain authoritative. No optimizer runs on
import. Epoch checkpoints preserve the optimizer trajectory under explicit gates.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, asdict, replace
import hashlib
import inspect
import math
from pathlib import Path

from . import artifact_bundle as AB
from . import colab_workflow as CW

RECIPE_VERSION = "small_native_temporal.v2.epoch_resume"


@dataclass(frozen=True)
class TrainingRecipe:
    d: int = 64
    T_max: int = 135
    epochs: int = 12
    patience: int = 4
    batch_size: int = 8
    lr: float = .001
    dropout: float = .15
    weight_decay: float = .01
    label_smoothing: float = .05
    seed: int = 7
    aux_weight: float = 0.0
    p_timewarp: float = 0.0
    trials: int = 0
    trial_epochs: int = 4
    search_timeout_seconds: int = 900
    ram_budget_bytes: int = 2 * 1024 ** 3
    portable: bool = True
    weapon: str = "foil"
    torch_threads: int = 1
    experimental_cuda_resume: bool = False

    def __post_init__(self):
        for key in ("d", "T_max", "epochs", "patience", "batch_size", "trial_epochs", "search_timeout_seconds", "ram_budget_bytes", "seed", "trials"):
            if type(getattr(self, key)) is not int:
                raise CW.WorkflowError(f"{key} must be an integer")
        if self.d not in (32, 48, 64, 96) or not 8 <= self.T_max <= 135:
            raise CW.WorkflowError("Use the small native model: d=32/48/64/96, T=8..135")
        if not 1 <= self.epochs <= 60 or not 1 <= self.patience <= self.epochs or not 1 <= self.batch_size <= 128:
            raise CW.WorkflowError("Invalid bounded epoch/patience/batch configuration")
        if not 0 <= self.trials <= 8 or not 1 <= self.trial_epochs <= 8 or not 1 <= self.search_timeout_seconds <= 1800:
            raise CW.WorkflowError("Optuna is limited to eight trials, eight trial epochs and 30 minutes")
        if self.ram_budget_bytes < 128 * 1024 ** 2 or self.seed < 0:
            raise CW.WorkflowError("Invalid RAM budget/seed")
        for key in ("lr", "dropout", "weight_decay", "label_smoothing", "aux_weight", "p_timewarp"):
            if isinstance(getattr(self, key), bool) or not math.isfinite(getattr(self, key)):
                raise CW.WorkflowError(f"{key} must be finite")
        if not 1e-5 <= self.lr <= .01 or not 0 <= self.dropout <= .5 or not 0 <= self.weight_decay <= .1 or not 0 <= self.label_smoothing <= .2:
            raise CW.WorkflowError("Optimizer hyperparameters exceed the conservative recipe bounds")
        if self.aux_weight != 0 or self.p_timewarp != 0:
            raise CW.WorkflowError("This recipe fixes aux_weight=0 and p_timewarp=0 until independently approved targets/lineage exist")
        if type(self.portable) is not bool or self.weapon != "foil":
            raise CW.WorkflowError("Current supervised endpoint is foil post-touch winner; other weapons remain evidence-only here")
        if type(self.experimental_cuda_resume) is not bool or type(self.torch_threads) is not int or not 1 <= self.torch_threads <= 4:
            raise CW.WorkflowError("Explicit experimental CUDA flag and bounded Torch thread count required")


@dataclass(frozen=True)
class SignalTrainingRecipe(TrainingRecipe):
    validation_focus: str = "two_valid_lights"
    augmentation_profile: str = "conservative"
    search_augmentation: bool = True
    search_regularization: bool = True
    experiment_schema: int = 1

    def __post_init__(self):
        super().__post_init__()
        if self.validation_focus not in ("all", "two_valid_lights"):
            raise CW.WorkflowError("Validation focus must be all or two_valid_lights; test is never a selection set")
        if self.augmentation_profile not in ("none", "flip", "conservative"):
            raise CW.WorkflowError("Unknown bounded augmentation profile")
        if any(type(value) is not bool for value in (self.search_augmentation, self.search_regularization)):
            raise CW.WorkflowError("Experimental search switches must be explicit booleans")
        if type(self.experiment_schema) is not int or self.experiment_schema != 1:
            raise CW.WorkflowError("Unsupported signal experiment schema")


def recipe_from_dict(value):
    if not isinstance(value, dict):
        raise CW.WorkflowError("Recipe configuration must be an object")
    recipe_class = SignalTrainingRecipe if "experiment_schema" in value else TrainingRecipe
    return recipe_class(**value)


def conservative_augmentation():
    from .augment import AugmentConfig
    return AugmentConfig(p_flip=.5, p_timewarp=0.0, p_crop_start=.2, crop_start_max_s=.2,
                         p_camera=.2, zoom_range=(.97, 1.03), shift_x=.02, shift_y=.01,
                         p_rotate=.1, rot_max_deg=2.0, p_dropout=.1, dropout_frac=(.02, .05),
                         p_jitter=.1, jitter_torso_frac=.01, p_end_jitter=0.0)


def recipe_augmentation(recipe):
    from .augment import AugmentConfig
    profile = getattr(recipe, "augmentation_profile", "conservative")
    if profile == "conservative":
        return conservative_augmentation()
    return replace(AugmentConfig.none(), p_flip=.5 if profile == "flip" else 0.0)


def validation_samples(samples, recipe):
    from .signal_evidence import describe_signals
    if getattr(recipe, "validation_focus", "all") == "all":
        return samples
    selected = [sample for sample in samples if describe_signals(sample)["light"]["group"] == "two_valid_lights"]
    if not selected:
        raise CW.WorkflowError("No consistent declared two-valid-light validation samples; no fallback to easy one-light cases or test")
    return selected


def portability_capability():
    from . import train as TR
    supported = "portable" in inspect.signature(TR.save_bundle).parameters
    return {"supported": supported, "api": "train.save_bundle(..., portable=True)",
            "policy": "Fail closed if unavailable. No allow_legacy, fingerprint rewrite or silent strict-format fallback.",
            "profile": "Exported conformance is CPU FP32; actual Colab/CUDA to Windows must still be exercised."}


def estimate_training_memory(n_train, n_val, n_test, *, T_max=135, n_features=78):
    counts = (n_train, n_val, n_test)
    if any(type(value) is not int or value < 0 for value in counts):
        raise CW.WorkflowError("Invalid sample counts")
    arrays = sum(counts) * T_max * n_features * 24
    overhead = 256 * 1024 ** 2
    return {"estimated_bytes": arrays + overhead, "feature_cache_planning_bytes": arrays,
            "fixed_planning_margin_bytes": overhead, "measured_peak": False,
            "assumptions": "Bound native feature/mask caches, mirrored views and normalization copies; no decoded video."}


def _rows(samples):
    from . import train as TR
    return TR._sample_rows(samples)


def restored_recipe(directory, requested, *, use_saved=True):
    if type(use_saved) is not bool:
        raise CW.WorkflowError("use_saved must be an explicit boolean")
    path = Path(directory) / "training_state.json"
    if not use_saved or not path.is_file():
        return requested, {"source": "explicit_current_configuration"}
    state = CW.read_json(path)
    if not isinstance(state.get("recipe"), dict):
        raise CW.WorkflowError("Saved training state lacks its configuration")
    saved = recipe_from_dict(state["recipe"])
    saved = replace(saved, experimental_cuda_resume=requested.experimental_cuda_resume)
    return saved, {"source": "saved_configuration_explicitly_selected", "state": state.get("state"),
                   "next_epoch": state.get("next_epoch"), "permission_only_override": "experimental_cuda_resume"}


def validate_training_inputs(train_s, val_s, test_s, recipe):
    import pandas as pd
    from . import split_contract as SC
    combined = []
    for role, samples in (("train", train_s), ("val", val_s), ("test", test_s)):
        if len(samples) == 0:
            raise CW.WorkflowError(f"Missing {role}; validation is never substituted for test")
        rows = _rows(samples)
        if any(row.get("split") != role for row in rows):
            raise CW.WorkflowError(f"Wrong or undeclared partition in {role}")
        weapons = {row.get("weapon") for row in rows}
        if weapons != {recipe.weapon}:
            raise CW.WorkflowError("No implicit mixed-weapon/unknown-weapon training")
        combined.extend(rows)
    diagnostics = SC.validate_splits(pd.DataFrame(combined))
    memory = estimate_training_memory(len(train_s), len(val_s), len(test_s), T_max=recipe.T_max)
    if memory["estimated_bytes"] > recipe.ram_budget_bytes:
        raise CW.WorkflowError("Native feature-cache RAM estimate exceeds budget; use a smaller approved selection, not an unbounded cache")
    if recipe.portable and not portability_capability()["supported"]:
        raise CW.WorkflowError("Portable export helper not yet installed in this release; keep the explicit portable knob, do not bypass the core gate")
    from .signal_evidence import signal_inventory, describe_signals
    signals = {role: signal_inventory(samples) for role, samples in (("train", train_s), ("val", val_s), ("test", test_s))}
    for role, report in signals.items():
        if report["invalid_light_metadata"] or report["single_light_reference_conflicts"]:
            raise CW.WorkflowError(f"Invalid or conflicting light/reference evidence in {role}; review the source, never relabel from a motion hypothesis")
    selected_val = validation_samples(val_s, recipe)
    warnings = [f"{role}_has_no_two_valid_lights" for role, report in signals.items() if not report["light_groups"]["two_valid_lights"]]
    if not signals["train"]["audio_groups"]["usable_values"]:
        warnings.append("training_has_no_usable_audio_values")
    hard_labels = {item["target"] for sample in val_s if (item := describe_signals(sample))["light"]["group"] == "two_valid_lights"} - {None}
    if len(hard_labels) < 2:
        warnings.append("two_light_validation_lacks_both_labels")
    return {"splits": diagnostics, "memory": memory, "independence": "not_established", "recipe_version": RECIPE_VERSION,
            "endpoint": "post_touch_winner", "test_used_for_selection": False, "signals": signals, "signal_warnings": warnings,
            "validation_focus": getattr(recipe, "validation_focus", "all"), "validation_samples_used_for_selection": len(selected_val)}


@contextmanager
def open_training_inputs(workspace, *, split_registry=None, selection_path=None):
    from . import store as ST, train as TR, split_contract as SC
    work = Path(workspace)
    reference = work / "training" / "active_selection.json"
    if selection_path is None and reference.is_file():
        saved = CW.read_json(reference)
        name = AB.safe_relative(saved["filename"])
        if "/" in name:
            raise CW.WorkflowError("Active selection must be a file beside its reference")
        selection_path = reference.parent / name
        if AB.sha256_file(selection_path) != saved["sha256"]:
            raise CW.WorkflowError("Persisted selection was changed; exact epoch resume is not possible")
    if selection_path is None and split_registry is None:
        raise CW.WorkflowError("Supply an existing GLOBAL registry/snapshot or an explicit immutable Store selection")
    with ST.Store(work / "store") as base:
        if selection_path is None:
            selection_path = work / "training" / f"split_selection_{CW.stamp()}.json"
            ST.build_split_selection(base, split_registry, out_path=selection_path)
        view = base.with_splits(selection_path)
        SC.validate_splits(view.meta)
        index = work / "training" / "eligible_index.csv"
        if not index.is_file() or AB.sha256_file(index) != base.info.get("index_sha256"):
            raise CW.WorkflowError("Missing or changed external eligible index, including known video/duplicate identities")
        import pandas as pd
        external = pd.read_csv(index, low_memory=False)
        SC.validate_splits(external)
        external["clip_id"] = external["clip_id"].astype(str)
        external = external.set_index("clip_id")
        if not external.index.is_unique:
            raise CW.WorkflowError("Duplicate clip IDs in the external eligible index")
        selected_meta = view.meta.copy()
        selected_meta["clip_id"] = selected_meta["clip_id"].astype(str)
        selected_external = external.loc[selected_meta["clip_id"]].reset_index()
        selected_external["split"] = selected_meta["split"].to_numpy()
        SC.validate_splits(selected_external)
        if split_registry is not None:
            registered = SC.registered_splits(selected_external, SC.registry_snapshot(split_registry)["state"])
            if registered["split"].tolist() != selected_external["split"].tolist():
                raise CW.WorkflowError("GLOBAL registry disagrees with the persisted selection; review it explicitly, do not silently resume")
        if not reference.exists() and Path(selection_path).resolve().parent == reference.parent.resolve():
            CW.write_json(reference, {"filename": Path(selection_path).name, "sha256": AB.sha256_file(selection_path)})
        yield {"train": TR.from_store(view, "train"), "val": TR.from_store(view, "val"), "test": TR.from_store(view, "test"),
               "selection_path": str(selection_path), "selection_provenance": view.selection_provenance, "store": base}


def _identity(train_s, val_s, recipe):
    config = asdict(recipe)
    config.pop("experimental_cuda_resume")
    value = {"recipe": config, "recipe_version": RECIPE_VERSION, "train": _rows(train_s), "val": _rows(val_s)}
    return hashlib.sha256(AB._canonical(CW._json_safe(value))).hexdigest()


def cuda_preflight(recipe, device="cuda", *, probe_fn=None):
    import torch
    from . import resources as RS
    from .models import TemporalNet
    if not str(device).startswith("cuda") or not torch.cuda.is_available():
        raise CW.WorkflowError("CUDA preflight requires an available CUDA device")
    free, total = torch.cuda.mem_get_info(torch.device(device))
    reserve = 256 * 1024 ** 2
    if free <= reserve + 64 * 1024 ** 2:
        raise CW.WorkflowError("Insufficient free VRAM before committing a batch/OneCycle plan")
    per_item = 4 * (recipe.T_max * (78 + 24 * recipe.d) * 4 + 2 * 4 * recipe.T_max ** 2 * 4)
    initial = min(recipe.batch_size, 64, max(1, int((free - reserve) * .6 / per_item)))
    attempts = []
    def probe(batch):
        attempts.append(batch)
        if probe_fn is not None:
            return probe_fn(batch)
        index = torch.device(device).index
        index = torch.cuda.current_device() if index is None else index
        with torch.random.fork_rng(devices=[index]):
            candidate = TemporalNet(78, d=recipe.d, dropout=recipe.dropout).to(device).train()
            inputs = torch.zeros((batch, recipe.T_max, 78), dtype=torch.float32, device=device)
            mask = torch.ones((batch, recipe.T_max), dtype=torch.float32, device=device)
            torch.cuda.reset_peak_memory_stats(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = candidate(inputs, mask)[0]
                loss = logits.float().square().mean()
            loss.backward()
            torch.cuda.synchronize(device)
            peak = torch.cuda.max_memory_allocated(device)
            del loss, logits, inputs, mask, candidate
        RS.free_memory(verbose=False)
        return {"max_allocated_bytes": int(peak), "optimizer_updates": 0}
    measured, batch = RS.auto_batch(probe, start=initial)
    return {"batch_size": batch, "attempted_batches": attempts, "free_vram_bytes": int(free), "total_vram_bytes": int(total),
            "probe": measured, "probe_is_fixture": probe_fn is not None,
            "scope": "synthetic shape/AMP/backward capacity probe, not accuracy or a guarantee against later OOM"}


def _train_with_budget(train_s, val_s, recipe, *, device, trial=None, provenance=None, train_fn=None,
                       checkpoint_dir=None, on_epoch_checkpoint=None):
    from . import train as TR, resources as RS, epoch_checkpoint as EC
    import torch
    focused_val = validation_samples(val_s, recipe)
    cuda = str(device).startswith("cuda")
    if cuda and not torch.cuda.is_available():
        raise CW.WorkflowError("CUDA requested but unavailable")
    if device != "cpu" and not cuda:
        raise CW.WorkflowError("Use explicit CPU or CUDA")
    before_threads = torch.get_num_threads()
    torch.set_num_threads(recipe.torch_threads)
    if torch.get_num_threads() != recipe.torch_threads:
        raise CW.WorkflowError("Effective Torch thread budget could not be established")
    resume = EC.latest_checkpoint(checkpoint_dir) if checkpoint_dir is not None else None
    capacity = None
    if resume is not None:
        metadata = EC.load(resume, metadata_only=True)
        batch = metadata["binding"]["configuration"]["bs"]
        if type(batch) is not int or not 1 <= batch <= recipe.batch_size:
            raise CW.WorkflowError("Saved effective batch conflicts with requested budget")
        capacity = {"resume": "same_committed_batch_no_auto_shrink", "batch_size": batch}
    elif cuda and train_fn is None:
        capacity = cuda_preflight(recipe, device)
        batch = capacity["batch_size"]
    else:
        batch = recipe.batch_size
    fn = train_fn or TR.train_model
    attempts = []
    def fit(size):
        attempts.append(size)
        extras = {} if checkpoint_dir is None else {"checkpoint_dir": checkpoint_dir, "resume_from": resume,
                 "on_epoch_checkpoint": on_epoch_checkpoint, "experimental_cuda_resume": recipe.experimental_cuda_resume}
        return fn(train_s, focused_val, T_max=recipe.T_max, epochs=recipe.epochs, patience=recipe.patience, bs=size,
                  d=recipe.d, lr=recipe.lr, dropout=recipe.dropout, weight_decay=recipe.weight_decay,
                  label_smoothing=recipe.label_smoothing, seed=recipe.seed, device=device,
                  amp=cuda, cfg=recipe_augmentation(recipe), aux_weight=0.0, num_workers=0,
                  trial=trial, weapon=recipe.weapon, provenance=provenance, **extras)
    if checkpoint_dir is None and cuda:
        result, batch = RS.auto_batch(fit, start=batch)
    else:
        try:
            result = fit(batch)
        except torch.cuda.OutOfMemoryError as exc:
            raise CW.WorkflowError("OOM after committing the epoch plan. Free VRAM and resume with the SAME batch; changing batch requires an explicit NEW experiment, never silent warm start") from exc
    if isinstance(recipe, SignalTrainingRecipe) and train_fn is None:
        if not any(row.get("val_loss") is not None and math.isfinite(row["val_loss"]) for row in result[1]):
            raise CW.WorkflowError("Focused validation has no evaluable predictions; no best signal experiment is established")
    return result, {"batch_size_used": batch, "attempted_batches": attempts, "device": device, "amp": cuda,
                    "validation_focus": getattr(recipe, "validation_focus", "all"),
                    "validation_samples_used": len(focused_val), "validation_samples_total": len(val_s),
                    "augmentation_profile": getattr(recipe, "augmentation_profile", "conservative"),
                    "thread_budget": {"requested": recipe.torch_threads, "observed_before": before_threads, "effective": torch.get_num_threads()},
                    "capacity_preflight": capacity, "resumed_epoch_checkpoint": str(resume) if resume is not None else None,
                    "oom_restart_semantics": "Committed epoch plans never auto-shrink batch; final fits resume optimizer state. Uncheckpointed HPO trials may restart as explicitly separate fits."}


def search_small(train_s, val_s, recipe, directory, *, device="cpu"):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    identity = _identity(train_s, val_s, recipe)
    if recipe.trials == 0:
        result = {"status": "disabled_by_default", "selected_parameters": {}, "selection": "predeclared_conservative_recipe",
                  "n_trials": 0, "input_configuration_sha256": identity,
                  "validation_focus": getattr(recipe, "validation_focus", "all"),
                  "augmentation_profile": getattr(recipe, "augmentation_profile", "conservative")}
        CW.write_json(directory / "search.json", result, overwrite=True)
        return result
    import optuna
    from . import resources as RS
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=recipe.seed),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=2, n_warmup_steps=1))
    checkpoint = directory / "optuna_trials.json"
    if checkpoint.is_file():
        previous = CW.read_json(checkpoint)
        if previous["input_configuration_sha256"] != identity:
            raise CW.WorkflowError("Optuna checkpoint belongs to different data/configuration")
        for row in previous["trials"]:
            distribution = {key: optuna.distributions.json_to_distribution(value) for key, value in row["distributions"].items()}
            frozen = optuna.trial.create_trial(state=optuna.trial.TrialState[row["state"]], value=row["value"],
                         params=row["params"], distributions=distribution, user_attrs=row["user_attrs"],
                         intermediate_values={int(key): value for key, value in row["intermediate_values"].items()})
            study.add_trial(frozen)

    def persist(study, _trial):
        rows = [{"number": trial.number, "state": trial.state.name, "value": trial.value, "params": trial.params,
                 "distributions": {key: optuna.distributions.distribution_to_json(value) for key, value in trial.distributions.items()},
                 "user_attrs": trial.user_attrs, "intermediate_values": trial.intermediate_values} for trial in study.trials]
        CW.write_json(checkpoint, {"input_configuration_sha256": identity, "trials": rows,
                      "resume_scope": "Completed/pruned/failed trials only; interrupted epoch and sampler RNG are not restored"}, overwrite=True)

    def objective(trial):
        current = replace(recipe, d=trial.suggest_categorical("d", [48, 64, 96]),
                          lr=trial.suggest_float("lr", 3e-4, 2e-3, log=True),
                          dropout=trial.suggest_float("dropout", .1, .25),
                          epochs=recipe.trial_epochs, patience=min(recipe.patience, recipe.trial_epochs))
        if isinstance(recipe, SignalTrainingRecipe):
            if recipe.search_regularization:
                current = replace(current, weight_decay=trial.suggest_float("weight_decay", 1e-4, .03, log=True),
                                  label_smoothing=trial.suggest_categorical("label_smoothing", [0.0, .05, .1]))
            if recipe.search_augmentation:
                current = replace(current, augmentation_profile=trial.suggest_categorical("augmentation_profile", ["none", "flip", "conservative"]))
            trial.set_user_attr("validation_focus", current.validation_focus)
            trial.set_user_attr("augmentation_profile", current.augmentation_profile)
        try:
            (model, history, _), memory = _train_with_budget(train_s, val_s, current, device=device, trial=trial,
                                                              provenance={"stage": "optuna", "data_sha256": identity})
            values = [float(row["val_loss"]) for row in history if row.get("val_loss") is not None and math.isfinite(row["val_loss"])]
            if not values:
                raise CW.WorkflowError("No usable validation loss: trial cannot be selected")
            trial.set_user_attr("memory", memory)
            trial.set_user_attr("optimizer_updates", getattr(model, "train_info", {}).get("optimizer_updates"))
            return min(values)
        finally:
            RS.free_memory(verbose=False)

    remaining = max(0, recipe.trials - len(study.trials))
    if remaining:
        study.optimize(objective, n_trials=remaining, timeout=recipe.search_timeout_seconds, n_jobs=1,
                       callbacks=[persist], gc_after_trial=True, catch=(CW.WorkflowError,))
    completed = [trial for trial in study.trials if trial.state == optuna.trial.TrialState.COMPLETE and math.isfinite(trial.value)]
    if not completed:
        raise CW.WorkflowError("No completed finite Optuna trial; no invented best parameters")
    best = min(completed, key=lambda trial: trial.value)
    result = {"status": "completed", "selected_parameters": best.params, "selected_trial": best.number,
              "val_loss": best.value, "selection": "minimum_observed_validation_loss_only", "n_trials": len(study.trials),
              "input_configuration_sha256": identity, "not_claimed_best_for_other_data": True,
              "validation_focus": getattr(recipe, "validation_focus", "all"),
              "validation_samples_used": len(validation_samples(val_s, recipe)), "test_used_for_selection": False}
    CW.write_json(directory / "search.json", result, overwrite=True)
    return result


def _metric_summary(probs, labels, select=None):
    import numpy as np
    from . import train as TR
    p, y = np.asarray(probs, float), np.asarray(labels, int)
    if p.shape != (len(y), 2) or not np.isin(y, (0, 1)).all():
        raise CW.WorkflowError("Binary probabilities/labels are misaligned")
    select = np.ones(len(y), bool) if select is None else np.asarray(select, bool)
    if select.shape != (len(y),):
        raise CW.WorkflowError("Metric selection is misaligned")
    keep = select & np.isfinite(p).all(1)
    if keep.any() and ((p[keep] < 0).any() or (p[keep] > 1).any() or not np.allclose(p[keep].sum(1), 1.0)):
        raise CW.WorkflowError("Invalid finite probability row")
    count, scored = int(select.sum()), int(keep.sum())
    result = {"n": count, "n_scored": scored, "n_abstained": count - scored,
              "coverage": scored / count if count else None, "accuracy": None, "balanced_accuracy": None,
              "macro_f1": None, "nll": None, "brier": None, "ece": None, "confusion": [[0, 0], [0, 0]]}
    if scored:
        probabilities, truth = p[keep], y[keep]
        pred = probabilities.argmax(1)
        matrix = np.zeros((2, 2), int)
        np.add.at(matrix, (truth, pred), 1)
        recalls, f1 = [], []
        for cls in (0, 1):
            tp = matrix[cls, cls]
            actual, predicted = matrix[cls].sum(), matrix[:, cls].sum()
            if actual:
                recalls.append(float(tp / actual))
            f1.append(float(2 * tp / (actual + predicted)) if actual + predicted else 0.0)
        result.update(accuracy=float((pred == truth).mean()), balanced_accuracy=float(np.mean(recalls)) if len(recalls) == 2 else None,
                      macro_f1=float(np.mean(f1)), nll=float(-np.log(np.clip(probabilities[np.arange(scored), truth], 1e-7, 1)).mean()),
                      brier=float(((probabilities - np.eye(2)[truth]) ** 2).sum(1).mean()), ece=TR.ece(probabilities, truth), confusion=matrix.tolist())
    thresholds = {}
    for threshold in (.5, .6, .7, .8, .9):
        accepted = keep & (np.nan_to_num(p, nan=-1).max(1) >= threshold)
        n = int(accepted.sum())
        accuracy = float((p[accepted].argmax(1) == y[accepted]).mean()) if n else None
        thresholds[str(threshold)] = {"n_scored": n, "coverage": n / count if count else None,
                                      "accuracy": accuracy, "risk": 1 - accuracy if accuracy is not None else None}
    result["risk_coverage"] = thresholds
    return result


def _baselines(samples, train_majority):
    import numpy as np
    from .signal_evidence import describe_signals
    majority = np.zeros((len(samples), 2), float)
    majority[:, train_majority] = 1.0
    apparatus = np.full_like(majority, np.nan)
    first = np.full_like(majority, np.nan)
    for i, sample in enumerate(samples):
        row = sample.get("row") or {}
        side = {"left": 0, "right": 1}.get(row.get("first_light"))
        if side is not None:
            first[i] = 0.0
            first[i, side] = 1.0
        lights = np.asarray(sample.get("lights", []))
        observed = sample.get("light_observed")
        if observed is None:
            observed = (sample.get("time_reliability") or {}).get("light_observed")
        if observed is None or lights.ndim != 2 or lights.shape[1] != 4 or np.shape(observed) != lights.shape:
            continue
        if not np.isin(observed, (0, 1)).all() or not np.isfinite(lights).all():
            continue
        evidence = describe_signals(sample)["light"]
        mask = np.asarray(observed, bool)[:, :2]
        on = ((lights[:, :2] > .5) & mask).any(0)
        side = {"left": 0, "right": 1}.get(evidence["single_side"])
        if len(lights) and mask.all() and on.sum() == 1 and evidence["group"] == "one_valid_light" and (side is None or side == int(on.argmax())):
            apparatus[i] = 0.0
            apparatus[i, int(on.argmax())] = 1.0
    return {"train_majority": majority, "one_observed_light": apparatus, "first_light_heuristic_not_priority": first}


def grouped_evaluation(model, samples, *, train_majority, batch_size=8, device="cpu"):
    import numpy as np
    from . import train as TR, feature_contract as FC
    rows = _rows(samples)
    c = FC.resolve_contract(model)
    data = TR.SeqData(samples, c["temporal"]["T_max"], cfg=None, normalizer=model.normalizer)
    probabilities = TR.predict(model, data, device=device, tta_flip=True, bs=batch_size)
    labels = np.asarray([sample["y"] for sample in samples], int)
    report = {"overall": _metric_summary(probabilities, labels), "groups": {}, "baselines": {}, "paired_comparisons": {},
              "prediction_protocol": "native masked inference, L/R TTA, stored temperature; batch bounded",
              "independence": "not_established", "label_reference": "source_clip_winner_not_independent_human_priority_gold"}
    for field in ("tournament_id", "bout_id", "n_valid_lights"):
        indices = {}
        for index, row in enumerate(rows):
            value = str(row.get(field)) if row.get(field) is not None else "unknown"
            indices.setdefault(value, []).append(index)
        report["groups"][field] = {value: _metric_summary(probabilities[selected], labels[selected]) for value, selected in sorted(indices.items())}
    from .signal_evidence import AUDIO_GROUPS, LIGHT_GROUPS, describe_signals
    evidence = [describe_signals(sample, row=row) for sample, row in zip(samples, rows)]
    for field, categories in (("signal_strata", LIGHT_GROUPS), ("audio_strata", AUDIO_GROUPS)):
        indices = {category: [] for category in categories}
        for index, item in enumerate(evidence):
            category = item["light"]["group"] if field == "signal_strata" else item["audio_group"]
            indices[category].append(index)
        report[field] = {category: _metric_summary(probabilities[selected], labels[selected]) for category, selected in indices.items()}
    for index, item in enumerate(evidence):
        cached = data.cache.get((index, False))
        audio_columns = [column for column, name in enumerate(cached["names"]) if name.startswith("audio_")] if cached is not None else []
        item["model_supported_audio_cells"] = int(cached["feature_mask"][:, audio_columns].sum()) if cached is not None else None
        side = {"left": 0, "right": 1}.get(item["light"]["single_side"])
        item["model_conflicts_single_light"] = bool(probabilities[index].argmax() != side) if side is not None and np.isfinite(probabilities[index]).all() else None
    report["signal_evidence"] = evidence
    report["physical_priority_accuracy"] = "not_established_by_source_winner_labels"
    report["signal_strata_source"] = "declared detector event counts; unknown/invalid and audio availability remain separate"
    for name, baseline in _baselines(samples, train_majority).items():
        report["baselines"][name] = _metric_summary(baseline, labels)
        shared = np.isfinite(baseline).all(1) & np.isfinite(probabilities).all(1)
        report["paired_comparisons"][name] = {"shared_n": int(shared.sum()), "model": _metric_summary(probabilities, labels, shared),
                                             "baseline": _metric_summary(baseline, labels, shared)}
    report["per_clip"] = [{"clip_id": row.get("clip_id"), "tournament_id": row.get("tournament_id"), "split": row.get("split"),
                           "y": int(y), "p_right": float(prob[1]) if np.isfinite(prob).all() else None,
                           "abstained": not bool(np.isfinite(prob).all())} for row, y, prob in zip(rows, labels, probabilities)]
    data.cache.clear()
    return report


def run_training(train_s, val_s, test_s, directory, *, recipe=None, device="cpu", on_checkpoint=None):
    import numpy as np
    from . import train as TR, resources as RS, feature_contract as FC, epoch_checkpoint as EC
    recipe = recipe or TrainingRecipe()
    directory = AB._no_links(directory)
    directory.mkdir(parents=True, exist_ok=True)
    diagnostics = validate_training_inputs(train_s, val_s, test_s, recipe)
    identity = _identity(train_s, val_s, recipe)
    test_identity = hashlib.sha256(AB._canonical(CW._json_safe(_rows(test_s)))).hexdigest()
    state_path = directory / "training_state.json"
    bundle = directory.parent / "model_bundle.zip"
    previous, model, bundle_meta = None, None, None
    evaluation_device = "cpu" if recipe.portable else device
    if state_path.is_file():
        previous = CW.read_json(state_path)
        if previous.get("input_configuration_sha256") != identity or previous.get("test_metadata_sha256") != test_identity:
            raise CW.WorkflowError("Training directory belongs to different data/configuration; choose a new directory")
        if previous.get("model_bundle") is not None:
            if (previous["model_bundle"] != "model_bundle.zip" or previous.get("model_bundle_location") != "workspace_root"
                    or AB.sha256_file(bundle) != previous["model_bundle_sha256"]):
                raise CW.WorkflowError("Saved model checkpoint was changed")
            model, bundle_meta = TR.load_bundle(bundle, device=evaluation_device)
            for name, digest in previous.get("evaluation_sha256", {}).items():
                if name not in {"evaluation_train.json", "evaluation_val.json", "evaluation_test.json"} or AB.sha256_file(directory / name) != digest:
                    raise CW.WorkflowError("Saved evaluation checkpoint was changed")
            if previous.get("state") == "completed":
                evaluation = {split: CW.read_json(directory / f"evaluation_{split}.json") for split in ("train", "val", "test")}
                return {"model": model, "model_bundle": str(bundle), "state": previous, "evaluation": evaluation,
                        "resumed_completed_phase": True, "meta": bundle_meta}
    if model is None and bundle.exists():
        raise CW.WorkflowError("An unbound model already exists in this workspace; never overwrite it, choose a new workspace")
    epoch_directory = directory / "epochs"
    if model is None and previous is not None and previous.get("selected_recipe") is not None and EC.latest_checkpoint(epoch_directory) is None:
        raise CW.WorkflowError("Interrupted fit has no committed epoch checkpoint. No silent restart/warm start; use a verified snapshot or explicitly create a new experiment")
    if previous is not None and previous.get("epoch_checkpoint"):
        relative = AB.safe_relative(previous["epoch_checkpoint"])
        if not relative.startswith("epochs/") or AB.sha256_file(directory / relative) != previous["epoch_checkpoint_sha256"]:
            raise CW.WorkflowError("Saved epoch reference was changed or lost")
    state = previous or {"state": "preflight", "recipe": asdict(recipe), "diagnostics": diagnostics,
             "input_configuration_sha256": identity, "test_metadata_sha256": test_identity,
             "native_epoch_resume": True,
             "epoch_resume_scope": "Committed epoch boundaries, num_workers=0, same data/config/plan/runtime. CUDA needs experimental opt-in; no minibatch resume."}

    def checkpoint():
        CW.write_json(state_path, state, overwrite=True)
        if on_checkpoint is not None:
            on_checkpoint(directory, state["state"])

    def checkpoint_epoch(event):
        path = Path(event["path"])
        state.update(state="fitting", native_epoch_resume=True, next_epoch=event["next_epoch"],
                     epoch_checkpoint=path.relative_to(directory).as_posix(), epoch_checkpoint_sha256=AB.sha256_file(path),
                     epoch_binding_sha256=event["binding_sha256"], epoch_stop_reason=event["stop_reason"],
                     optimizer_updates=event["optimizer_updates"])
        checkpoint()

    checkpoint()
    try:
        if model is None:
            if previous is not None and previous.get("selected_recipe") is not None and EC.latest_checkpoint(epoch_directory) is not None:
                current = replace(recipe_from_dict(previous["selected_recipe"]), experimental_cuda_resume=recipe.experimental_cuda_resume)
                search = previous["search"]
            else:
                search = search_small(train_s, val_s, recipe, directory, device=device)
                current = replace(recipe, **search["selected_parameters"])
            state.update(state="fitting", selected_recipe=asdict(current), search=search)
            checkpoint()
            (trained, history, normalizer), runtime = _train_with_budget(train_s, val_s, current, device=device,
                                                provenance={"recipe_version": RECIPE_VERSION, "data_sha256": identity, "search": search},
                                                checkpoint_dir=epoch_directory, on_epoch_checkpoint=checkpoint_epoch)
            if FC.model_training_skipped(trained) or not getattr(trained, "train_info", {}).get("optimizer_updates", 0):
                raise CW.WorkflowError("No usable optimizer updates; do not export this as a trained model")
            trained.normalizer = normalizer
            history_name = f"history_{CW.stamp()}.json"
            CW.write_json(directory / history_name, {"history": history, "runtime": runtime})
            state.update(history_file=history_name, history_sha256=AB.sha256_file(directory / history_name))
            metadata = {"recipe_version": RECIPE_VERSION, "purpose": "user_run_not_production_certification",
                        "input_configuration_sha256": identity, "metrics_scope": "post_touch_source_labels", "runtime_budget": runtime}
            if current.portable:
                TR.save_bundle(bundle, trained, metadata, portable=True)
            else:
                TR.save_bundle(bundle, trained, metadata)
            state.update(state="model_saved", model_bundle="model_bundle.zip", model_bundle_location="workspace_root",
                         model_bundle_sha256=AB.sha256_file(bundle), runtime=runtime, optimizer_updates=trained.train_info["optimizer_updates"])
            checkpoint()
            model, bundle_meta = TR.load_bundle(bundle, device=evaluation_device)
            del trained
        else:
            current = recipe_from_dict(state["selected_recipe"])
            state["resumed_model_phase"] = True
        majority = int(np.mean([sample["y"] for sample in train_s]) >= .5)
        evaluation = {}
        for split, samples in (("train", train_s), ("val", val_s), ("test", test_s)):
            filename = f"evaluation_{split}.json"
            if filename in state.get("evaluation_sha256", {}):
                evaluation[split] = CW.read_json(directory / filename)
            else:
                evaluation[split] = grouped_evaluation(model, samples, train_majority=majority, batch_size=current.batch_size, device=evaluation_device)
                CW.write_json(directory / filename, evaluation[split], overwrite=True)
                state.setdefault("evaluation_sha256", {})[filename] = AB.sha256_file(directory / filename)
                state["state"] = f"evaluated_{split}"
                checkpoint()
        reloaded, _ = TR.load_bundle(bundle, device="cpu")
        FC.resolve_contract(reloaded)
        state.update(state="completed", evaluation_files=[f"evaluation_{split}.json" for split in evaluation],
                     local_bundle_reload="passed_cpu", evaluation_device=evaluation_device,
                     real_cross_runtime_or_gpu_validation=False)
        state.pop("error", None)
        checkpoint()
        return {"model": model, "model_bundle": str(bundle), "state": state, "evaluation": evaluation,
                "resumed_completed_phase": False, "meta": bundle_meta}
    except BaseException as exc:
        state.update(state="failed", error=repr(exc), originals_preserved=True)
        CW.write_json(state_path, state, overwrite=True)
        raise
    finally:
        RS.free_memory(verbose=False)

import json
from pathlib import Path

import pandas as pd


def _records(frame):
    return json.loads(frame.to_json(orient="records", date_format="iso"))


def contextual_manifest(man):
    from fencingly_v2 import fencer_stats as FS
    from fencingly_v2.psychology import scope_frame
    if man.empty:
        return scope_frame(man)
    out = man.copy()
    context = FS.bouts_table(out).set_index("bout_id")
    for column in ("bout_format", "statistics_scope", "format_source"):
        out[column] = out.bout_id.map(context[column]).fillna("unknown")
    return scope_frame(out)


def matching_review(store, clip_id, npz_path):
    path = store.work_dir / "analysis" / "measurement_reviews.json"
    if not path.is_file():
        return None
    if path.stat().st_size > 1024 ** 2:
        raise ValueError("Measurement review file exceeds its budget")
    records = json.loads(path.read_text(encoding="utf-8"))
    if records.get("schema") != "fencingly.measurement-reviews.v1":
        raise ValueError("Unsupported measurement review schema")
    candidates = [item for item in records.get("reviews", []) if item.get("clip_id") == clip_id and item.get("action") == "quarantine_pose_scalars"]
    if not candidates:
        return None
    digest = store.analysis_repository().file_signature(npz_path)["sha256"]
    return next((item for item in candidates if item.get("npz_sha256") == digest), None)


def _review_rows(record, review):
    rows = []
    for side, own, other in (("L", "fotl_name", "fotr_name"), ("R", "fotr_name", "fotl_name")):
        item = {key: record.get(key) for key in ("clip_id", "bout_id", "tournament_id", "weapon", "gender", "bout_format", "statistics_scope", "format_source", "touch")}
        item.update(side=side, fencer_name=record.get(own), opponent_name=record.get(other), review_quarantined=True,
                    metric_origin="review_quarantined", extraction_provenance="reviewed_legacy_npz_not_corrected",
                    scored=(record.get("touch") == ("left" if side == "L" else "right")) if record.get("touch") in ("left", "right") else None)
        item.update({f"err_{module}": "review_quarantined" for module in ("cs", "fw", "aw", "dc", "ac")})
        rows.append(item)
    return {"rows": _records(pd.DataFrame(rows)), "origin": "review_quarantined", "review": review}


def _apply_motion_review(payload, review):
    if review is None:
        return payload
    payload["review"] = review
    payload["provenance"]["pose_statistics_eligible"] = False
    payload["provenance"]["pose_replay_purpose"] = "diagnostic_only_not_corrected"
    payload["events"] = []
    payload.setdefault("warnings", []).append({"code": "pose_review_required", "message": {
        "en": "This exact extraction has a reviewed tracking or keypoint issue. Pose replay is diagnostic; its pose-derived measurements are withheld, not corrected.",
        "es": "Esta extracción concreta tiene un problema revisado de seguimiento o articulaciones. El replay es diagnóstico; sus medidas de pose se retienen, no se corrigen."}})
    for signal in payload.get("series", []):
        if signal.get("source") != "recorded_light_channel":
            signal.update(status="unavailable", reason="review_quarantined")
            provenance = signal.setdefault("provenance", {})
            provenance["source_n_supported_before_review"] = provenance.get("n_supported")
            provenance.update(n_supported=0, n_observed=0, review_quarantined=True)
            for point in signal.get("points", []):
                point.update(value=None, supported=False, observed=False)
    return payload


def _materialized_method(result, expected):
    if result.get("status") != "hit":
        return result
    producer = result["provenance"]["producer"]
    keys = ("schema", "kind", "method", "method_version", "source_ast_sha256", "runtime_parameters", "reporting_version", "units", "policy")
    if any(producer.get(key) != expected.get(key) for key in keys):
        return {"status": "miss", "reason": "producer_semantic_method_changed"}
    result["provenance"]["method_comparison"] = "matching_semantics_stored_values_not_recomputed"
    result["provenance"]["runtime_versions_match"] = producer.get("runtime_versions") == expected.get("runtime_versions")
    return result


def reference_observation(store, name):
    """Declared reference height for this fencer, or None. Provenance only: it never becomes the displayed height."""
    path = store.work_dir / "reference_heights.json"
    if not path.is_file() or path.stat().st_size > 1024 ** 2:
        return None
    records = json.loads(path.read_text(encoding="utf-8"))
    if records.get("schema") != "fencingly.reference-heights.v1":
        return None
    matching = [item for item in records.get("observations", []) if item.get("name") == name]
    return matching[0] if len(matching) == 1 else None


def measurement_frames(store, selected):
    from fencingly_v2 import coach_panel as CP, measurement_artifacts as MA, stature as SA
    from fencingly_v2.psychology import scope_frame
    from fencingly_v2.sample_time import TEMPORAL_VERSION
    repository = store.analysis_repository()
    source_hash = CP._source_fingerprint()
    expected = MA.measurement_producer()
    D, functions = CP._modules()
    rows = []
    raw_rows = []
    origins = {"producer_materialized": 0, "recomputed_from_npz": 0, "review_quarantined": 0}
    producers = {}
    for record in selected.to_dict("records"):
        path = Path(record["_npz_path"])
        parameters = {"clip_id": record["clip_id"], "metadata": json.loads(pd.Series(record).to_json()), "source_hash": source_hash}
        def build(record=record, path=path):
            review = matching_review(store, record["clip_id"], path)
            if review is not None:
                return _review_rows(record, review)
            materialized = _materialized_method(MA.load_measurements(store.work_dir, record["clip_id"], path, record), expected)
            if materialized["status"] == "hit":
                return {"rows": materialized["rows"], "origin": "producer_materialized", "provenance": materialized["provenance"]}
            sample = D.load_sample(path)
            output = CP._one_clip(sample, record, functions)
            SA.attach_anthropometry(output, sample, record)
            meta = sample.get("meta") or {}
            origin = "declared_temporal_contract" if meta.get("temporal_version") == TEMPORAL_VERSION and sample.get("time_s") is not None else "legacy_npz"
            for item in output:
                item.update(reporting_version=CP.REPORTING_VERSION, cache_source_hash=source_hash,
                            extraction_provenance=origin, metric_origin="recomputed_heuristics", confidence_kind="heuristic_support_not_calibrated")
            return {"rows": _records(pd.DataFrame(output)), "origin": "recomputed_from_npz", "materialization_miss": materialized.get("reason")}
        artifact_path = store.work_dir / "analysis" / "measurements" / f"{record['clip_id']}.json"
        review_path = store.work_dir / "analysis" / "measurement_reviews.json"
        result, _ = repository.cached("clip_measurements", parameters, [path, artifact_path, review_path], build)
        origins[result["origin"]] += 1
        if result["origin"] == "producer_materialized":
            producer = result["provenance"]["producer"]
            producers[producer["producer_sha256"]] = {key: producer.get(key) for key in ("producer_sha256", "method", "method_version", "runtime_versions", "policy")}
        for record in result["rows"]:
            record["measurement_origin"] = result["origin"]
            rows.append(record)
            raw = {key: value for key, value in record.items() if key in {"clip_id", "side", "fencer_name", "opponent_name", "tournament_id", "bout_id", "weapon", "gender", "bout_format", "statistics_scope", "format_source", "scored", "touch", "extraction_provenance", "metric_origin"}}
            raw.update({key[3:]: value for key, value in record.items() if key.startswith("cs_")})
            raw_rows.append(raw)
    video_stats = CP.add_derived(CP.fill_gender(pd.DataFrame(rows))) if rows else pd.DataFrame()
    video_stats.attrs["measurement_origins"] = origins
    video_stats.attrs["materialized_sources"] = list(producers.values())
    raw_stats = scope_frame(pd.DataFrame(raw_rows)) if raw_rows else pd.DataFrame()
    raw_stats.attrs["measurement_origins"] = origins
    raw_stats.attrs["materialized_sources"] = list(producers.values())
    if not origins["producer_materialized"]:
        video_stats.attrs["cache_source_hash"] = source_hash
        raw_stats.attrs["cache_source_hash"] = source_hash
    return raw_stats, video_stats


def profile_analysis(store, name, filters=None):
    from fencingly_v2.analysis_payloads import build_profile_analysis
    repository = store.analysis_repository()
    man = store.manifest()
    own = contextual_manifest(man[man.fotl_name.eq(name) | man.fotr_name.eq(name)])
    selected = repository.selected_index(own, name, filters)
    reference_path = store.work_dir / "reference_heights.json"
    artifacts = [store.work_dir / "analysis" / "measurements" / f"{clip_id}.json" for clip_id in selected.clip_id]
    paths = [store.manifest_path, store.work_dir / "analysis" / "measurement_reviews.json", reference_path, *(directory / "index.csv" for directory in repository.npz_dirs), *map(Path, selected._npz_path), *artifacts]
    parameters = {"name": name, "filters": filters or {}, "min_clips": 1}
    def build():
        raw, video = measurement_frames(store, selected)
        payload = build_profile_analysis(name, own, raw, video, filters=filters, min_clips=1,
                                         reference_height=reference_observation(store, name),
                                         provenance={"dataset_root_policy": "explicit_order_first_record", "kind": "retrospective",
                                                     "measurement_origins": raw.attrs.get("measurement_origins", {}),
                                                     "materialized_sources": raw.attrs.get("materialized_sources", [])})
        quarantined = raw.attrs.get("measurement_origins", {}).get("review_quarantined", 0)
        payload["coverage"]["quarantined_measurement_clips"] = quarantined
        if quarantined:
            payload.setdefault("warnings", []).append({"code": "pose_review_quarantine", "message": {
                "en": f"Pose-derived measurements from {quarantined} exact reviewed extractions are withheld pending correction; the original data are preserved.",
                "es": f"Se retienen las medidas de pose de {quarantined} extracciones concretas revisadas pendientes de corrección; los originales se conservan."}})
        if len(selected) < 30:
            payload.setdefault("warnings", []).append({"code": "small_sample", "message": {
                "en": "Measurements describe the available clips; fewer than 30 processed clips do not establish a stable fencer profile.",
                "es": "Las medidas describen los clips disponibles; menos de 30 clips procesados no acreditan un perfil estable."}})
        return payload
    return repository.cached("profile_analysis", parameters, paths, build)


def pdf_profile(store, name, filters=None, selection="auto"):
    if selection not in {"auto", "all"}:
        raise ValueError("Unknown PDF scope selection")
    filters = dict(filters or {})
    payload, key = profile_analysis(store, name, filters)
    dimensions = ("weapon", "gender", "bout_format", "statistics_scope")
    mode = "all_scopes" if selection == "all" else "explicit_scope" if all(key in filters for key in dimensions) else "no_available_scope"
    if selection == "auto" and mode != "explicit_scope":
        scope = next((item for item in payload.get("by_scope", []) if item.get("selectable") is True), None)
        if scope is not None:
            filters.update(scope["selection_filters"])
            payload, key = profile_analysis(store, name, filters)
            mode = "first_available_scope"
    payload = dict(payload, provenance=dict(payload.get("provenance") or {}, pdf_scope_selection=mode))
    return payload, key


def clip_motion(store, clip_id):
    from fencingly_v2 import dataset as D, measurement_artifacts as MA
    from fencingly_v2.analysis_payloads import build_clip_motion
    repository = store.analysis_repository()
    path = repository.sample_path(clip_id)
    man = store.manifest()
    matching_rows = man[man.clip_id.eq(clip_id)]
    related = man[man.bout_id.isin(matching_rows.bout_id.dropna())] if len(matching_rows) else man.iloc[:0]
    context = contextual_manifest(related)
    index = repository.selected_index(context[context.clip_id.eq(clip_id)])
    match = index[index.clip_id.eq(clip_id)]
    row = match.iloc[0].to_dict() if len(match) else repository.sample_record(clip_id)
    video_url, _ = store.video_url(clip_id)
    parameters = {"clip_id": clip_id, "video_url": video_url, "row": json.loads(pd.Series(row).to_json())}
    def build():
        review = matching_review(store, clip_id, path)
        materialized = _materialized_method(MA.load_cached_motion(store.work_dir, clip_id, path, row), MA.motion_producer())
        if materialized["status"] == "hit":
            payload = materialized["payload"]
            payload["video_url"] = video_url
            payload["provenance"].pop("materialized_cache", None)
            payload["provenance"]["materialized_read"] = materialized["provenance"]
            payload["provenance"]["resource_url_rebound"] = True
            return _apply_motion_review(payload, review)
        payload = build_clip_motion(D.load_sample(path), row=row, video_url=video_url,
                                    provenance={"dataset_root_policy": "explicit_order_first_record", "source_npz": path.name,
                                                "materialization_miss": materialized.get("reason")})
        return _apply_motion_review(payload, review)
    artifact = store.work_dir / "analysis" / "moments" / f"{clip_id}.json"
    review_path = store.work_dir / "analysis" / "measurement_reviews.json"
    return repository.cached("clip_motion", parameters, [path, store.manifest_path, artifact, review_path], build)


def bout_analysis(store, bout_id, name):
    from fencingly_v2.analysis_payloads import build_bout_analysis
    repository = store.analysis_repository()
    man = store.manifest()
    own = man[man.bout_id.eq(bout_id) & (man.fotl_name.eq(name) | man.fotr_name.eq(name))].copy()
    if own.empty:
        raise FileNotFoundError("Bout group not found for this fencer")
    own = contextual_manifest(own)
    selected = repository.selected_index(own, name)
    artifacts = [store.work_dir / "analysis" / "measurements" / f"{clip_id}.json" for clip_id in selected.clip_id]
    paths = [store.manifest_path, store.work_dir / "analysis" / "measurement_reviews.json", *(directory / "index.csv" for directory in repository.npz_dirs), *map(Path, selected._npz_path), *artifacts]
    video_urls = {clip_id: store.video_url(clip_id)[0] for clip_id in own.clip_id}
    parameters = {"bout_id": bout_id, "fencer": name, "video_urls": video_urls}
    def build():
        raw, video = measurement_frames(store, selected)
        return build_bout_analysis(bout_id, name, own, raw, video_urls, video_stats_df=video,
                                   provenance={"video_coverage": "fragments", "axis": "observed_event_index",
                                               "measurement_origins": raw.attrs.get("measurement_origins", {}),
                                               "materialized_sources": raw.attrs.get("materialized_sources", [])})
    return repository.cached("bout_analysis", parameters, paths, build)

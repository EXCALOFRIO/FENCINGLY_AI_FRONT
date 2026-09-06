# FENCINGLY — private delivery

## Current review: blade image candidates with explicit uncertainty

**Referee → Blade image lab** opens frame-by-frame inspection with the original image, candidate overlay, native-frame access and JSON. The same disclosure is available in fencer/bout clip viewers. Only precomputed local reviews are read; opening the page does not run a detector or download videos. Included examples are labelled as references rather than new analysis of the active workspace.

The method combines curved line fragments, bright/dark ridge contrast, background rejection, a hand hypothesis, wrist-axis consistency and temporal candidate selection. It recovers visible parts of both blades in a clear example, but **complete, continuous, error-free tracking has not been achieved**. Misses and false candidates remain, including questionable ownership at a crossing. They are not promoted to verified tips, contact, parries, ripostes, priority or technique ratings. F78, the network, its weights and the preceding engine's decisions are unchanged.

Two real 36-frame windows were generated, and the native pose producer was also exercised on 15 frames. Candidate counts are not sporting accuracy or a percentage of weapon use. **1,006 CPU regressions pass**, alongside 24 browser checks, 28 invariants, 20 workspace checks, 23,732 i18n assertions, typecheck and build. These are software checks, not sporting accuracy; limitations are recorded in `verification/blade_review_verified.json`. `GUIA_COLAB.md` documents bounded local generation without downloading weights or overwriting reviews. Independent human blade/contact/priority annotations and assembled article PDFs remain outstanding.

## Previous review: lights, audio and difficult cases

Single-valid-light and two-light cases are kept separate. A lone right signal is not overridden by a left-motion hypothesis; white lights are not a second valid signal. First-light order or greater speed does not automatically establish right of way. Contradictory light metadata is rejected without guessing a replacement winner label.

The web review now asks for the clip's weapon and forwards it to inference. Previously the weapon was omitted, so the engine correctly abstained from two-light priority with an unknown weapon. Engine diagnostics are preserved, and the result exposes its reading source and audio-feature availability. Timing no longer replaces the verified neural callable, which had correctly invalidated portable receipts. The guard stays intact, and the combined path is checked with native loading and neural execution.

Notebook 02 adds an opt-in `SignalTrainingRecipe`: two-light validation focus, `none / flip / conservative` augmentation profiles and bounded augmentation/regularisation search. The reference recipe, TemporalNet and F78 are not silently replaced with a claimed optimum. The EN/ES/IT article and native feature definitions remain unchanged. The seven existing audio features can also capture the apparatus buzzer; they are not verified blade-contact labels.

**Checks for that review:** 979 CPU tests, 36 frontend cases using controlled inference responses, 25 invariants, 20 workspace checks, 23,332 i18n assertions, typecheck and build. Additional fits/trials are synthetic controls, not sporting accuracy. The local candidate census still has no audio in validation/test and no two-light test cases; extra augmented copies cannot fix that evaluation gap. See `GUIA_COLAB.md` and `verification/signal_review_verified.json`.

## Previous review: web reliability

Malformed recent-profile metadata and malformed featured/search lists no longer blank the page. Search retry requests fresh data rather than reusing the invalid response. Valid identities are retained; unknown optional measurements are not converted to zeros. Reading recent history does not rewrite its stored original.

The video library stores search, filters and clip selection in `video_*` URL parameters, independently of analytical/PDF scope. Tab changes, reload and browser history preserve the selection, including clips beyond the first 60. Country-name formatting reuses one formatter per language: the controlled 12,000-call helper benchmark changed from 173.34 ms to 26.47 ms, not a whole-page timing claim.

This revision passed **81 browser cases**: 45 real-local-API cases, 30 controlled recovery/history cases and six keyboard/Settings/theme cases. It also passed 25 invariants, 20 workspace checks, typecheck, build and 23,222 i18n assertions. The 91 backend/algorithm files, three notebooks and 98 study files remain byte-identical to the preceding delivery. Current evidence: `verification/web_review_verified.json`. The tests do not guarantee every browser, physical device or possible input.

## Previous review: measured improvements and EN/ES/IT study

Complete editions are available at `study/paper/en/main.tex`, `study/paper/es/main.tex` and `study/paper/it/main.tex`: 28 LaTeX sources, 49 measures, 21 methodological themes and 48 figures, 16 per language. Numbers, structure and citations are preserved. The article remains scientific rather than web-product documentation. Assembled article PDFs remain deferred.

Grouped evaluation of 4,000 fixed synthetic predictions and 800 bouts improved from median 1.370 s to 0.352 s, approximately 3.9 times faster, with an identical numerical report. This does not imply the same speed-up for whole training. Malformed boolean scores are also rejected instead of becoming points or coherent training labels; legitimate numerical scores remain unchanged. The architecture and native feature/training modules are preserved.

This revision passed 959 CPU regressions and 45 browser cases against a local API. No real Colab/CUDA/Drive execution or new independent human sporting reference is claimed. See `verification/improvements_verified.json`, `verification/trilingual_review.json` and `GUIA_COLAB.md`. Older retained reports remain historical evidence, not newly rerun checks.

## Arena interface · EN / ES / IT

A new browser starts in English. Settings offers Spanish and Italian; the choice persists locally and synchronizes across tabs. UI translations, chart labels and number formatting are local, without translation services. Proper names and original publications preserve their identity; source text without a deterministic translation is identified as original. App PDF reports remain in Spanish, as their controls state.

Athlete cards, the coaching lab, the A/VS/B matchup and motion replay share a consistent visual system, controls and focus states. Measurements retain their own units and sample sizes, and charts can expand. FIE and local histories remain separate. Replay has native full/arm views and a shared pose/chart timeline; original video playback is independent.

The sporting aesthetic does not invent ratings, probabilities or missing values. Reduced motion, keyboard access, modal focus, data gaps and quarantine remain explicit. Current UI evidence is recorded in `verification/ui_verification.json`; older verification files remain historical evidence for their earlier interface.

## Revision without new downloads

This revision uses only existing local files and installed dependencies. It installs no packages and downloads no videos, weights, FIE data or TeX tools. Restricted access, authentication requirements or denial responses are left pending: no retries or alternative access attempts without a new user decision.

See `GUIA_COLAB.md` for the first notebook test and `RESULTADOS_Y_LIMITES.md` for findings and remaining limitations. Earlier evidence is in `verification/verification_summary.json` and `verification/offline_verification.json`.

`verification/offline_delivery_assessment.json` records the previous optional flag request, blocked before downloading and never retried. The new country badges are local; their component no longer requests that CDN.

With dependencies already installed, run `python -B webapp_react/launch.py --no-fie` from `webapp`. Do not load remote videos or open external source links during an offline test. Installation commands below are instructions for a future authorized setup, not actions performed in this revision. If a package or weight is missing, record it and stop that step.

## Contents and status

- `webapp/`: editable Python/React sources and the compiled frontend. Node.js is not required to run it.
- `colab/notebooks/`: three complete current notebooks. The usual workflow is **01 → 02 → import into the local app**. Notebook 03 optionally starts that same web application.
- `study/paper/`: extensive English and Spanish LaTeX reports, bibliography, 32 vector figure PDFs and three identified real images. **The assembled article PDFs remain deferred by your decision.** Figure PDFs are not an assembled article.
- `verification/`: test results, browser captures and genuine dark Spanish web-report PDFs, which are separate from the scientific article.
- `MANIFEST.json` and `verify_delivery.py`: SHA-256 inventory of the initial delivery.

Nothing was published to GitHub. The delivery excludes node_modules, virtual environments, executable dependencies, original videos and YOLO weights. No small-demo or synthetic model is presented as a trained sporting model. Any frozen models under test-support directories are labelled engineering fixtures and are never activated by default.

## Run on another computer

Extract into a permanent **short path**, for example `C:/FENCINGLY`, and open a terminal in `FENCINGLY/webapp`. Deeply nested Windows paths can exceed filename limits when cache/checkpoint names are appended; use a shorter location rather than changing system policies. Package verification is performed outside the deep audit tree. Use 64-bit Python. The actually tested local environment is recorded in `verification/environment.json`; compatibility on every operating system is not assumed.

Windows example:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements_web.txt
.venv\Scripts\python -B webapp_react/launch.py
```

Open `http://127.0.0.1:8000`. On Linux/macOS use `.venv/bin/python`. Choose the official CPU PyTorch distribution appropriate to the machine; `2.14.0` was the local reference version, not a claim of a clean installation on every platform. Do not copy a Windows virtual environment into Colab or install a GPU stack implicitly. If package access is blocked, use an approved package source rather than bypassing TLS or changing security settings.

For new video extraction/refereeing on the PC, also install `requirements_processing.txt` and supply legitimate local pose weights:

```powershell
.venv\Scripts\python -m pip install -r requirements_processing.txt
.venv\Scripts\python -B webapp_react/launch.py --pose-weights "LOCAL_PATH/yolo11s-pose.pt" --clips-dir "LOCAL_PATH/videos"
```

The temporal classifier and the pose detector are different models. Importing a temporal model does not supply YOLO weights. Opening a profile does not implicitly download a detector or remote video. Remote videos require an explicit load action.

Use `--port 8001` for another port and `--no-fie` to avoid new FIE requests while using available local records. This is a local application, not an authenticated Internet-facing multiuser service.

### Included sample data

`webapp/data/all_gfy_info.json` preserves the 140,739-record source catalogue. That does not mean 140,739 playable videos or eligible training examples. The browsing manifest covers the catalogue, while the demo contains only **six real CPU-integration NPZ files**, materialized measurements/replay and selected previously retrieved FIE caches. Registered and processed counts intentionally differ.

FIE snapshots are not the federation's complete history. Original retrieval time, source and hashes are preserved. Copying a cache does not make it a fresh observation. Historical absolute paths in provenance are not paths to reuse on another machine.

### Import Colab results

1. Settings → **Colab workspace** → select the data workspace ZIP exported by notebook 02, not this source release ZIP.
2. **Prepare workspace** checks bounded paths, sizes, hashes, NPZ layout and the model contract without changing the active data/model.
3. Review the summary, then **Activate workspace**. Data and model switch together, old directories remain intact and frontend caches are cleared.
4. The launcher resumes the explicitly activated selection stored in `webapp/local_state/active_workspace.json`. Imported workspaces use state-relative paths, so moving the whole application preserves them. Explicit external resources need valid paths on the new host.

Browser workspace uploads are limited to **1 GiB**. Larger datasets can be restored locally with the bounded artifact helper and selected via `--work-dir`, or exported in separate stages. Do not relax validation limits to accept an unknown archive.

```powershell
.venv\Scripts\python -B webapp_react/launch.py --work-dir "LOCAL_PATH/verified_workspace"
```

`--fresh` selects packaged demo data without deleting earlier workspaces. `--check` prints startup paths without launching the server. A missing saved model/path produces an explicit error, not silent substitution.

## Two effective Colab phases

### 01 — Data and Evidence

Open `01_Data_and_Evidence.ipynb` in Colab and choose a GPU runtime if available. Upload the complete release ZIP when requested. The bootstrap verifies its pinned helper before executing release code and extracts only the shared webapp root. Set `EXPECTED_RELEASE_SHA256` from the checksum delivered alongside the private archive when you have a trusted reference. Never rewrite the helper hash to force an incompatible release through.

Before enabling `RUN_DATA=True`, set:

- `SOURCE_JSON = str(ROOT / "data" / "all_gfy_info.json")` for the supplied source.
- A persistent `GLOBAL_REGISTRY`; authorize `CREATE_NEW_GLOBAL_REGISTRY=True` only when intentionally creating the first registry, then retain that authority.
- Local `POSE_WEIGHTS`. The reference profile is `balanced960`, not a universally superior detector setting.
- `LOCAL_CLIPS_DIRS`/`LOCAL_PATHS`, or explicitly approve `DOWNLOAD_MISSING=True` for source links.
- Start with `N_CLIPS=4`, review QC and increase in batches. URL availability, labels, disk and hardware limit what can actually be processed.
- `FIE_CACHE_SOURCE = str(ROOT / "data" / "fie_tournaments_cache")` to seed the supplied cache. To expand it, enable both `RUN_FIE_PREFETCH` and `FIE_ONLINE` and provide reviewed event/person IDs. Similar names/scores are not sufficient linkage evidence.

The pipeline retains poses, native timestamps, observed/interpolated/missing masks, QC, measurements, motion and provenance. Materialized results can be imported without recomputation. Incompatible metadata, NPZ or method changes lead to explicit rejection/recomputation, not a false cache hit.

Work runs on local Colab disk and verified ZIP snapshots can be copied to Drive. Drive mounting requires authorization; a directory name alone is not persistence. Verify snapshots before closing a runtime. Original inputs remain unchanged; deleting the run's own downloaded videos is opt-in.

### 02 — Training

Use the same release and restore the workspace from 01. Review Store, labels, global registry and partition checks, then enable `RUN_TRAINING=True`.

The reference model is a small **TemporalNet TCN + Transformer hybrid**, d64, 78 features, at most 135 temporal steps and left/right classes. It trains on numerical sequences, not RGB pixels: relative pose, distance/speed, hands/feet, lights and contracted context, with explicit units and masks. The current supervised target is **foil post-touch winner classification**, not forecasting a bout winner or replacing an official referee.

Defaults are 12 maximum epochs, patience 4, batch 8, AdamW and zero Optuna trials. Model size is not evidence of superiority. Unvalidated auxiliary targets and time-warp are disabled. Split-unit separation and training-only normalization are checked; validation never silently replaces a missing test set.

Epoch checkpoints preserve model, optimizer, history and RNG. Exact continuation was contrasted in a small same-environment CPU interruption test with `num_workers=0`. **Actual Colab/CUDA execution remains untested here; CUDA resume is explicitly experimental.** Changing environments/recipes is not labelled identical continuation.

Portable v3 export carries binary weights, supported architecture, normalizer, semantic contract and CPU FP32 conformance evidence. The receiver does not execute arbitrary code from a model archive. Fingerprints and legacy gates are not rewritten to force a load. Export the complete workspace, not just weights.

### 03 — optional

`03_Shared_Web_App.ipynb` serves the same React/FastAPI application. It is unnecessary when the local PC app is used.

## Interpretation and verification

Pose interpolation is not new observed evidence or video-frame synthesis. Event/light zero is not independently verified physical contact time; apparatus and overlay delays have no assumed universal correction. Metres and m/s depending on assumed body scale remain estimates. User-provided 1.77 m and 1.96 m references are not independent ground truth.

Individual bouts, relays, team totals and unknown observed segments are not indiscriminately pooled. PDFs preserve the selected analysis scope; the default uses the first available scope as the web UI does. Exact reviewed bad NPZ hashes may be quarantined: scalar estimates are withheld and replay is diagnostic, not claimed corrected.

The historical 81-item pseudo-gold was LLM-labelled, not an independent human gold set. Agreement rates, passing tests and numerical conformance do not establish sporting accuracy.

From `FENCINGLY`, run `python -B verify_delivery.py`. From `webapp`, with CPU PyTorch and QA dependencies installed, run:

```powershell
.venv\Scripts\python -m pip install -r requirements_qa.txt
.venv\Scripts\python -B run_checks.py
```

The runner limits numerical threads and isolates test workspaces. Evidence in `verification/` distinguishes real local API/browser/report checks from controlled model/dataset fixtures and untested GPU environments.

To edit React, use `npm ci` and `npm run build` inside `webapp/webapp_react/frontend`; runtime users do not need this. Only current manifest-referenced compiled assets are included.

For a future article build, see `study/paper/shared/README.md`. It requires a legitimate local TeX setup and an explicit decision to compile; no placeholder article PDF or insecure tool download is supplied.

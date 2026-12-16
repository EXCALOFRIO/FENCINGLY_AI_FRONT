import argparse
import json
import os
from pathlib import Path, PureWindowsPath
import subprocess
import sys


def _relative(base, value):
    if not isinstance(value, str) or not value or "\\" in value or Path(value).is_absolute() or PureWindowsPath(value).drive or ".." in Path(value).parts:
        raise ValueError("Invalid saved relative path; choose the workspace explicitly")
    target = (base / value).resolve()
    if not target.is_relative_to(base.resolve()):
        raise ValueError("Saved path escapes its declared base")
    return target


def startup_configuration(application, state, *, work_dir=None, fresh=False):
    application, state = Path(application).resolve(), Path(state).resolve()
    saved = state / "active_workspace.json"
    configuration = None
    if work_dir is None and not fresh and saved.is_file():
        if saved.stat().st_size > 65536:
            raise ValueError("Saved workspace configuration is too large")
        configuration = json.loads(saved.read_text(encoding="utf-8"))
        if configuration.get("schema") != "fencingly.active-workspace.v1":
            raise ValueError("Unsupported saved workspace; use --fresh or --work-dir")
        location = configuration["location"]
        bases = {"state": state, "application": application}
        if location.get("base") in bases:
            work = _relative(bases[location["base"]], location["path"])
        elif location.get("base") == "external_explicit" and isinstance(location.get("path"), str) and Path(location["path"]).is_absolute():
            work = Path(location["path"]).resolve()
        else:
            raise ValueError("External workspace paths must be reselected on this computer")
    else:
        work = Path(work_dir).resolve() if work_dir is not None else application / "data"
    if not work.is_dir():
        raise FileNotFoundError(f"Workspace is unavailable: {work}. Use --work-dir or --fresh; previous files are preserved")
    if configuration is not None:
        name = configuration.get("manifest")
        if not isinstance(name, str) or Path(name).name != name or not name.startswith("manifest_") or not name.endswith(".csv"):
            raise ValueError("Invalid saved manifest filename")
        manifest = _relative(work, name)
        bundle_name = configuration.get("bundle")
        bundle = Path(bundle_name).resolve() if isinstance(bundle_name, str) and Path(bundle_name).is_absolute() else _relative(work, bundle_name) if bundle_name is not None else None
    else:
        manifests = sorted(work.glob("manifest_*.csv"))
        # A code-only installation can review local campaign reports. Explicit
        # workspaces must still resolve to exactly one existing manifest.
        if len(manifests) > 1 or (not manifests and work_dir is not None):
            raise ValueError("Choose a workspace with exactly one primary manifest_*.csv")
        manifest = manifests[0] if manifests else None
        bundle = work / "model_bundle.zip" if (work / "model_bundle.zip").is_file() else None
    for path in (manifest, bundle):
        if path is not None and not path.is_file():
            raise FileNotFoundError(f"Saved input is missing: {path}; no replacement was selected")
    return {"work_dir": work, "manifest": manifest, "bundle": bundle, "resumed": configuration is not None}


def main(argv=None):
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Start the shared FENCINGLY app and resume its explicitly activated workspace")
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--state-dir", type=Path, default=root / "local_state")
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--pose-weights", type=Path)
    parser.add_argument("--clips-dir", action="append", type=Path, default=[])
    parser.add_argument("--npz-dir", action="append", type=Path, default=[])
    parser.add_argument("--no-fie", action="store_true")
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    configuration = startup_configuration(root, args.state_dir, work_dir=args.work_dir, fresh=args.fresh)
    if args.check:
        print(json.dumps(configuration, default=str, indent=2))
        return 0
    work = configuration["work_dir"]
    clips = args.clips_dir or [path for path in (work / "clips", root / "data" / "clips") if path.is_dir()]
    environment = dict(os.environ, FENCINGLY_STATE_DIR=str(args.state_dir.resolve()), FENCINGLY_BUNDLE=str(configuration["bundle"] or ""),
                       FENCINGLY_MANIFEST=str(configuration["manifest"] or ""),
                       FENCINGLY_NPZ_DIRS=os.pathsep.join(str(path.resolve()) for path in args.npz_dir),
                       FENCINGLY_CLIPS=os.pathsep.join(dict.fromkeys(str(path.resolve()) for path in clips)),
                       FENCINGLY_POSE_WEIGHTS=str(args.pose_weights.resolve()) if args.pose_weights else "",
                       FENCINGLY_FIE="0" if args.no_fie else "1")
    command = [sys.executable, "-B", str(root / "webapp_react" / "server.py"), "--repo", str(root),
               "--work-dir", str(work), "--dist", str(root / "webapp_react" / "frontend" / "dist"),
               "--host", args.host, "--port", str(args.port), "--torch-threads", str(args.torch_threads)]
    print(f"Workspace: {work} ({'saved explicit selection' if configuration['resumed'] else 'explicit/default selection'})", flush=True)
    if configuration["manifest"] is None:
        print("Local reports available at /campanas. Select a workspace in Settings to search the archive.", flush=True)
    return subprocess.call(command, env=environment, cwd=root)


if __name__ == "__main__":
    raise SystemExit(main())

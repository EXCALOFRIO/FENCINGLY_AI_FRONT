import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest


def main():
    parser = argparse.ArgumentParser(description="CPU regression tests; not GPU or sporting accuracy validation")
    parser.add_argument("--pattern", default="test_*.py")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--force", action="store_true", help="sobrescribir --output si ya existe")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    if args.output and args.output.exists() and not args.force:
        raise SystemExit(f"{args.output} ya existe; usa --force para sobrescribirlo (se comprueba antes de correr los tests)")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ["MPLBACKEND"] = "Agg"
    for directory in ("deep_colab_20260905", "deep_portability_20260905"):
        (root / "agents" / directory).mkdir(parents=True, exist_ok=True)
    legacy = root / "tests" / "fixtures" / "legacy_notebooks"
    if legacy.is_dir():
        os.environ["FENCINGLY_TEST_NOTEBOOK_ROOT"] = str(legacy)
    timing = root / "tests" / "fixtures" / "timing_npz"
    if timing.is_dir():
        os.environ["FENCINGLY_MEASUREMENT_NPZ_DIR"] = str(timing)
    os.environ["FENCINGLY_REPORT_AUDIT_DIR"] = str(root / "test_output" / "reporting")
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="fencingly_default_test_") as directory:
        os.environ["FENCINGLY_WORK"] = directory
        os.environ["FENCINGLY_STATE_DIR"] = str(Path(directory) / "state")
        os.environ["FENCINGLY_FIE"] = "0"
        suite = unittest.defaultTestLoader.discover(str(root / "tests"), pattern=args.pattern)
        result = unittest.TextTestRunner(verbosity=2).run(suite)
    report = {"schema": "fencingly.regression-report.v1", "created_utc": datetime.now(timezone.utc).isoformat(),
              "tests_run": result.testsRun, "failures": len(result.failures), "errors": len(result.errors),
              "skipped": len(result.skipped), "successful": result.wasSuccessful(), "seconds": round(time.perf_counter() - started, 3),
              "failed_tests": [str(case) for case, _ in result.failures + result.errors],
              "scope": "CPU regression/contract tests; optional local fixtures may be skipped. No real CUDA or independent sporting accuracy claim."}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w" if args.force else "x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())

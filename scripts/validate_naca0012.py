"""Run isolated checks from the repository root."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid
import xml.etree.ElementTree as ET


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--quick", action="store_true")
    mode.add_argument("--full", action="store_true")
    parser.add_argument("--backend", choices=["numpy", "openmp"], default="numpy")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("threads must be positive")
    root = Path(__file__).resolve().parents[1]
    base = root/"output"/"naca0012-validation"
    base.mkdir(exist_ok=True, parents=True)
    out = base/uuid.uuid4().hex
    out.mkdir()
    sys.path.insert(0, str(root))
    from src.backends.threading_config import configure_thread_environment
    configure_thread_environment()
    env = dict(os.environ, NACA_OUTPUT=str(out), NACA_BACKEND=args.backend,
               NACA_THREADS=str(args.threads), OMP_NUM_THREADS=str(args.threads), MPLBACKEND="Agg")
    if args.backend == "openmp":
        env["NS_REQUIRE_OPENMP"] = "1"
    xml = out/"tests.xml"
    print(f"Checks and diagnostics: {out}", flush=True)
    status = subprocess.call([sys.executable, "-m", "pytest", "-q", "-rs", "--junitxml", str(xml),
                              "tests" if args.full else "tests/test_naca.py"], cwd=root, env=env)
    results = []
    try:
        cases = ET.parse(xml).iter("testcase")
    except (OSError, ET.ParseError) as exc:
        print(f"Missing or incomplete pytest report ({exc})")
        cases, status = [], 1
    for case in cases:
        name = case.get("classname")+"."+case.get("name")
        tag = next((t for t in ("failure", "error", "skipped") if case.find(t) is not None), None)
        results.append(dict(name=name, status=tag or "passed",
                            reason=case.find(tag).get("message") if tag else ""))
        if tag and "test_naca" in name:
            status = 1
    required = {"test_geometry", "test_stationary", "test_moving_restart",
                "test_motion", "test_stress_refinement", "test_surface_report",
                "test_separation", "test_cycle", "test_balanced_actuation",
                "test_control_run", "test_airfoil_study", "test_stage_times_and_moment",
                "test_channel_adapter"}
    if args.full:
        required.add("test_airfoil_mesh_sensitivity")
    passed = {r["name"].split(".")[-1].split("[")[0] for r in results
              if r["status"] == "passed" and ("test_naca." in r["name"]
                                              or "test_airfoil_backends." in r["name"])}
    missing = sorted(required-passed)
    if missing:
        print("Required checks missing or unsuccessful", ", ".join(missing))
    ok = status == 0 and not missing
    summary = dict(vars(args), success=ok, tests=results, missing=missing,
                   diagnostics=[str(p.relative_to(out)) for p in out.rglob("*")
                                if p.suffix in {".txt", ".png", ".csv"}])
    (out/"summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print("PASS" if ok else "FAIL", args.backend,
          sum(r["status"] == "passed" for r in results), "passed,",
          sum(r["status"] == "skipped" for r in results), "skipped.", out)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

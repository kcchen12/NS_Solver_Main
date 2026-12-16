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
    env = dict(os.environ, NACA_OUTPUT=str(out), NACA_BACKEND=args.backend,
               NACA_THREADS=str(args.threads), OMP_NUM_THREADS=str(args.threads), MPLBACKEND="Agg")
    xml = out/"tests.xml"
    status = subprocess.call([sys.executable, "-m", "pytest", "-q", "-rs", "--junitxml", str(xml),
                              "tests" if args.full else "tests/test_naca.py"], cwd=root, env=env)
    results = []
    for case in ET.parse(xml).iter("testcase") if xml.exists() else []:
        name = case.get("classname")+"."+case.get("name")
        tag = next((t for t in ("failure", "error", "skipped") if case.find(t) is not None), None)
        results.append(dict(name=name, status=tag or "passed",
                            reason=case.find(tag).get("message") if tag else ""))
        if tag and "test_naca" in name:
            status = 1
    ok = status == 0 and any("test_naca.test_stationary" in r["name"] for r in results)
    summary = dict(vars(args), success=ok, tests=results)
    (out/"summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print("PASS" if ok else "FAIL", args.backend, len(results), "checks,",
          sum(r["status"] == "skipped" for r in results), "skipped.", out)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

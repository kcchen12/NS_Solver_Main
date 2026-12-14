"""Coverage for the TOML compatibility layer and migrated case inputs."""

import hashlib
import json
from pathlib import Path
import sys

import pytest

from main import parse_args
from src.configuration import flatten, merge, read_toml, save_resolved, tomllib


ROOT = Path(__file__).resolve().parents[1]
MIGRATED = json.loads((ROOT / "configs/migration_manifest.json").read_text())


@pytest.mark.parametrize("record", MIGRATED, ids=[record["toml"] for record in MIGRATED])
def test_migrated_case_equivalence(record, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["main.py", "--config", str(ROOT / record["toml"])])
    resolved = vars(parse_args())
    for key in ("config", "experiment_config", "post_config", "study_config"):
        resolved.pop(key)
    actual = hashlib.sha256(json.dumps(resolved, sort_keys=True).encode()).hexdigest()
    assert actual == record["resolved_sha256"]


def test_default_case_and_precedence(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["main.py"])
    default = parse_args()
    assert Path(default.config).name == "reference.toml"
    case = tmp_path / "case.toml"
    case.write_text("[grid]\nnx=32\n[time]\ncfl=0.25\n", encoding="utf8")
    study = tmp_path / "study.toml"
    study.write_text('[grid]\nny=48\n[backend]\nbackend="openmp"\n[time]\ncfl=0.3\n', encoding="utf8")
    monkeypatch.setattr(sys, "argv", ["main.py", "--config", str(case), "--study-config", str(study),
                                      "--nx", "40", "--backend", "numpy"])
    args = parse_args()
    assert (args.nx, args.ny, args.cfl, args.backend, args.pressure_backend) == (40, 48, 0.3, "numpy", "scipy")


def test_body_arrays_replace_and_preserve_the_driver_roles():
    source = read_toml(ROOT / "configs/reference.toml")
    fields = flatten(source)
    assert fields["experiment"]["cylinder_downstream"]
    assert fields["experiment"]["cylinder_free_y_dof"]
    selected = merge(source, {"bodies": [{"role": "primary", "geometry": {"cylinder": False}}]})
    assert flatten(selected)["run"]["cylinder"] is False
    assert "cylinder_downstream" not in flatten(selected)["experiment"]


@pytest.mark.parametrize("text, problem", [
    ("[grid]\nnxx=8\n", "unknown TOML setting"),
    ('[grid]\nnx="64"\n', "must be int"),
    ("[grid]\nnx=1\n", "must be at least 2"),
    ("[time]\ncfl=0\n", "must be positive"),
    ('[pressure]\npressure_backend="multigrid"\n', "must be one of"),
    ('[[bodies]]\nrole="third"\n', "unsupported or duplicate"),
])
def test_invalid_toml_reports_path_and_setting(tmp_path, text, problem):
    case = tmp_path / "bad.toml"
    case.write_text(text, encoding="utf8")
    with pytest.raises(ValueError, match=f"bad.toml: .*{problem}"):
        read_toml(case)


def test_resolved_restart_keeps_each_snapshot(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["main.py", "--outdir", str(tmp_path), "--nx", "80"])
    original = parse_args()
    save_resolved(original)
    original.resume_from = "snap_000.10.npz"
    save_resolved(original)
    saved = [tomllib.loads(path.read_text(encoding="utf8"))["resolved"]
             for path in tmp_path.glob("resolved_config*.toml")]
    assert len(saved) == 2
    assert all(entry["nx"] == 80 for entry in saved)
    assert {entry["resume_from"] for entry in saved} == {"", "snap_000.10.npz"}


def test_named_case_routes_and_truncated_resolved_config(tmp_path, monkeypatch):
    from src.configuration import read_inputs
    from src.run_output import route_outputs

    flags = ["--case", "tandem/spacing_03D", "--grid-type", "uniform", "--truncate-y-cells", "2"]
    monkeypatch.setattr(sys, "argv", ["main.py", *flags])
    inputs = read_inputs(flags, ROOT)
    args = parse_args(inputs)
    route_outputs(args, inputs[0], tmp_path)
    assert Path(args.outdir).parent == tmp_path / "output/runs/tandem-spacing_03D"
    assert Path(args.results_dir) == Path(args.outdir) / "reports"
    config = tomllib.loads(save_resolved(args).read_text(encoding="utf8"))
    assert len(config["resolved"]["_truncated_yf"]) == args.ny + 1

    override = tmp_path / "paths.toml"
    override.write_text('[output]\noutdir="chosen"\nresults_dir="custom"\n')
    flags.extend(["--study-config", str(override), "--outdir", "explicit"])
    monkeypatch.setattr(sys, "argv", ["main.py", *flags])
    inputs = read_inputs(flags, ROOT)
    args = parse_args(inputs)
    route_outputs(args, inputs[0], tmp_path)
    assert (args.outdir, args.results_dir) == ("explicit", "custom")

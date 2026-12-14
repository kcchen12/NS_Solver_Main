"""Per-invocation records and destinations for the simulation driver."""

from contextlib import contextmanager, redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import sys
import traceback

from src.configuration import save_resolved
from src.io_utils import split_run_results_dir


def route_outputs(args, selection, root):
    """Apply CLI output conventions after the complete legacy argument merge."""
    outdir = Path(args.outdir)
    original = outdir
    # Named cases carry historical destinations for comparison with their TXT sources.
    named = selection.case is not None
    default = outdir in (Path("output"), root / "output")
    if selection.outdir is None and (default or named):
        label = (selection.case or Path(args.config).stem).replace("/", "-")
        parent = root / "output/runs" / label
        if args.resume_latest:
            runs = sorted(parent.iterdir(), reverse=True) if parent.is_dir() else []
            outdir = next((run for run in runs if any(run.glob("snap_*.npz"))), original)
        else:
            outdir = parent / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        args.outdir = str(outdir)
    if not args.results_dir or (named and selection.results_dir is None and outdir != original):
        args.results_dir = str(split_run_results_dir(outdir) or outdir / "reports")
    if args.restart_interpolation_outdir == "restart_output" and not selection.restart_interpolation_outdir:
        args.restart_interpolation_outdir = str(outdir.resolve() / "restart")


class Tee:
    def __init__(self, stream, log):
        self.stream = stream
        self.log = log

    def write(self, text):
        self.log.write(text)
        return self.stream.write(text)

    def flush(self):
        self.log.flush()
        self.stream.flush()


@contextmanager
def record_run(args):
    config = save_resolved(args)
    suffix = config.stem.removeprefix("resolved_config")
    metadata = config.with_name(f"run{suffix}.json")
    record = dict(started=datetime.now(timezone.utc).isoformat(), status="running",
                  config=config.name, argv=sys.argv, python=platform.python_version(),
                  platform=platform.platform(), backend=args.backend, pressure_backend=args.pressure_backend)

    def save():
        temp = metadata.with_suffix(".tmp")
        temp.write_text(json.dumps(record, indent=2) + "\n", encoding="utf8")
        temp.replace(metadata)

    save()
    with (config.parent / "run.log").open("a", encoding="utf8", buffering=1) as log:
        with redirect_stdout(Tee(sys.stdout, log)), redirect_stderr(Tee(sys.stderr, log)):
            print(f"Run {record['started']} | {config}")
            try:
                yield record
            except BaseException:
                record["status"] = "failed"
                traceback.print_exc(file=log)
                raise
            else:
                record["status"] = "complete"
            finally:
                record["ended"] = datetime.now(timezone.utc).isoformat()
                save()

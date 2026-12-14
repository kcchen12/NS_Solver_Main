"""Select a saved checkpoint for a tandem-cylinder batch case."""

from pathlib import Path

import numpy as np


def prepare_restart(driver, args):
    """Resume existing output, or let the case start fresh when none exists."""
    args.resume_from = ""
    args.resume_latest = any(Path(args.outdir).glob("snap_*.npz"))
    snapshot = driver._resolve_resume_snapshot(args)
    if snapshot is None:
        return True

    with np.load(snapshot, allow_pickle=False) as data:
        time = float(data["t"])
    if time >= args.t_end - 1e-12:
        print(f"{Path(args.outdir).parent.name}: already reached t={time:g}", flush=True)
        return False

    args.resume_from = snapshot
    args.resume_latest = False
    print(f"Continuing {Path(snapshot).name} at t={time:g} to t={args.t_end:g}", flush=True)
    return True

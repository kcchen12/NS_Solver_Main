"""Replot saved tandem-cylinder drag and lift histories and decomposition."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SOURCE = Path(__file__).resolve().parent
SUITE = SOURCE.parents[1] / "results/tandem_cylinders"
REPO = SUITE.parents[1]
sys.path.insert(0, str(REPO))
from analysis.single.aerodynamics import plot_drag_decomposition
from analysis.visualization.viewer import plot_coeff_history
from case_paths import case_results_dir


SKIP_SAMPLES = 5
SETTLED_START = 120.0
GRAPH_NAMES = (
    "coeff_history.png",
    "coeff_history_oscillation_only.png",
    "drag_decomposition.png",
)


def regenerate_case(results: Path) -> None:
    with TemporaryDirectory(prefix=".drag-plots-", dir=results) as directory:
        staging = Path(directory)
        for name in ("aero.csv", "drag_decomposition.csv"):
            source = results / name
            header, *samples = source.read_bytes().splitlines(keepends=True)
            samples = [row for row in samples if row.strip()]
            if len(samples) <= SKIP_SAMPLES:
                raise ValueError(f"{source} needs more than {SKIP_SAMPLES} samples")
            (staging / name).write_bytes(b"".join([header, *samples[SKIP_SAMPLES:]]))

        try:
            plot_coeff_history(
                str(staging / "aero.csv"),
                save_name="coeff_history.png",
                coeff_t_min=0.0,
                settled_coeff_t_min=SETTLED_START,
                results_dir=str(staging),
            )
            plot_drag_decomposition(
                str(staging / "drag_decomposition.csv"),
                results_dir=str(staging),
            )
        finally:
            plt.close("all")

        for name in GRAPH_NAMES:
            (staging / name).replace(results / name)


def main() -> int:
    cases = sorted((SUITE / "configs").glob("*/config.txt"))
    if not cases:
        print("No case configs found", file=sys.stderr)
        return 1
    failed = False
    for config in cases:
        case = config.parent.name
        try:
            regenerate_case(case_results_dir(SUITE, case))
        except (OSError, ValueError) as exc:
            print(f"{case}: {exc}", file=sys.stderr)
            failed = True
        else:
            print(f"{case}: updated all three graphs", flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())

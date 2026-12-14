"""Paths shared by the tandem-cylinder runners and post-processing tools."""

from pathlib import Path


def case_output_dir(suite: Path, case_name: str) -> Path:
    return suite / "output" / case_name


def case_results_dir(suite: Path, case_name: str) -> Path:
    return suite / "results" / case_name


def spacing_cases(suite: Path) -> list[Path]:
    return sorted((suite / "configs").glob("spacing_*D"), key=lambda case: float(case.name[8:-1]))

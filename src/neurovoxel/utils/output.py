"""Define the package version."""

import json
import subprocess
from datetime import UTC, datetime
from importlib.metadata import (
    distributions,
    version,
)
from pathlib import Path
from typing import Any

VERSION = version("Neurovoxel")
packages = {dist.metadata["Name"]: dist.version for dist in distributions()}


def _checkout_commit() -> str | None:
    """Return the source checkout commit when Git metadata is available."""
    root = Path(__file__).resolve().parents[3]
    if not (root / ".git").exists():
        return None
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],  # noqa: S607
            cwd=root,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


commit = _checkout_commit()


def save_parameters(
    filename: Path,
    data: dict[str, Any],
) -> None:
    """Save parameters to a JSON file."""
    with filename.open("w") as f:
        json.dump(data, f, indent=4)


def parameter_output(  # noqa: PLR0913
    paths: dict[str, str],
    analysis: dict[str, str | float | int | bool | None],
    statistical_maps: dict[str, list[str]],
    tabular_summary: str,
    atlasreader_output: list[str] | None,
    federated_analysis: bool = False,
) -> dict[
    str,
    dict[str, str]
    | dict[str, str | float | int | bool | None]
    | dict[str, list[str]]
    | str
    | list[str]
    | Any
    | None,
]:
    """Return a dictionary of parameters for saving."""
    timestamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S")
    output = {
        "paths": paths,
        "analysis": analysis,
        "version": VERSION,
        "timestamp (UTC)": timestamp,
        "commit": commit,
        "statistical maps in Main_OLS_Results": statistical_maps,
        "atlasreader output in output folder": atlasreader_output,
        "packages": packages,
    }
    if not federated_analysis:
        output["tabular summary in output folder"] = tabular_summary

    return output

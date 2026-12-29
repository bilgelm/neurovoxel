"""NeuroVoxel commands."""

import subprocess
import sys

import click


@click.command()
@click.option("--config-file", help="NeuroVoxel configuration file.")
@click.option("--autoload", is_flag=True, help="Autoload paths")
@click.option("--debug", is_flag=True, help="Enable debug mode")
@click.option(
    "--no-download-button",
    is_flag=True,
    help=(
        "Disable download button and automatically save to user-specified "
        "output directory"
    ),
)
@click.option(
    "--federated-analysis",
    is_flag=True,
    help="Enable federated analysis",
)
def run_app(
    config_file: str | None = None,
    autoload: bool = False,
    debug: bool = False,
    no_download_button: bool | None = None,
    federated_analysis: bool | None = None,
) -> None:
    """Start the NeuroVoxel streamlit app."""
    streamlit_app_path = "src/neurovoxel/app.py"
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        streamlit_app_path,
        "--server.fileWatcherType",
        "none",
    ]
    # if there are any options specified, need to first insert "--"
    if (
        config_file
        or autoload
        or debug
        or no_download_button
        or federated_analysis
    ):
        cmd = [*cmd, "--"]
        if config_file:
            cmd = [*cmd, "--config-file", config_file]
        if autoload:
            cmd = [*cmd, "--autoload"]
        if debug:
            cmd = [*cmd, "--debug"]
        if no_download_button:
            cmd = [*cmd, "--no-download-button"]
        if federated_analysis:
            cmd = [*cmd, "--federated-analysis"]
    subprocess.run(cmd, check=False)  # noqa: S603


@click.command()
def main() -> None:
    """NeuroVoxel command line interface."""


if __name__ == "__main__":
    main()

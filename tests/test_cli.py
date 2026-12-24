"""Test command line interface."""

from unittest.mock import Mock

import pytest
from click.testing import CliRunner

from neurovoxel.cli import main, run_app


def test_cli_help() -> None:
    """Test if CLI help runs."""
    runner = CliRunner()
    result = runner.invoke(main, ["--help"])
    assert result.exit_code == 0


def test_run_app_forwards_federated_analysis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Forward the federated flag even when it is the only app option."""
    mocked_run = Mock()
    monkeypatch.setattr("neurovoxel.cli.subprocess.run", mocked_run)

    result = CliRunner().invoke(run_app, ["--federated-analysis"])

    assert result.exit_code == 0
    command = mocked_run.call_args.args[0]
    assert command[-2:] == ["--", "--federated-analysis"]

"""CLI smoke tests via typer's CliRunner.

The tourist review found cli.py had zero coverage. These tests exercise
the real command surface end to end without touching the network.
"""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from chunkwright.cli import app

runner = CliRunner()

SAMPLE = Path(__file__).parent.parent / "examples" / "sample_zh.md"


@pytest.fixture(autouse=True)
def _no_tiktoken(monkeypatch: pytest.MonkeyPatch) -> None:
    """Force heuristic counting so tests never download encoding files."""
    monkeypatch.setenv("CHUNKWRIGHT_NO_TIKTOKEN", "1")


class TestRunCommand:
    def test_basic_run_writes_report(self, tmp_path: Path) -> None:
        out = tmp_path / "report.html"
        result = runner.invoke(app, ["run", str(SAMPLE), "--report", str(out)])
        assert result.exit_code == 0, result.output
        assert out.exists()
        assert "ChunkWright" in out.read_text(encoding="utf-8")

    def test_selected_strategies(self, tmp_path: Path) -> None:
        out = tmp_path / "r.html"
        result = runner.invoke(
            app,
            ["run", str(SAMPLE), "-s", "recursive", "-s", "markdown", "-r", str(out)],
        )
        assert result.exit_code == 0, result.output
        content = out.read_text(encoding="utf-8")
        assert "recursive" in content
        assert "markdown" in content

    def test_unknown_strategy_fails(self, tmp_path: Path) -> None:
        result = runner.invoke(
            app,
            ["run", str(SAMPLE), "-s", "nope", "-r", str(tmp_path / "r.html")],
        )
        assert result.exit_code == 1
        assert "nope" in result.output

    def test_missing_file_fails(self, tmp_path: Path) -> None:
        result = runner.invoke(
            app,
            ["run", str(tmp_path / "missing.md"), "-r", str(tmp_path / "r.html")],
        )
        assert result.exit_code == 1

    def test_empty_file_fails(self, tmp_path: Path) -> None:
        doc = tmp_path / "empty.md"
        doc.write_text("", encoding="utf-8")
        result = runner.invoke(
            app, ["run", str(doc), "-r", str(tmp_path / "r.html")]
        )
        assert result.exit_code == 1

    def test_heuristic_notice_printed(self, tmp_path: Path) -> None:
        out = tmp_path / "r.html"
        result = runner.invoke(app, ["run", str(SAMPLE), "-r", str(out)])
        assert result.exit_code == 0
        assert "启发式" in result.output


class TestStrategiesCommand:
    def test_lists_all_strategies(self) -> None:
        result = runner.invoke(app, ["strategies"])
        assert result.exit_code == 0, result.output
        for name in ("fixed", "recursive", "sentence", "markdown"):
            assert name in result.output


class TestVersionFlag:
    def test_version_printed(self) -> None:
        result = runner.invoke(app, ["--version"])
        assert result.exit_code == 0
        assert "chunkwright" in result.output

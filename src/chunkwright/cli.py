"""Command-line interface for ChunkWright."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from chunkwright import __version__
from chunkwright.chunkers import describe_strategies, get_chunker, list_strategies
from chunkwright.report import write_report
from chunkwright.tokens import TokenCounter
from chunkwright.types import StrategyResult

app = typer.Typer(
    help="ChunkWright: 中文优先的文档切分可视化工具 / Chinese-first chunking visualizer.",
    add_completion=False,
    no_args_is_help=True,
)
console = Console()


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"chunkwright {__version__}")
        raise typer.Exit


@app.command()
def run(
    document: Path = typer.Argument(..., help="待切分的文档路径（UTF-8 文本文件）"),
    strategies: list[str] = typer.Option(
        [],
        "--strategy",
        "-s",
        help="切分策略，可多次指定。默认全部运行。",
    ),
    chunk_size: int = typer.Option(512, "--chunk-size", help="每个 chunk 的最大字符数"),
    overlap: int = typer.Option(50, "--overlap", help="相邻 chunk 的重叠字符数"),
    report: Path = typer.Option(
        Path("chunkwright-report.html"),
        "--report",
        "-r",
        help="HTML 报告输出路径",
    ),
    open_report: bool = typer.Option(False, "--open", help="生成后自动用浏览器打开报告"),
) -> None:
    """切分文档并生成自包含 HTML 报告。"""
    if not document.exists():
        console.print(f"[red]文件不存在：{document}[/red]")
        raise typer.Exit(code=1)

    # utf-8-sig transparently strips a BOM if present (common on Windows);
    # behaves identically to utf-8 for BOM-less files.
    text = document.read_text(encoding="utf-8-sig")
    if not text.strip():
        console.print("[red]文档为空。[/red]")
        raise typer.Exit(code=1)

    selected = strategies or list_strategies()
    for name in selected:
        if name not in list_strategies():
            console.print(f"[red]未知策略 '{name}'。可用：{', '.join(list_strategies())}[/red]")
            raise typer.Exit(code=1)

    counter = TokenCounter()
    labels = describe_strategies()

    results: list[StrategyResult] = []
    for name in selected:
        chunker = get_chunker(name, chunk_size=chunk_size, overlap=overlap)
        results.append(chunker.chunk(text, counter))

    write_report(text, results, report, labels=labels, doc_name=document.name)

    table = Table(title=f"ChunkWright · {document.name}", show_edge=False)
    table.add_column("策略", style="bold")
    table.add_column("chunk 数", justify="right")
    table.add_column("平均 token", justify="right")
    table.add_column("最大 token", justify="right")
    table.add_column("重复率", justify="right")
    for r in results:
        total_chars = sum(c.char_length for c in r.chunks)
        dup_ratio = r.duplicated_chars / total_chars if total_chars else 0.0
        table.add_row(
            r.name,
            str(r.chunk_count),
            f"{r.avg_tokens:.1f}",
            str(r.max_tokens),
            f"{dup_ratio * 100:.1f}%",
        )
    console.print(table)
    console.print(f"[green]报告已生成：[/green]{report}")
    if counter.method == "heuristic":
        install_cmd = escape('pip install "chunkwright[tiktoken]"')
        console.print(
            f"[yellow]提示：正在使用启发式 token 计数（误差约 10-20%）。"
            f"如需精确计数请安装 tiktoken：{install_cmd}"
            f"（首次使用需联网下载编码文件）。[/yellow]"
        )
    else:
        console.print("[dim]token 计数方式：tiktoken 精确计数[/dim]")

    if open_report:
        import webbrowser

        webbrowser.open(report.resolve().as_uri())


@app.command("strategies")
def strategies_list() -> None:
    """列出所有可用的切分策略。"""
    table = Table(show_edge=False)
    table.add_column("策略", style="bold")
    table.add_column("说明")
    for name, desc in describe_strategies().items():
        table.add_row(name, desc)
    console.print(table)


@app.callback()
def main(
    version: bool = typer.Option(
        False, "--version", "-v", help="显示版本号", callback=_version_callback
    ),
) -> None:
    """ChunkWright CLI"""


if __name__ == "__main__":
    app()

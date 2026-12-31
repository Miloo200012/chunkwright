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
    overlap: int = typer.Option(
        50,
        "--overlap",
        help=(
            "相邻 chunk 的目标重叠字符数（实际为最接近的可达值；"
            "markdown 策略仅在单节超过 chunk-size 时生效）"
        ),
    ),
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
    if document.is_dir():
        console.print(f"[red]路径是一个目录，请指定文件：{document}[/red]")
        raise typer.Exit(code=1)

    # utf-8-sig transparently strips a BOM if present (common on Windows);
    # behaves identically to utf-8 for BOM-less files.
    try:
        text = document.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        console.print(
            f"[red]文件不是 UTF-8 编码（{exc.reason}）。[/red]\n"
            "[yellow]ChunkWright 仅支持 UTF-8（含 BOM）。"
            "GBK/GB18030 等编码请先转换：[/yellow]\n"
            "[dim]  iconv -f GBK -t UTF-8 input.txt > output.txt[/dim]"
        )
        raise typer.Exit(code=1) from exc
    except PermissionError as exc:
        console.print(f"[red]没有权限读取文件：{document}[/red]")
        raise typer.Exit(code=1) from exc
    except OSError as exc:
        console.print(f"[red]读取文件失败：{exc}[/red]")
        raise typer.Exit(code=1) from exc

    if not text.strip():
        console.print("[red]文档为空。[/red]")
        raise typer.Exit(code=1)

    # Normalise strategy names (lower-case, trimmed) and drop duplicates
    # so `-s Fixed -s FIXED` runs once instead of producing two identical
    # tabs in the report.
    selected: list[str] = []
    for raw in strategies or list_strategies():
        name = raw.strip().lower()
        if name not in list_strategies():
            console.print(f"[red]未知策略 '{raw}'。可用：{', '.join(list_strategies())}[/red]")
            raise typer.Exit(code=1)
        if name not in selected:
            selected.append(name)

    # Reject when some existing ancestor of the target is a file (e.g.
    # --report somefile/sub/r.html). A merely missing parent is fine:
    # write_report creates it.
    ancestor = report.parent
    while not ancestor.exists():
        ancestor = ancestor.parent
    if not ancestor.is_dir():
        console.print(
            f"[red]无法写入报告：{ancestor}[/red]\n"
            "[yellow]父路径中有一段是文件而不是目录，"
            "请用 --report 指定一个 .html 文件路径。[/yellow]"
        )
        raise typer.Exit(code=1)

    # The report must never land on the input document itself. Without this
    # check `chunkwright doc.md -r doc.md` reads the file, then overwrites
    # it with HTML — the source is gone. Resolve both sides so `./doc.md`,
    # `doc.md` and a symlink to it all compare equal; fall back to the
    # plain path comparison when the report does not exist yet.
    if report.exists() and report.resolve() == document.resolve():
        console.print(
            f"[red]--report 指向的是输入文档本身：{report}[/red]\n"
            "[yellow]报告会覆盖源文件，请换一个输出路径。[/yellow]"
        )
        raise typer.Exit(code=1)

    counter = TokenCounter()
    labels = describe_strategies()

    results: list[StrategyResult] = []
    try:
        for name in selected:
            chunker = get_chunker(name, chunk_size=chunk_size, overlap=overlap)
            results.append(chunker.chunk(text, counter))
    except ValueError as exc:
        console.print(f"[red]参数错误：{exc}[/red]")
        raise typer.Exit(code=1) from exc

    params = f"chunk_size={chunk_size} overlap={overlap}"
    report_existed = report.exists()
    try:
        write_report(text, results, report, labels=labels, doc_name=document.name, params=params)
    except (IsADirectoryError, PermissionError):
        console.print(
            f"[red]无法写入报告：{report}[/red]\n"
            "[yellow]目标是一个目录或没有写权限，请用 --report 指定一个 .html 文件路径。[/yellow]"
        )
        raise typer.Exit(code=1) from None
    except OSError as exc:
        console.print(f"[red]写入报告失败：{exc}[/red]")
        raise typer.Exit(code=1) from exc

    table = Table(title=f"ChunkWright · {document.name}", show_edge=False)
    table.add_column("策略", style="bold")
    table.add_column("chunk 数", justify="right")
    table.add_column("平均 token", justify="right")
    table.add_column("最大 token", justify="right")
    table.add_column("重复率", justify="right")
    table.add_column("实际重叠", justify="right")
    for r in results:
        total_chars = sum(c.char_length for c in r.chunks)
        dup_ratio = r.duplicated_chars / total_chars if total_chars else 0.0
        overlaps = [
            max(0, r.chunks[k - 1].end - r.chunks[k].start) for k in range(1, len(r.chunks))
        ]
        if not overlaps:
            overlap_cell = "—"
        elif min(overlaps) == max(overlaps):
            overlap_cell = f"{min(overlaps)}"
        else:
            overlap_cell = f"{min(overlaps)}–{max(overlaps)}"
        table.add_row(
            r.name,
            str(r.chunk_count),
            f"{r.avg_tokens:.1f}",
            str(r.max_tokens),
            f"{dup_ratio * 100:.1f}%",
            overlap_cell,
        )
    console.print(table)
    console.print(f"[green]报告已生成：[/green]{report}")
    if report_existed:
        console.print("[yellow]注意：该路径已有文件，已被本次报告覆盖。[/yellow]")
    if counter.method == "heuristic":
        install_cmd = escape('pip install "chunkwright[tiktoken]"')
        console.print(
            "[yellow]提示：正在使用启发式 token 计数（中文为主夹带英文术语的文档误差约 -5%，"
            "纯中文散文高估 10–30%，连续单字约 -50%，代码约 -45%，emoji 偏差更大）。"
            f"如需精确计数请安装 tiktoken：{install_cmd}"
            "（首次使用需联网下载编码文件）。[/yellow]"
        )
    else:
        console.print("[dim]token 计数方式：tiktoken 精确计数[/dim]")

    if open_report:
        import webbrowser

        if not webbrowser.open(report.resolve().as_uri()):
            console.print(f"[yellow]无法自动打开浏览器，请手动打开：[/yellow]{report.resolve()}")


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

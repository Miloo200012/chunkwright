# ChunkWright

[![CI](https://github.com/Miloo200012/chunkwright/actions/workflows/ci.yml/badge.svg)](https://github.com/Miloo200012/chunkwright/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

**Chinese-first document chunking visualizer for RAG pipelines.**

一条命令切分文档，生成自包含 HTML 报告 —— 看清每个 chunk 的边界、重叠与 token 分布。

[English](#english) | [中文](#中文)

---

## English

### Why ChunkWright

Most chunking tools treat Chinese as an afterthought. Chinese text has no spaces, has different sentence boundaries, and its tokens count very differently from English (one CJK character is roughly 1–2 tokens). ChunkWright is built Chinese-first:

- **4 chunking strategies**: fixed-length, CJK-aware recursive, Chinese sentence-aware, and Markdown heading-based
- **Self-contained HTML report**: inline CSS/JS, no external assets — open anywhere, send to anyone
- **CJK-aware token counting**: zero-dependency heuristic by default, optional `tiktoken` for exact counts
- **Chinese edge cases handled**: full-width punctuation, long sentences without spaces, mixed Chinese-English text

### Installation

For users:

```bash
pip install chunkwright            # after PyPI release
# or from source:
pip install git+https://github.com/Miloo200012/chunkwright.git
```

For development:

```bash
git clone https://github.com/Miloo200012/chunkwright.git
cd chunkwright
pip install -e ".[dev,tiktoken]"
```

### Quick start

Chunk any text document and generate a visual report:

```bash
chunkwright run examples/sample_zh.md --report report.html
```

Open `report.html` in a browser. You will see:

- The source text with **chunk regions highlighted** and **overlap regions hatched**
- A **strategy comparison table** (chunk count / avg tokens / max tokens / duplication ratio)
- A stats bar with **realised overlap** (min–max characters) next to the `--overlap` target you asked for
- Hover any region to see which chunk it belongs to, its token count, its heading (markdown strategy) and, for hatched regions, the exact overlap in characters
- Tabs at the top to switch between strategies

Sample report: [`examples/demo-report.html`](examples/demo-report.html) — generated from `examples/sample_zh.md` with `--chunk-size 300 --overlap 20` (download and open locally; GitHub renders HTML as source).

### CLI reference

```bash
chunkwright run DOCUMENT [OPTIONS]
```

| Option | Default | Description |
|---|---|---|
| `--strategy, -s` | all strategies | Strategy to run; repeatable. Choices: `fixed`, `recursive`, `sentence`, `markdown` |
| `--chunk-size` | `512` | Max characters per chunk |
| `--overlap` | `50` | Overlap characters between adjacent chunks |
| `--report, -r` | `chunkwright-report.html` | Output path of the HTML report |
| `--open` | off | Open the report in your browser after generating |

Examples:

```bash
# Only compare two strategies, smaller chunks:
chunkwright run doc.md -s recursive -s markdown --chunk-size 300 --overlap 20

# Generate and open immediately:
chunkwright run doc.md --report out.html --open
```

List available strategies:

```bash
chunkwright strategies
```

### Strategies

| Strategy | Description | Best for |
|---|---|---|
| `fixed` | Split at fixed character intervals with overlap | Uniform baselines |
| `recursive` | Separator-priority ladder (paragraph → Chinese sentence → clause → char) | General default |
| `sentence` | Split on Chinese/English sentence boundaries, pack sentences up to size | Prose-heavy documents |
| `markdown` | Split on ATX headings (`#`–`######`, up to 3 leading spaces); each chunk carries its heading in `Chunk.heading`; body-less parent headings are folded into their first child section | Structured docs, wikis |

Notes on the strategies:

- `sentence` keeps every sentence that fits in `chunk_size` whole and only cuts a sentence that is longer than the window, using the same separator ladder as `recursive` so the cut lands on clause punctuation (`，`, `、`, `；`) rather than mid-word. One exception: a sentence that *fills* the window on its own (longer than `chunk_size / 2`) is also cut on the ladder, because otherwise it would leave no room for overlap and the next chunk would start with zero shared context. `recursive`, by contrast, cuts at every clause marker regardless of sentence length. On prose whose sentences are all shorter than `overlap`, the two therefore produce **identical** output — both end up packing whole sentences; on ordinary prose with longer sentences they diverge.
- `markdown` does **not** recognise Setext headings (`===` / `---` underlines). A file with only Setext headings falls back to `recursive` for the whole document.
- `Chunk.heading` is metadata: `text`/`start`/`end` still point at the exact source span. It is the heading line (or, when body-less parent headings were folded in, several heading lines joined with `\n` — same format for LF and CRLF input). Use `Chunk.context_text` to get heading + body as a RAG pipeline would embed it; `token_count` already includes the heading.

### Use as a library

```python
from chunkwright.chunkers import get_chunker
from chunkwright.report import write_report
from chunkwright.tokens import TokenCounter

text = open("doc.md", encoding="utf-8").read()
counter = TokenCounter()  # auto: exact via tiktoken if installed, else heuristic

results = [
    get_chunker(name, chunk_size=512, overlap=50).chunk(text, counter)
    for name in ("recursive", "markdown")
]

write_report(
    text, results, "report.html", params="chunk_size=512 overlap=50"
)  # self-contained HTML
```

### Environment variables

| Variable | Effect |
|---|---|
| `CHUNKWRIGHT_NO_TIKTOKEN=1` | Skip tiktoken entirely (useful offline / air-gapped) |

### Known limitations

Read this before relying on the numbers:

- **UTF-8 only.** Input must be UTF-8 (with or without BOM). GBK / GB18030 / Big5 files are rejected with a hint — convert first, e.g. `iconv -f GBK -t UTF-8 input.txt > output.txt`.
- **Heuristic token counts are rough.** Without `tiktoken`, the estimate is a per-character cost model calibrated against `o200k_base`: CJK characters count 0.75 tokens each, ASCII 0.25. The factor is tuned for Chinese prose that carries some English terms (the typical RAG document), where it lands within about −5%. Pure Chinese prose without any Latin text comes out 10–30% *high* (every CJK char is billed the same 0.75, while real punctuation costs ~0.5); runs of isolated ideographs come out about −50%, source code about −45% (`def` / `return` are single real tokens), English prose about −5%. Emoji and rare characters drift further in both directions. Install the `tiktoken` extra when you need billing-grade numbers.
- **`--overlap` is a target, not a guarantee.** Overlap is realized at the granularity of the strategy's atomic units (pieces up to `overlap` characters for `recursive`; whole sentences for `sentence`), so the actual value is the attainable one *closest* to your setting. With `recursive` on ordinary prose it lands within roughly ±50% of the target; with `sentence` it lands on the sentence boundary nearest the target, and a sentence that would otherwise crowd out the overlap is cut on clause punctuation so the overlap survives. The report shows the real overlap so you can verify. The `markdown` strategy only applies overlap when a single section exceeds `--chunk-size`; otherwise sections are emitted whole with no overlap between them.
- **Not on PyPI yet.** Install from source for now.

---

## 中文

### 为什么需要 ChunkWright

多数切分工具对中文的支持都是事后补的。中文没有空格、分句逻辑不同、token 计数也和英文差异巨大（一个汉字约 1–2 个 token，英文平均 4 个字符才 1 个 token）。用英文中心的工具处理中文文档，参数会严重失真。ChunkWright 以中文优先设计：

- **4 种切分策略**：固定长度、中文感知递归、中文分句、Markdown 标题层级
- **自包含 HTML 报告**：CSS/JS 全部内联，零外部依赖，可离线打开、随处分发
- **CJK 感知 token 计数**：默认启发式（零依赖），装了 `tiktoken` 自动精确计数
- **中文边界场景全覆盖**：全角标点、无空格长句、中英混排

### 安装

普通用户：

```bash
pip install chunkwright            # PyPI 发布后可用
# 或从源码安装：
pip install git+https://github.com/Miloo200012/chunkwright.git
```

开发者（参与开发）：

```bash
git clone https://github.com/Miloo200012/chunkwright.git
cd chunkwright
pip install -e ".[dev,tiktoken]"
```

### 快速开始

切分任意文本文档并生成可视化报告：

```bash
chunkwright run examples/sample_zh.md --report report.html
```

用浏览器打开 `report.html`，你会看到：

- 原文上**高亮出每个 chunk 的区域**，**重叠区域带斜纹标记**
- **策略对比表**：chunk 数 / 平均 token / 最大 token / 重复率
- 统计栏显示**实际重叠**（min–max 字符数），紧挨着你设定的 `--overlap` 目标值
- 鼠标悬停任意区域，显示它属于哪个 chunk、token 数、所属标题（markdown 策略），斜纹区还显示精确的重叠字符数
- 顶部标签页随时切换策略

示例报告：[`examples/demo-report.html`](examples/demo-report.html)（由 `examples/sample_zh.md` 以 `--chunk-size 300 --overlap 20` 生成；GitHub 会把 HTML 显示为源码，下载到本地打开即可看到效果）。

### 命令行参数

```bash
chunkwright run 文档路径 [选项]
```

| 选项 | 默认值 | 说明 |
|---|---|---|
| `--strategy, -s` | 全部策略 | 指定策略，可重复。可选：`fixed`、`recursive`、`sentence`、`markdown` |
| `--chunk-size` | `512` | 每个 chunk 的最大字符数 |
| `--overlap` | `50` | 相邻 chunk 的重叠字符数 |
| `--report, -r` | `chunkwright-report.html` | HTML 报告输出路径 |
| `--open` | 关闭 | 生成后自动用浏览器打开 |

示例：

```bash
# 只对比两种策略，chunk 更小：
chunkwright run 文档.md -s recursive -s markdown --chunk-size 300 --overlap 20

# 生成后直接打开：
chunkwright run 文档.md --report 输出.html --open
```

查看所有可用策略：

```bash
chunkwright strategies
```

### 策略对照

| 策略 | 说明 | 适用场景 |
|---|---|---|
| `fixed` | 按固定字符间隔切分，带重叠 | 基线对照 |
| `recursive` | 分隔符优先级阶梯：段落 → 中文句子 → 子句 → 字符 | 通用默认 |
| `sentence` | 按中英文句子边界切分，按大小打包句子 | 散文类文档 |
| `markdown` | 按 ATX 标题切分（`#`–`######`，允许最多 3 个前导空格）；每个 chunk 的 `Chunk.heading` 携带所属标题；没有正文的父标题折叠进第一个子节 | 结构化文档、wiki |

策略说明：

- `sentence` 对放得进 `chunk_size` 的句子一律整句保留，只切超出窗口的长句，且复用 `recursive` 的分隔符阶梯，切口落在子句标点（`，`、`、`、`；`）而非词中间。有一个例外：单个句子就占满窗口（长度超过 `chunk_size / 2`）时也会被切开，否则它会把重叠挤没，下一个 chunk 从零共享上下文开始。`recursive` 则不论句子长短，在每个子句标记处都切。因此当文本的句子都短于 `overlap` 时，两者产出**完全相同**——都是在打包整句；普通散文里句子更长，二者就会分化。
- `markdown` **不识别** Setext 标题（`===` / `---` 下划线）。只有 Setext 标题的文件会整体退回 `recursive`。
- `Chunk.heading` 是元数据：`text`/`start`/`end` 仍指向原文精确区间。它是标题行（折叠了无正文的父标题时，是多行标题用 `\n` 连接——LF 和 CRLF 输入格式一致）。RAG 场景用 `Chunk.context_text` 拿到「标题 + 正文」；`token_count` 已包含标题开销。

### 当库用

```python
from chunkwright.chunkers import get_chunker
from chunkwright.report import write_report
from chunkwright.tokens import TokenCounter

text = open("doc.md", encoding="utf-8").read()
counter = TokenCounter()  # 自动：装了 tiktoken 就精确计数，否则启发式

results = [
    get_chunker(name, chunk_size=512, overlap=50).chunk(text, counter)
    for name in ("recursive", "markdown")
]

write_report(text, results, "report.html", params="chunk_size=512 overlap=50")  # 自包含 HTML
```

### 环境变量

| 变量 | 作用 |
|---|---|
| `CHUNKWRIGHT_NO_TIKTOKEN=1` | 完全跳过 tiktoken（离线/内网环境推荐） |

### 已知限制

依赖这里的数字之前请先读一遍：

- **仅支持 UTF-8。** 输入必须是 UTF-8 编码（带不带 BOM 都可以）。GBK / GB18030 / Big5 文件会被拒绝并给出提示——请先转换，例如 `iconv -f GBK -t UTF-8 input.txt > output.txt`。
- **启发式 token 数只是估算。** 不装 `tiktoken` 时使用按字符计价的模型，系数按 `o200k_base` 校准：CJK 字符每个 0.75 token，ASCII 0.25。系数按「中文为主、夹带少量英文术语」的文档（典型 RAG 文档）调校，在这类文档上误差约 −5%。不含任何英文的纯中文散文会**高估** 10–30%（每个 CJK 字符统一计 0.75，而真实标点约 0.5）；连续单字串约 −50%，源代码约 −45%（`def` / `return` 这类短标识符实际是单个 token），英文散文约 −5%。emoji 和生僻字在两个方向上偏差都更大。需要计费级精度请安装 `tiktoken` extra。
- **`--overlap` 是目标值，不是保证值。** 重叠在策略原子单元的粒度上实现（`recursive` 的单元不超过 `overlap` 字符；`sentence` 的单元是整句），实际值是能达到的**最接近**设定值的数值。`recursive` 在普通散文上误差大约在目标值的 ±50% 以内；`sentence` 则落在离目标最近的句子边界上，若某个句子会把重叠挤没，会在子句标点处切开以保住重叠。报告里显示的是真实重叠，可以自行核对。`markdown` 策略只在单个 section 超过 `--chunk-size` 时才应用 overlap；否则 section 整段输出，之间没有重叠。
- **尚未发布到 PyPI。** 目前请从源码安装。

## License

MIT

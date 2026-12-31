# ChunkWright

[![CI](https://github.com/Miloo200012/chunkwright/actions/workflows/ci.yml/badge.svg)](https://github.com/Miloo200012/chunkwright/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

**Chinese-first document chunking visualizer for RAG pipelines.**

一条命令切分文档，生成自包含 HTML 报告 —— 看清每个 chunk 的边界、重叠与 token 分布。

[English](#english) | [中文](#中文说明)

---

## English

Most chunking tools treat Chinese as an afterthought. Chinese text has no spaces, different sentence boundaries, and its tokens count very differently from English (one CJK character is roughly 1–2 tokens). ChunkWright is built Chinese-first:

- **4 chunking strategies**: fixed-length, CJK-aware recursive, Chinese sentence-aware, and Markdown heading-based
- **Self-contained HTML report**: inline CSS/JS, no external dependencies — open it anywhere, send it to anyone
- **CJK-aware token counting**: heuristic by default (zero dependencies), optional `tiktoken` for exact counts
- **Chinese-first edge cases**: full-width punctuation, long sentences without spaces, mixed Chinese-English text

### Install

```bash
pip install -e ".[dev,tiktoken]"
```

### Quick start

```bash
chunkwright run examples/sample_zh.md --report report.html
```

Open `report.html` in a browser: chunk boundaries highlighted on the source text, overlap regions hatched, per-chunk token stats and a summary panel.

Sample report: [`examples/demo-report.html`](examples/demo-report.html) — generated from `examples/sample_zh.md` (download and open locally; GitHub shows HTML as source).

### Strategies

| Strategy | Description | Best for |
|---|---|---|
| `fixed` | Split at fixed character intervals with overlap | Uniform baselines |
| `recursive` | Separator-priority ladder (paragraph → Chinese sentence → clause → char) | General default |
| `sentence` | Split on Chinese/English sentence boundaries | Prose-heavy documents |
| `markdown` | Split on heading levels, content stays with its heading | Structured docs, wikis |

## 中文说明

多数切分工具对中文的支持都是事后补的。中文没有空格、分句逻辑不同、token 计数也和英文差异巨大（一个汉字约 1–2 个 token）。ChunkWright 以中文优先设计：

- **4 种切分策略**：固定长度、中文感知递归、中文分句、Markdown 标题层级
- **自包含 HTML 报告**：CSS/JS 全部内联，零外部依赖，可离线打开、随处分发
- **CJK 感知 token 计数**：默认启发式（零依赖），可选 `tiktoken` 精确计数

```bash
pip install -e ".[dev,tiktoken]"
chunkwright run examples/sample_zh.md --report report.html
```

## License

MIT

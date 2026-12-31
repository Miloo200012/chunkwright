"""Self-contained HTML report generation.

The report is a single .html file: all CSS and JS inline, no external
assets. It renders the source text once, overlays chunk boundaries as
highlights, hatches overlap regions, and shows per-chunk token stats in
a side panel. Designed to be committed alongside docs or sent to anyone.
"""

from __future__ import annotations

import html
import json
import os
import re
from datetime import datetime
from pathlib import Path

from jinja2 import Environment

from chunkwright import __version__
from chunkwright.types import StrategyResult

_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>ChunkWright 报告 — {{ doc_name }}</title>
<style>
:root {
  --bg: #fafaf8;
  --panel: #ffffff;
  --ink: #1a1a1a;
  --muted: #6b6b6b;
  --line: #e4e1da;
  --accent: #c9612b;
  --accent-soft: rgba(201, 97, 43, 0.12);
}
* { box-sizing: border-box; }
body {
  margin: 0;
  font-family: "Segoe UI", "Microsoft YaHei", -apple-system, sans-serif;
  background: var(--bg);
  color: var(--ink);
  line-height: 1.75;
}
.wrap { max-width: 1200px; margin: 0 auto; padding: 32px 24px 80px; }
header { margin-bottom: 28px; }
h1 { font-size: 26px; margin: 0 0 4px; letter-spacing: .5px; }
h2 { font-size: 18px; margin: 0 0 14px; }
.sub { color: var(--muted); font-size: 14px; }
.sub code { background: var(--accent-soft); padding: 2px 6px; border-radius: 4px; }

.tabs { display: flex; gap: 8px; margin: 20px 0 16px; flex-wrap: wrap; }
.tab {
  border: 1px solid var(--line);
  background: var(--panel);
  padding: 8px 18px;
  border-radius: 999px;
  cursor: pointer;
  font-size: 14px;
  color: var(--muted);
  transition: all .15s ease;
}
.tab:hover { border-color: var(--accent); color: var(--ink); }
.tab.active {
  background: var(--accent);
  border-color: var(--accent);
  color: #fff;
  font-weight: 600;
}

.stats {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
  gap: 12px;
  margin-bottom: 24px;
}
.stat {
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: 10px;
  padding: 14px 16px;
}
.stat .k { font-size: 12px; color: var(--muted); margin-bottom: 2px; }
.stat .v { font-size: 22px; font-weight: 700; font-variant-numeric: tabular-nums; }
.stat .v small { font-size: 13px; font-weight: 400; color: var(--muted); }

.canvas-head {
  display: flex; justify-content: space-between; align-items: center;
  margin-bottom: 10px; flex-wrap: wrap; gap: 8px;
}
.canvas-head .hint { font-size: 13px; color: var(--muted); }
.legend { display: flex; gap: 16px; font-size: 13px; color: var(--muted); flex-wrap: wrap; }
.legend .item { display: inline-flex; align-items: center; gap: 6px; }
.swatch {
  width: 18px; height: 14px; border-radius: 3px;
  background: var(--accent-soft);
  border-bottom: 2px solid var(--accent);
}
.swatch.overlap {
  background: repeating-linear-gradient(
    45deg, var(--accent-soft), var(--accent-soft) 4px,
    rgba(201, 97, 43, 0.3) 4px, rgba(201, 97, 43, 0.3) 8px
  );
}

.canvas {
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: 12px;
  padding: 28px 32px;
  font-size: 15px;
  line-height: 2.1;
}
.canvas mark {
  background: var(--accent-soft);
  border-bottom: 2px solid var(--accent);
  color: inherit;
  cursor: pointer;
}
.canvas mark.overlap {
  background: repeating-linear-gradient(
    45deg, var(--accent-soft), var(--accent-soft) 5px,
    rgba(201, 97, 43, 0.22) 5px, rgba(201, 97, 43, 0.22) 10px
  );
}
.canvas mark:hover { background: rgba(201, 97, 43, 0.28); }
.canvas .gap { color: #b0aca3; }

.panel {
  position: fixed;
  right: 24px; top: 24px;
  width: 320px;
  max-height: calc(100vh - 48px);
  overflow-y: auto;
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: 12px;
  padding: 18px;
  box-shadow: 0 8px 30px rgba(0, 0, 0, 0.08);
  font-size: 13px;
  display: none;
  z-index: 10;
}
.panel.show { display: block; }
.panel h3 { margin: 0 0 8px; font-size: 15px; }
.panel .row { display: flex; justify-content: space-between; padding: 4px 0; }
.panel .row span:first-child { color: var(--muted); }
.panel pre {
  white-space: pre-wrap;
  word-break: break-all;
  background: var(--bg);
  border: 1px solid var(--line);
  border-radius: 8px;
  padding: 12px;
  font-size: 12px;
  max-height: 240px;
  overflow-y: auto;
  margin: 10px 0 0;
}

.compare { margin-top: 40px; border-top: 1px solid var(--line); padding-top: 28px; }
table { width: 100%; border-collapse: collapse; font-size: 13px; }
th, td { padding: 8px 10px; text-align: right; border-bottom: 1px solid var(--line); }
th:first-child, td:first-child { text-align: left; }
tbody tr:hover { background: var(--accent-soft); }

footer {
  margin-top: 40px; padding-top: 16px; border-top: 1px solid var(--line);
  font-size: 12px; color: var(--muted);
  display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px;
}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>ChunkWright 切分报告</h1>
    <div class="sub">
      文档 <code>{{ doc_name }}</code> · {{ doc_chars }} 字符
      · token 计数：<code>{{ token_method }}</code>
      {% if params %}· 参数 <code>{{ params }}</code>{% endif %}
      · 生成时间 {{ generated_at }}
    </div>
  </header>

  <div class="tabs" id="tabs"></div>
  <div class="stats" id="stats"></div>

  <div class="canvas-head">
    <div class="legend">
      <span class="item"><span class="swatch"></span>chunk 区域</span>
      <span class="item"><span class="swatch overlap"></span>重叠区域</span>
      <span class="item">悬停查看所属 chunk</span>
    </div>
  </div>
  <div class="canvas" id="canvas"><p class="gap">加载中…</p></div>

  <div class="compare">
    <h2>策略对比</h2>
    <table>
      <thead>
        <tr><th>策略</th><th>chunk 数</th><th>平均 token</th><th>最大 token</th><th>重复率</th></tr>
      </thead>
      <tbody>
        {% for s in strategies %}
        <tr>
          <td>{{ s.label | e }}（{{ s.name }}）</td>
          <td>{{ s.chunk_count }}</td>
          <td>{{ "%.1f" | format(s.avg_tokens) }}</td>
          <td>{{ s.max_tokens }}</td>
          <td>{{ "%.1f%%" | format(s.duplicated_ratio * 100) }}</td>
        </tr>
        {% endfor %}
      </tbody>
    </table>
  </div>

  <footer>
    <span>ChunkWright v{{ version }} · 自包含报告，可离线查看</span>
    <span>{{ strategies | length }} 种策略 · 共 {{ total_chunks }} 个 chunk</span>
  </footer>
</div>

<div class="panel" id="panel"></div>

<script>
const DATA = {{ data_json | safe }};

let activeStrategy = DATA.strategies[0] ? DATA.strategies[0].name : null;

function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
}
function fmtInt(n) { return Number(n).toLocaleString("zh-CN"); }
function strategyMeta(name) {
  return DATA.strategies.find(s => s.name === name) || null;
}

// -- tabs ---------------------------------------------------------------
function renderTabs() {
  const tabs = document.getElementById("tabs");
  tabs.innerHTML = "";
  DATA.strategies.forEach(s => {
    const t = el("button", "tab", s.label + "（" + s.chunk_count + "）");
    if (s.name === activeStrategy) t.classList.add("active");
    t.addEventListener("click", () => {
      activeStrategy = s.name;
      renderTabs(); renderStats(); renderCanvas(); hidePanel();
    });
    tabs.appendChild(t);
  });
}

// -- stats --------------------------------------------------------------
function renderStats() {
  const s = strategyMeta(activeStrategy);
  const stats = document.getElementById("stats");
  stats.innerHTML = "";
  if (!s) return;
  const items = [
    ["chunk 数", fmtInt(s.chunk_count), ""],
    ["总 token", fmtInt(s.total_tokens), ""],
    ["平均 token/chunk", s.avg_tokens.toFixed(1), ""],
    ["最大 chunk", fmtInt(s.max_tokens), "tokens"],
    ["重复率", (s.duplicated_ratio * 100).toFixed(1) + "%", "由重叠导致"],
    ["实际重叠", s.overlap_min === s.overlap_max
        ? fmtInt(s.overlap_min)
        : fmtInt(s.overlap_min) + " – " + fmtInt(s.overlap_max), "字符，min–max"],
  ];
  items.forEach(([k, v, note]) => {
    const box = el("div", "stat");
    box.appendChild(el("div", "k", k));
    const vNode = el("div", "v", v);
    if (note) {
      const small = el("small", null, " " + note);
      vNode.appendChild(small);
    }
    box.appendChild(vNode);
    stats.appendChild(box);
  });
}

// -- canvas -------------------------------------------------------------
function renderCanvas() {
  const s = strategyMeta(activeStrategy);
  const canvas = document.getElementById("canvas");
  canvas.innerHTML = "";
  if (!s || s.segments.length === 0) {
    canvas.appendChild(el("p", "gap", "该策略未产生 chunk。"));
    return;
  }
  const doc = DATA.document;
  const frag = document.createDocumentFragment();
  s.segments.forEach(seg => {
    const text = doc.slice(seg.start, seg.end);
    if (seg.chunks.length === 0) {
      frag.appendChild(document.createTextNode(text));
      return;
    }
    const m = el("mark");
    if (seg.overlap) m.classList.add("overlap");
    m.textContent = text;
    m.addEventListener("mouseenter", () => showPanel(seg));
    m.addEventListener("mouseleave", () => hidePanel());
    frag.appendChild(m);
  });
  canvas.appendChild(frag);
}

// -- panel --------------------------------------------------------------
function showPanel(seg) {
  const s = strategyMeta(activeStrategy);
  const panel = document.getElementById("panel");
  panel.innerHTML = "";
  const first = s.chunks[seg.chunks[0]];
  panel.appendChild(el("h3", null, "chunk #" + (seg.chunks[0] + 1)));
  const rows = [
    ["所属 chunk", seg.chunks.map(i => "#" + (i + 1)).join(", ")],
    ["字符区间", first.cp_start + " – " + first.cp_end + "（码点）"],
    ["字符数", fmtInt(first.char_length)],
    ["token 数", fmtInt(first.token_count)],
    ["重叠", seg.overlap ? "是" : "否"],
  ];
  if (first.heading) {
    rows.splice(1, 0, ["所属标题", first.heading.replace(/\\n+/g, " › ")]);
  }
  if (seg.overlap && seg.chunks.length >= 2) {
    const a = s.chunks[seg.chunks[0]], b = s.chunks[seg.chunks[1]];
    // Code-point coordinates, to agree with "字符区间" / "字符数" above
    // (start/end are UTF-16 units for JS slicing and differ once the
    // document contains an astral character).
    rows.splice(rows.length - 1, 0, ["重叠字符", fmtInt(a.cp_end - b.cp_start)]);
  }
  rows.forEach(([k, v]) => {
    const r = el("div", "row");
    r.appendChild(el("span", null, k));
    r.appendChild(el("span", null, v));
    panel.appendChild(r);
  });
  // Preview is sliced from DATA.document (UTF-16 units, same as start/end)
  // rather than stored per chunk. Cap at 400 units for the panel.
  const fullText = DATA.document.slice(first.start, first.end);
  const preview = fullText.length > 400 ? fullText.slice(0, 400) + "…" : fullText;
  const pre = el("pre", null, preview);
  panel.appendChild(pre);
  panel.classList.add("show");
}
function hidePanel() {
  document.getElementById("panel").classList.remove("show");
}

// -- boot ---------------------------------------------------------------
renderTabs();
renderStats();
renderCanvas();
</script>
</body>
</html>
"""


def _build_segments(chunks: list, doc_len: int | None = None) -> list[dict]:
    """Group consecutive positions with identical chunk coverage into segments.

    Returns a list of {start, end, chunks: [indices], overlap: bool}.
    Positions covered by no chunk become gap segments (chunks == []).

    ``doc_len`` pins the end of the canvas to the full document so that
    trailing whitespace dropped by the strategies (they never emit
    whitespace-only chunks) is still rendered as a gap instead of being
    silently cut off. Defaults to the last chunk end when unknown.
    """
    if not chunks:
        return []
    doc_end = (
        max(c.end for c in chunks) if doc_len is None else max(doc_len, max(c.end for c in chunks))
    )
    coverage: list[list[int]] = [[] for _ in range(doc_end)]
    for i, c in enumerate(chunks):
        for pos in range(c.start, c.end):
            coverage[pos].append(i)

    segments: list[dict] = []
    seg_start = 0
    cur: list[int] = coverage[0]
    for pos in range(1, doc_end):
        if coverage[pos] != cur:
            segments.append(
                {
                    "start": seg_start,
                    "end": pos,
                    "chunks": cur,
                    "overlap": len(cur) > 1,
                }
            )
            seg_start = pos
            cur = coverage[pos]
    segments.append(
        {
            "start": seg_start,
            "end": doc_end,
            "chunks": cur,
            "overlap": len(cur) > 1,
        }
    )
    return segments


def _strategy_payload(result: StrategyResult, label: str, doc_len: int | None = None) -> dict:
    chunks = [
        {
            "index": c.index,
            "start": c.start,
            "end": c.end,
            # Code-point coordinates: kept for display so "字符区间" and
            # "字符数" agree even on documents with emoji / astral chars.
            # start/end above are rewritten to UTF-16 units for JS slicing.
            "cp_start": c.start,
            "cp_end": c.end,
            "char_length": c.char_length,
            "token_count": c.token_count,
            # The chunk text is *not* duplicated here: it is recoverable
            # as DATA.document.slice(start, end) in the browser, and
            # embedding it per chunk made the report ~6x the document
            # size (4 strategies = 4 full copies). Same for heading,
            # which is derivable — but it is short, so keep it inline.
            "heading": c.heading,
        }
        for c in result.chunks
    ]
    duplicated = result.duplicated_chars
    total = sum(c["char_length"] for c in chunks)
    # Realised overlap between consecutive chunks (0 when disjoint). This
    # is the number the user actually got, as opposed to the --overlap
    # target, so the report can show both.
    overlaps = [
        max(0, result.chunks[k - 1].end - result.chunks[k].start)
        for k in range(1, len(result.chunks))
    ]
    return {
        "name": result.name,
        "label": label,
        "chunk_count": result.chunk_count,
        "total_tokens": result.total_tokens,
        "avg_tokens": result.avg_tokens,
        "max_tokens": result.max_tokens,
        "min_tokens": result.min_tokens,
        "duplicated_ratio": (duplicated / total) if total else 0.0,
        "overlap_min": min(overlaps) if overlaps else 0,
        "overlap_avg": (sum(overlaps) / len(overlaps)) if overlaps else 0.0,
        "overlap_max": max(overlaps) if overlaps else 0,
        "chunks": chunks,
        "segments": _build_segments(result.chunks, doc_len),
    }


def _utf16_map(document: str) -> list[int]:
    """Map Python code-point index -> JS UTF-16 unit index.

    Python strings index by code point; JS strings index by UTF-16 code
    units. Every character above U+FFFF (emoji, CJK Extension B, etc.)
    occupies two UTF-16 units, so raw offsets diverge after the first such
    character. ``result[cp]`` is the UTF-16 offset of code point ``cp``;
    the list has ``len(document) + 1`` entries.
    """
    mapping = [0] * (len(document) + 1)
    u16 = 0
    for cp, ch in enumerate(document):
        mapping[cp] = u16
        u16 += 2 if ord(ch) > 0xFFFF else 1
    mapping[len(document)] = u16
    return mapping


def render_report(
    document: str,
    results: list[StrategyResult],
    labels: dict[str, str] | None = None,
    doc_name: str = "document",
    params: str | None = None,
) -> str:
    """Render the self-contained HTML report. Returns HTML as a string.

    ``params`` is a short human-readable description of the chunking
    parameters (e.g. ``"chunk_size=300 overlap=20"``) recorded in the
    header so an archived report stays self-describing.
    """
    labels = labels or {}
    # Labels flow into two sinks: the JSON blob (rendered via textContent in
    # JS, safe) and direct template interpolation (escaped with |e in the
    # template). Keep the raw value here.
    strategies = [
        _strategy_payload(r, labels.get(r.name) or r.name, len(document)) for r in results
    ]
    total_chunks = sum(s["chunk_count"] for s in strategies)
    token_method = results[0].token_method if results else "heuristic"
    params = params or ""

    # Convert every offset to UTF-16 units so JS string indexing matches
    # Python code-point positions even with emoji / astral characters.
    u16 = _utf16_map(document)
    for s in strategies:
        for c in s["chunks"]:
            c["start"] = u16[c["start"]]
            c["end"] = u16[c["end"]]
        for seg in s["segments"]:
            seg["start"] = u16[seg["start"]]
            seg["end"] = u16[seg["end"]]

    data_json = _json_for_inline_script({"document": document, "strategies": strategies})

    env = Environment(autoescape=False)
    template = env.from_string(_TEMPLATE)
    return template.render(
        doc_name=html.escape(doc_name),
        doc_chars=len(document),
        token_method=html.escape(token_method),
        params=html.escape(params),
        generated_at=datetime.now().strftime("%Y-%m-%d %H:%M"),
        strategies=strategies,
        total_chunks=total_chunks,
        version=__version__,
        data_json=data_json,
    )


def _json_for_inline_script(payload: dict) -> str:
    """Serialize ``payload`` for embedding inside a ``<script>`` element.

    ``json.dumps`` alone is not enough: the HTML parser tokenises the
    script body before JS ever sees it, so these byte sequences must be
    neutralised or they can terminate the element early (``</script``) or,
    worse, put the tokenizer into the *script-data-escaped* state so that
    the real closing tag is swallowed and the page never boots:

    - ``</``          → closes the element (already handled by callers)
    - ``<!--``        → enters script-data-escaped state
    - ``<script``     → inside that state, enters double-escaped state
    - ``-->``         → exits the escaped state (paired with <!-- above)

    Escaping the ``<`` as ``\\u003c`` keeps the JSON semantically identical
    while making all four sequences invisible to the tokenizer.
    """
    text = json.dumps(payload, ensure_ascii=False)
    # Order matters: generic "</" first, then comment/script openers, then
    # the comment closer. "<script" is matched case-insensitively because
    # the HTML tokenizer is case-insensitive for tag names.
    text = text.replace("</", "<\\/")
    text = text.replace("<!--", "<\\u0021--")
    # Escape only the "<" and keep the matched text verbatim: the HTML
    # tokenizer is case-insensitive for tag names, so "<SCRIPT" must be
    # defused too, but the document must round-trip byte-for-byte — an
    # earlier version lower-cased the "s" and silently rewrote the source.
    text = re.sub(r"<script", lambda m: "\\u003c" + m.group(0)[1:], text, flags=re.IGNORECASE)
    text = text.replace("-->", "--\\u003e")
    return text


def write_report(
    document: str,
    results: list[StrategyResult],
    output: Path | str,
    labels: dict[str, str] | None = None,
    doc_name: str | None = None,
    params: str | None = None,
) -> Path:
    """Render and write the report to ``output``. Returns the output path.

    The write is atomic: the HTML is first written to a sibling temporary
    file, then renamed over ``output``. A crash or full disk mid-write
    therefore leaves the previous report intact (or no file at all) instead
    of a truncated half-page. The temp file lives in the same directory so
    the rename never crosses a filesystem boundary.
    """
    output = Path(output)
    html_str = render_report(
        document,
        results,
        labels=labels,
        doc_name=doc_name or output.name,
        params=params,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(f".{output.name}.tmp")
    try:
        tmp.write_text(html_str, encoding="utf-8")
        os.replace(tmp, output)
    except BaseException:
        # Clean up the half-written temp file on any failure so a failed
        # run does not litter the output directory.
        tmp.unlink(missing_ok=True)
        raise
    return output

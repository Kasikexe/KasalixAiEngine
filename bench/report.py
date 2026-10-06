"""Report generation: markdown, JSON, and a self-contained HTML page.

The HTML uses inline CSS bar charts and nothing else. No CDN, no chart library,
no build step — a report that cannot be opened offline is not much use when the
point is to settle an argument about which engine is faster.

The reports never editorialize. A CPU-bound Ollama run produces a chart showing
Ollama on CPU, because that is what was measured. Both the backend string and
the raw evidence for it travel from the runner into the output.
"""

from __future__ import annotations

import html
import json
from datetime import datetime
from pathlib import Path
from typing import Any

BAR_MAX_WIDTH_PX = 320


# ------------------------------------------------------------------ formatting


def _fmt(value: Any, suffix: str = "", digits: int = 1, missing: str = "-") -> str:
    """Format a number for display, or the missing marker."""
    if value is None:
        return missing
    try:
        return f"{float(value):,.{digits}f}{suffix}"
    except (TypeError, ValueError):
        return str(value)


def _median(report: dict[str, Any], mode: str, metric: str) -> float | None:
    return ((report.get("speed") or {}).get(mode) or {}).get(metric, {}).get("median")


def engine_label(engine: str) -> str:
    return {"kasalix": "Kasalix Engine", "ollama": "Ollama"}.get(engine, engine)


def _side_by_side(payload: dict[str, Any]) -> list[tuple[str, list[str], list[tuple[str, list[str]]]]]:
    """Join both engines' captured answers per prompt, for human side-by-side review.

    Returns ``[(model, [engine labels], [(prompt_id, [answer per engine])])]``.
    Only prompts that produced at least one answer are included; the prompt order
    comes from the first engine that ran the suite.
    """
    reports = [r for r in payload.get("results", []) if r.get("prompt_results")]
    joined: list[tuple[str, list[str], list[tuple[str, list[str]]]]] = []
    for model in dict.fromkeys(r["model"] for r in reports):
        per_model = [r for r in reports if r["model"] == model]
        by_engine = {
            r["engine"]: {p["prompt_id"]: p for p in r["prompt_results"]} for r in per_model
        }
        labels = [engine_label(r["engine"]) for r in per_model]
        order = list(next(iter(by_engine.values())))
        rows: list[tuple[str, list[str]]] = []
        for prompt_id in order:
            answers = [
                ((by_engine[r["engine"]].get(prompt_id) or {}).get("answer") or "").strip()
                or "(no answer)"
                for r in per_model
            ]
            rows.append((prompt_id, answers))
        joined.append((model, labels, rows))
    return joined


def _md_answer(text: str, limit: int = 280) -> str:
    """Make a model answer safe inside a markdown table cell, keeping line breaks."""
    escaped = html.escape(text.replace("\r\n", "\n"))
    escaped = escaped.replace("|", "\\|").replace("\n", "<br>")
    return escaped[:limit] + "…" if len(escaped) > limit else escaped


def backend_label(report: dict[str, Any]) -> str:
    """A short, honest description of the backend that served this report."""
    backend = report.get("backend") or {}
    if report.get("error"):
        return "not measured"
    kind = backend.get("kind")
    if kind == "ollama":
        processor = backend.get("ollama_processor")
        if processor:
            return f"Ollama: {processor}"
        return "Ollama: processor unknown"
    if kind in ("cpu", None):
        return "CPU"
    gpu = backend.get("gpu") or {}
    device = gpu.get("description") or "GPU"
    return f"{str(kind).upper()}: {device}"


def _bars(rows: list[tuple[str, float | None, str]], unit: str) -> str:
    """Render CSS bar rows. Pure inline styles so the page works offline."""
    values = [value for _, value, _ in rows if value is not None]
    top = max(values) if values else 0.0
    lines = []
    for label, value, suffix in rows:
        if value is None or top <= 0:
            lines.append(
                f'<div class="row"><span class="lbl">{html.escape(label)}</span>'
                f'<span class="bar na">n/a</span><span class="val">-</span></div>'
            )
            continue
        width = max(2, int(BAR_MAX_WIDTH_PX * (value / top)))
        lines.append(
            f'<div class="row"><span class="lbl">{html.escape(label)}</span>'
            f'<span class="bar" style="width:{width}px"></span>'
            f'<span class="val">{float(value):,.1f}{html.escape(suffix)}</span></div>'
        )
    return "\n".join(lines)


# --------------------------------------------------------------------- markdown


def render_markdown(payload: dict[str, Any]) -> str:
    meta = payload.get("meta", {})
    system = meta.get("system", {})
    results = payload.get("results", [])
    lines: list[str] = []

    lines.append("# KasalixAiEngine vs Ollama - V1 benchmark")
    lines.append("")
    lines.append(f"Generated {system.get('timestamp', 'unknown')}")
    lines.append("")
    lines.append(
        f"Host: {system.get('platform')} | {system.get('cpu_count')} CPU cores | "
        f"{system.get('ram_total_gb')} GB RAM"
    )
    lines.append(f"Ollama: {system.get('ollama_version') or 'not available'}")
    lines.append("")
    lines.append(f"> {meta.get('note', '')}")
    lines.append("")

    # ---- hardware reality --------------------------------------------------
    lines.append("## Which backend each engine actually used")
    lines.append("")
    lines.append("This is measured, not assumed. Our engine's device comes from the running")
    lines.append("llama-server's log; Ollama's comes from the PROCESSOR column of `ollama ps`.")
    lines.append("")
    lines.append("| Engine | Model | Backend | Verbatim evidence |")
    lines.append("|---|---|---|---|")
    for report in results:
        backend = report.get("backend") or {}
        evidence = backend.get("ollama_processor") or (
            (backend.get("gpu") or {}).get("description") or backend.get("kind") or "-"
        )
        lines.append(
            f"| {engine_label(report['engine'])} | `{report['model']}` | "
            f"{backend_label(report)} | `{html.escape(str(evidence))}` |"
        )
    lines.append("")

    # ---- model compatibility ------------------------------------------------
    compatibility = payload.get("compatibility", [])
    if compatibility:
        lines.append("## Model compatibility")
        lines.append("")
        lines.append("Every model was actually loaded, not assumed to work.")
        lines.append("")
        lines.append("| Model | Engine | Loads | Note |")
        lines.append("|---|---|---|---|")
        for entry in compatibility:
            verdict = "yes" if entry.get("compatible") else "**no**"
            note = entry.get("error") or f"{_fmt(entry.get('load_ms'), ' ms')} to load"
            lines.append(
                f"| `{entry['model']}` | {engine_label(entry['engine'])} | {verdict} | "
                f"{html.escape(str(note)[:160])} |"
            )
        lines.append("")

    # ---- speed --------------------------------------------------------------
    lines.append("## Speed")
    lines.append("")
    lines.append(f"Median of {meta.get('repetitions', '?')} repetitions. "
                 f"`max_tokens`={meta.get('max_tokens')}, temperature={meta.get('temperature')}.")
    lines.append("")

    usable = [r for r in results if not r.get("error")]
    for model in dict.fromkeys(r["model"] for r in results):
        per_model = [r for r in usable if r["model"] == model]
        if not per_model:
            continue
        lines.append(f"### `{model}`")
        lines.append("")
        lines.append("| Engine | Backend | Cold start | TTFT (ms) | Decode (tok/s) | Peak RSS (MB) |")
        lines.append("|---|---|---|---|---|---|")
        for report in per_model:
            lines.append(
                f"| {engine_label(report['engine'])} | {backend_label(report)} | "
                f"{_fmt(report.get('cold_start_ms'), ' ms', 0)} | "
                f"{_fmt(_median(report, 'warm', 'ttft_ms'), digits=0)} | "
                f"{_fmt(_median(report, 'warm', 'decode_tokens_per_second'), digits=1)} | "
                f"{_fmt(_median(report, 'warm', 'peak_rss_mb'), digits=0)} |"
            )
        lines.append("")

    # ---- quality ------------------------------------------------------------
    scored = [r for r in results if r.get("quality")]
    if scored:
        lines.append("## Quality")
        lines.append("")
        lines.append("Deterministic checks only: JSON parses, regex matches, exact matches, counts.")
        lines.append("Manual-review prompts are captured but excluded from the pass rate.")
        lines.append("")
        lines.append("| Engine | Model | Passed | Pass rate | Unscored (manual) |")
        lines.append("|---|---|---|---|---|")
        for report in scored:
            quality = report["quality"]
            lines.append(
                f"| {engine_label(report['engine'])} | `{report['model']}` | "
                f"{quality.get('passed')}/{quality.get('scored')} | "
                f"{_fmt((quality.get('pass_rate') or 0) * 100, '%', 1)} | "
                f"{quality.get('manual_unscored', 0)} |"
            )
        lines.append("")

        # Say so when the suite failed to separate the engines, rather than
        # letting an identical 100% read as a quality tie.
        rates = [
            r["quality"].get("pass_rate")
            for r in scored
            if r["quality"].get("pass_rate") is not None
        ]
        if len(rates) > 1 and len(set(rates)) == 1:
            lines.append(
                "> **This suite did not discriminate.** Both engines scored "
                f"{rates[0] * 100:.0f}%. At this model size these prompts are too easy to "
                "separate the engines, so treat this as a floor, not a quality tie. Harder "
                "prompts or a larger model would be needed to say anything useful here."
            )
            lines.append("")

        # Per-category, so a single weak category is visible rather than averaged away.
        categories: set[str] = set()
        for report in scored:
            categories.update((report["quality"].get("by_category") or {}).keys())
        if categories:
            lines.append("### Pass rate by category")
            lines.append("")
            header = "| Category | " + " | ".join(engine_label(r["engine"]) for r in scored) + " |"
            lines.append(header)
            lines.append("|---" * (len(scored) + 1) + "|")
            for category in sorted(categories):
                cells = []
                for report in scored:
                    stats = (report["quality"].get("by_category") or {}).get(category)
                    cells.append(_fmt((stats["pass_rate"] * 100) if stats else None, "%", 0))
                lines.append(f"| {category} | " + " | ".join(cells) + " |")
            lines.append("")

    # ---- outputs side by side -----------------------------------------------
    # The deterministic checks score mechanically; these are the answers a
    # human needs to read to judge the manual prompts (and to sanity-check the
    # machine verdicts), captured verbatim from both engines.
    joined = _side_by_side(payload)
    if joined:
        lines.append("## Outputs side by side")
        lines.append("")
        lines.append("Every prompt's answer from each engine, captured verbatim for")
        lines.append("human review. Manual prompts are judged here, not scored.")
        lines.append("")
        for model, labels, rows in joined:
            lines.append(f"### `{model}`")
            lines.append("")
            lines.append("| Prompt | " + " | ".join(labels) + " |")
            lines.append("|---" * (len(labels) + 1) + "|")
            for prompt_id, answers in rows:
                lines.append(
                    f"| `{prompt_id}` | " + " | ".join(_md_answer(a) for a in answers) + " |"
                )
            lines.append("")

    # ---- how to read the memory numbers -------------------------------------
    lines.append("## Reading the memory numbers")
    lines.append("")
    lines.append("Peak RSS is **not** a like-for-like comparison between these two engines, and")
    lines.append("should not be read as one:")
    lines.append("")
    lines.append("- Ollama keeps the weights GPU-resident. With a 1.4 GB model reported at")
    lines.append("  `100% GPU`, its `ollama.exe` process holds roughly 60 MB of host RSS.")
    lines.append("- `llama-server.exe` on Windows maps the same GGUF into the host working set,")
    lines.append("  so it shows the full model size in RSS *as well as* in VRAM.")
    lines.append("")
    lines.append("That difference is how each runtime maps weights, not evidence that one is")
    lines.append("leaner. Both engines' serving processes are counted, so the method is fair even")
    lines.append("though the number is not directly comparable. Peak VRAM is the more meaningful")
    lines.append("memory figure on this hardware, and it also has to be read as best-effort: it")
    lines.append("comes from the Windows GPU performance counters, which aggregate across all")
    lines.append("adapters rather than reporting the 7800 XT alone.")
    lines.append("")

    # ---- errors -------------------------------------------------------------
    failed = [r for r in results if r.get("error")]
    if failed:
        lines.append("## Runs that did not complete")
        lines.append("")
        for report in failed:
            lines.append(f"- **{engine_label(report['engine'])}** / `{report['model']}`: "
                         f"{html.escape(str(report['error']))}")
        lines.append("")

    lines.append("## Method")
    lines.append("")
    lines.append(f"- Both engines ran the same {meta.get('prompt_count')} single-turn prompts "
                 "in the same order.")
    lines.append("- Identical weights: both read the same GGUF blobs from Ollama's model store.")
    lines.append("- Reasoning mode disabled on both sides, so token counts are comparable.")
    lines.append("- Cold start includes model load; warm runs reuse a resident model.")
    lines.append("- Throughput is the backend's own reported rate when available, "
                 "client-measured otherwise.")
    lines.append("- Peak RSS counts each engine's serving processes: our `llama-server.exe` child, "
                 "and Ollama's out-of-tree daemon. Comparing one against only our own tree "
                 "would overstate our advantage by more than a gigabyte.")
    lines.append(f"- Total run time: {_fmt(meta.get('duration_s'), ' s', 1)}")
    lines.append("")
    return "\n".join(lines)


# ------------------------------------------------------------------------ html


def render_html(payload: dict[str, Any]) -> str:
    meta = payload.get("meta", {})
    system = meta.get("system", {})
    results = payload.get("results", [])
    usable = [r for r in results if not r.get("error")]

    def section_charts() -> str:
        blocks = []
        for model in dict.fromkeys(r["model"] for r in usable):
            per_model = [r for r in usable if r["model"] == model]
            rows_ttft = [
                (engine_label(r["engine"]), _median(r, "warm", "ttft_ms"), " ms") for r in per_model
            ]
            rows_decode = [
                (engine_label(r["engine"]), _median(r, "warm", "decode_tokens_per_second"), " tok/s")
                for r in per_model
            ]
            rows_cold = [
                (engine_label(r["engine"]), r.get("cold_start_ms"), " ms") for r in per_model
            ]
            rows_rss = [
                (engine_label(r["engine"]), _median(r, "warm", "peak_rss_mb"), " MB") for r in per_model
            ]
            blocks.append(
                f"<h3>{html.escape(model)}</h3>"
                f"<div class='grid'>"
                f"<div class='card'><h4>Time to first token (lower is better)</h4>{_bars(rows_ttft, 'ms')}</div>"
                f"<div class='card'><h4>Decode speed (higher is better)</h4>{_bars(rows_decode, 'tok/s')}</div>"
                f"<div class='card'><h4>Cold start (lower is better)</h4>{_bars(rows_cold, 'ms')}</div>"
                f"<div class='card'><h4>Peak RSS (lower is better)</h4>{_bars(rows_rss, 'MB')}</div>"
                f"</div>"
            )
        return "".join(blocks)

    def quality_table() -> str:
        scored = [r for r in results if r.get("quality")]
        if not scored:
            return "<p class='na'>No quality results.</p>"
        categories: set[str] = set()
        for report in scored:
            categories.update((report["quality"].get("by_category") or {}).keys())

        head = "".join(f"<th>{html.escape(engine_label(r['engine']))}</th>" for r in scored)
        overall_rows = "".join(
            f"<tr><td>{html.escape(engine_label(r['engine']))}</td>"
            f"<td>{r['quality'].get('passed')}/{r['quality'].get('scored')}</td>"
            f"<td>{_fmt((r['quality'].get('pass_rate') or 0) * 100, '%', 1)}</td></tr>"
            for r in scored
        )
        cat_rows = "".join(
            "<tr><td>" + html.escape(category) + "</td>"
            + "".join(
                "<td>"
                + _fmt(
                    (
                        ((r["quality"].get("by_category") or {}).get(category) or {}).get("pass_rate")
                        or 0
                    )
                    * 100,
                    "%",
                    0,
                )
                + "</td>"
                for r in scored
            )
            + "</tr>"
            for category in sorted(categories)
        )
        return (
            "<table><thead><tr><th>Engine</th><th>Passed</th><th>Pass rate</th></tr></thead>"
            f"<tbody>{overall_rows}</tbody></table>"
            f"<h4>By category</h4>"
            f"<table><thead><tr><th>Category</th>{head}</tr></thead><tbody>{cat_rows}</tbody></table>"
        )

    def outputs_table() -> str:
        blocks: list[str] = []
        for model, labels, rows in _side_by_side(payload):
            head = "".join(f"<th>{html.escape(label)}</th>" for label in labels)
            body = "".join(
                "<tr><td><code>" + html.escape(prompt_id) + "</code></td>"
                + "".join(
                    "<td>" + html.escape(answer).replace("\n", "<br>") + "</td>"
                    for answer in answers
                )
                + "</tr>"
                for prompt_id, answers in rows
            )
            blocks.append(
                f"<h3>{html.escape(model)}</h3>"
                f"<table><thead><tr><th>Prompt</th>{head}</tr></thead>"
                f"<tbody>{body}</tbody></table>"
            )
        return "".join(blocks) or "<p class='na'>No captured outputs.</p>"

    def backend_table() -> str:
        rows = "".join(
            "<tr><td>{}</td><td><code>{}</code></td><td>{}</td><td><code>{}</code></td></tr>".format(
                html.escape(engine_label(r["engine"])),
                html.escape(r["model"]),
                html.escape(backend_label(r)),
                html.escape(
                    str(
                        (r.get("backend") or {}).get("ollama_processor")
                        or ((r.get("backend") or {}).get("gpu") or {}).get("description")
                        or (r.get("backend") or {}).get("kind")
                        or "-"
                    )
                ),
            )
            for r in results
        )
        return (
            "<table><thead><tr><th>Engine</th><th>Model</th><th>Backend used</th>"
            "<th>Verbatim evidence</th></tr></thead>"
            f"<tbody>{rows}</tbody></table>"
        )

    def compat_table() -> str:
        entries = payload.get("compatibility", [])
        if not entries:
            return "<p class='na'>Not probed.</p>"
        rows = "".join(
            "<tr><td><code>{}</code></td><td>{}</td><td>{}</td><td>{}</td></tr>".format(
                html.escape(e["model"]),
                html.escape(engine_label(e["engine"])),
                "yes" if e.get("compatible") else "<strong class='bad'>no</strong>",
                html.escape(str(e.get("error") or f"{_fmt(e.get('load_ms'), ' ms', 0)} to load"))[:200],
            )
            for e in entries
        )
        return (
            "<table><thead><tr><th>Model</th><th>Engine</th><th>Loads</th><th>Note</th></tr></thead>"
            f"<tbody>{rows}</tbody></table>"
        )

    rates = [
        r["quality"].get("pass_rate")
        for r in results
        if r.get("quality") and r["quality"].get("pass_rate") is not None
    ]
    tie_note = (
        "<p class='note'><strong>This suite did not discriminate.</strong> Both engines scored "
        "the same pass rate. At this model size these prompts are too easy to separate the "
        "engines, so treat the result as a floor rather than a quality tie.</p>"
        if len(rates) > 1 and len(set(rates)) == 1
        else ""
    )

    failed = [r for r in results if r.get("error")]
    error_block = (
        "<h3>Runs that did not complete</h3><ul>"
        + "".join(
            f"<li><strong>{html.escape(engine_label(r['engine']))}</strong> / "
            f"<code>{html.escape(r['model'])}</code>: {html.escape(str(r['error']))}</li>"
            for r in failed
        )
        + "</ul>"
        if failed
        else ""
    )

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>KasalixAiEngine vs Ollama - benchmark</title>
<style>
  :root {{ color-scheme: light dark; --bg:#0f1115; --panel:#171a21; --fg:#e8eaed;
          --muted:#9aa0a6; --accent:#7aa2f7; --accent2:#9ece6a; --bad:#f7768e; }}
  @media (prefers-color-scheme: light) {{ :root {{ --bg:#f7f8fa; --panel:#fff;
          --fg:#1a1c1f; --muted:#5f6368; --accent:#3b5bdb; --accent2:#2f9e44; --bad:#e03131; }} }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:2rem 1.25rem; background:var(--bg); color:var(--fg);
         font:15px/1.55 ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif; }}
  .wrap {{ max-width:1100px; margin:0 auto; }}
  h1 {{ font-size:1.6rem; margin:0 0 .25rem; }}
  h2 {{ font-size:1.15rem; margin:2.2rem 0 .7rem; padding-bottom:.35rem;
        border-bottom:1px solid var(--muted); }}
  h3 {{ font-size:1rem; margin:1.6rem 0 .6rem; }}
  h4 {{ font-size:.85rem; margin:0 0 .6rem; color:var(--muted); font-weight:600;
        text-transform:uppercase; letter-spacing:.04em; }}
  .sub {{ color:var(--muted); font-size:.88rem; margin:0 0 1.5rem; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(300px,1fr)); gap:1rem; }}
  .card {{ background:var(--panel); border:1px solid var(--muted); border-radius:10px; padding:1rem; }}
  .row {{ display:grid; grid-template-columns:120px {BAR_MAX_WIDTH_PX}px 1fr; align-items:center;
          gap:.6rem; margin:.3rem 0; font-size:.85rem; }}
  .lbl {{ color:var(--fg); }}
  .val {{ color:var(--muted); font-variant-numeric:tabular-nums; }}
  .bar {{ display:block; height:14px; background:var(--accent); border-radius:3px; min-width:2px; }}
  .card:nth-child(2) .bar {{ background:var(--accent2); }}
  .bar.na {{ background:transparent; color:var(--muted); font-size:.8rem; }}
  table {{ width:100%; border-collapse:collapse; margin:.6rem 0 1rem; font-size:.87rem;
           background:var(--panel); border-radius:8px; overflow:hidden; }}
  th,td {{ text-align:left; padding:.5rem .7rem; border-bottom:1px solid var(--muted); }}
  th {{ color:var(--muted); font-weight:600; font-size:.78rem; text-transform:uppercase;
        letter-spacing:.03em; }}
  code {{ font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:.82em;
          background:rgba(127,127,127,.16); padding:.1rem .35rem; border-radius:4px; }}
  .bad {{ color:var(--bad); }}
  .na {{ color:var(--muted); }}
  .note {{ background:var(--panel); border-left:3px solid var(--accent); padding:.8rem 1rem;
           border-radius:0 8px 8px 0; color:var(--muted); font-size:.87rem; }}
  .foot {{ margin-top:2.5rem; color:var(--muted); font-size:.8rem;
           border-top:1px solid var(--muted); padding-top:1rem; }}
</style></head>
<body><div class="wrap">
  <h1>KasalixAiEngine vs Ollama</h1>
  <p class="sub">{html.escape(str(system.get("timestamp", "")))} &middot;
     {html.escape(str(system.get("platform", "")))} &middot;
     {html.escape(str(system.get("cpu_count")))} cores &middot;
     {html.escape(str(system.get("ram_total_gb")))} GB RAM</p>

  <p class="note">{html.escape(str(meta.get("note", "")))}
     Identical GGUF weights, identical prompts, reasoning disabled on both sides,
     median of {html.escape(str(meta.get("repetitions")))} repetitions.</p>

  <h2>Backend each engine actually used</h2>
  <p class="sub">Measured, not assumed: ours from the running llama-server's log,
     Ollama's from the PROCESSOR column of <code>ollama ps</code>.</p>
  {backend_table()}

  <h2>Speed</h2>
  {section_charts()}

  <h2>Quality</h2>
  <p class="sub">Deterministic checks only. Manual-review prompts are captured but unscored.</p>
  {tie_note}
  {quality_table()}

  <h2>Outputs side by side</h2>
  <p class="sub">Every prompt's answer from each engine, captured verbatim for human
     review. Manual prompts are judged here, not scored.</p>
  {outputs_table()}

  <h2>Reading the memory numbers</h2>
  <p class="note">Peak RSS is <strong>not</strong> a like-for-like comparison and should not be read
  as one. Ollama keeps weights GPU-resident, so its <code>ollama.exe</code> holds only ~60 MB of host
  RSS for a 1.4 GB model, while <code>llama-server.exe</code> maps the same GGUF into the host working
  set and shows the full size in RSS as well as VRAM. That is a difference in how each runtime maps
  weights, not an efficiency verdict. Both engines' serving processes are counted, so the method is
  fair even though the figure is not directly comparable. Peak VRAM is the more meaningful number here,
  and is itself best-effort: it comes from Windows GPU counters that aggregate all adapters.</p>

  <h2>Model compatibility</h2>
  <p class="sub">Every model was actually loaded.</p>
  {compat_table()}
  {error_block}

  <div class="foot">
    Generated by <code>bench/runner.py</code> &middot; {html.escape(str(meta.get("duration_s")))}s total.
    Self-contained: no external scripts, stylesheets, or fonts.
  </div>
</div></body></html>"""


def write_reports(payload: dict[str, Any], output_dir: Path) -> list[Path]:
    """Write report.md and index.html, returning the paths written."""
    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    md_path = output_dir / "report.md"
    md_path.write_text(render_markdown(payload), encoding="utf-8")
    written.append(md_path)

    html_path = output_dir / "index.html"
    html_path.write_text(render_html(payload), encoding="utf-8")
    written.append(html_path)

    json_path = output_dir / "results.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    written.append(json_path)

    return written


if __name__ == "__main__":  # pragma: no cover - re-render from an existing results.json
    import sys

    source = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    if source is None or source.is_dir():
        source = source / "results.json" if source else None
    if source is None or not source.is_file():
        print("usage: python -m bench.report <results.json|run-dir>")
        raise SystemExit(2)
    data = json.loads(source.read_text(encoding="utf-8"))
    target = source.parent
    for path in write_reports(data, target):
        print(f"wrote {path}")
"""HTML monitor for sweep results: one self-contained page (inline SVG + CSS, a few lines of JS
for tooltips), regenerated from results/*.csv with scripts/report.py.

Everything is computed with fp4cost.analysis, so the page shows the same numbers as
analyze_spread.py. Charts:
  verdict cards   gate pass/fail per backend x family (Llama shapes only)
  gate            median and p90 speedup of the oracle over the static default, vs the gate lines
  spread          per shape: every config's time / oracle, static default highlighted
  legality        status counts per backend / family / recipe
  noise           relative IQR per (shape, config), against the gate's 15%
  telemetry       SM clock and temperature in measurement order
  RQ3             recipe-dependence table, when there are two recipes
"""

from __future__ import annotations

import html
import math
from datetime import datetime

import numpy as np
import pandas as pd

from .analysis import (CLOCK_DROP, GATE_MEDIAN, clock_table, GATE_P90, GATE_SET, RQ3_SHARE, RQ3_SLOWDOWN, _shape_cols, _times,
                       _with_shape_set, regime_breakdown, rq3_table, spread_table)

STATUS_ORDER = ["ok", "wrong", "compile_error", "runtime_error", "not_applicable"]
STATUS_LABEL = {"ok": "ok", "wrong": "wrong result", "compile_error": "compile error",
                "runtime_error": "runtime error", "not_applicable": "not applicable"}
STATUS_VAR = {"ok": "--good", "wrong": "--critical", "compile_error": "--serious",
              "runtime_error": "--warning", "not_applicable": "--muted"}
SPREAD_CAP = 3.0  # spread chart y-axis tops out at 3x the oracle; slower configs sit on the cap

esc = html.escape


# --------------------------------------------------------------------------- SVG helpers

def _fmt(v: float, nd: int = 2) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "–"
    return f"{v:,.{nd}f}"


def _tip(text: str) -> str:
    return f' tabindex="0" data-tip="{esc(text, quote=True)}"'


def _nice_ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    if hi <= lo:
        hi = lo + 1
    raw = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(raw))
    step = min((s * mag for s in (1, 2, 2.5, 5, 10) if s * mag >= raw), default=raw)
    start = math.ceil(lo / step) * step
    return [round(start + i * step, 10) for i in range(int((hi - start) / step) + 1)]


class Plot:
    """A plot area with a linear x and y scale and room for axis labels."""

    def __init__(self, w, h, x0, x1, y0, y1, ml=48, mr=16, mt=12, mb=32):
        self.w, self.h, self.ml, self.mr, self.mt, self.mb = w, h, ml, mr, mt, mb
        self.x0, self.x1, self.y0, self.y1 = x0, x1, y0, y1
        self.parts: list[str] = []

    def X(self, v):
        return self.ml + (v - self.x0) / (self.x1 - self.x0 or 1) * (self.w - self.ml - self.mr)

    def Y(self, v):
        return self.h - self.mb - (v - self.y0) / (self.y1 - self.y0 or 1) * (self.h - self.mt - self.mb)

    def grid_y(self, ticks, fmt=lambda t: _fmt(t, 1), label=None):
        for t in ticks:
            y = self.Y(t)
            self.parts.append(f'<line class="grid" x1="{self.ml}" x2="{self.w - self.mr}" y1="{y:.1f}" y2="{y:.1f}"/>'
                              f'<text class="tick" x="{self.ml - 6}" y="{y + 4:.1f}" text-anchor="end">{fmt(t)}</text>')
        if label:
            self.parts.append(f'<text class="axlabel" x="{self.ml}" y="{self.mt - 2}" text-anchor="start">{esc(label)}</text>')

    def grid_x(self, ticks, fmt=lambda t: _fmt(t, 1), label=None):
        for t in ticks:
            x = self.X(t)
            self.parts.append(f'<line class="grid" y1="{self.mt}" y2="{self.h - self.mb}" x1="{x:.1f}" x2="{x:.1f}"/>'
                              f'<text class="tick" x="{x:.1f}" y="{self.h - self.mb + 16}" text-anchor="middle">{fmt(t)}</text>')
        if label:
            self.parts.append(f'<text class="axlabel" x="{self.w - self.mr}" y="{self.h - 4}" text-anchor="end">{esc(label)}</text>')

    def svg(self, title: str) -> str:
        return (f'<svg viewBox="0 0 {self.w} {self.h}" role="img" aria-label="{esc(title, quote=True)}" '
                f'preserveAspectRatio="xMinYMin meet">{"".join(self.parts)}</svg>')


# --------------------------------------------------------------------------- sections

def _group_name(r) -> str:
    return (f'{r["backend"]} · {r["family"]} · {r["recipe"]}' + (f' · {r["pipeline"]}' if r.get("pipeline") else "")
            + (f' · {r["regime"]}' if r.get("regime") else ""))


def verdict_cards(spread: pd.DataFrame) -> str:
    gating = spread[spread["gate_decides"]] if "gate_decides" in spread else \
        spread[spread["shape_set"].isin([GATE_SET, "unlabelled"])]
    if gating.empty:
        return '<p class="empty">No Llama-shape groups yet, so there is no gate verdict.</p>'
    cards = []
    for (be, fam), g in gating.groupby(["backend", "family"]):
        passed = g["gate_pass"].astype(bool)
        state = "pass" if passed.any() else "fail"
        best = g.loc[g["speedup_median"].idxmax()]
        cards.append(
            f'<div class="card"><div class="card-head"><span class="pill {state}">'
            f'<span aria-hidden="true">{"✓" if state == "pass" else "✕"}</span> Gate {"passes" if state == "pass" else "fails"}</span>'
            f'<span class="muted">{passed.sum()}/{len(g)} recipes</span></div>'
            f'<div class="card-title">{esc(be)} / {esc(fam)}</div>'
            f'<dl><dt>Best median speedup</dt><dd>{_fmt(best["speedup_median"])}×</dd>'
            f'<dt>Its p90</dt><dd>{_fmt(best["speedup_p90"])}×</dd>'
            f'<dt>Recipe</dt><dd class="mono">{esc(best["recipe"])}</dd></dl></div>')
    return f'<div class="cards">{"".join(cards)}</div>'


def gate_chart(spread: pd.DataFrame) -> str:
    g = spread.sort_values(["shape_set", "backend", "family", "recipe"]).reset_index(drop=True)
    if g.empty:
        return ""
    row_h, top = 30, 24
    h = top + row_h * len(g) + 40
    hi = max(GATE_P90 * 1.15, float(np.nanmax(g[["speedup_median", "speedup_p90"]].values)) * 1.05)
    p = Plot(760, h, 1.0, hi, 0, 1, ml=250, mr=24, mt=top, mb=40)
    p.grid_x(_nice_ticks(1.0, hi), fmt=lambda t: f"{t:.1f}×", label="speedup of per-shape oracle over static default")
    for v, name in ((GATE_MEDIAN, f"median gate {GATE_MEDIAN}×"), (GATE_P90, f"p90 gate {GATE_P90}×")):
        x = p.X(v)
        p.parts.append(f'<line class="gate" x1="{x:.1f}" x2="{x:.1f}" y1="{top - 6}" y2="{h - 40}"/>'
                       f'<text class="gate-label" x="{x + 4:.1f}" y="{top - 10}">{esc(name)}</text>')
    for i, r in g.iterrows():
        y = top + row_h * i + row_h / 2
        label = _group_name(r) + f' · {r["shape_set"]}'
        p.parts.append(f'<text class="rowlabel" x="{p.ml - 10}" y="{y + 4:.1f}" text-anchor="end">{esc(label)}</text>')
        xm, x9 = p.X(r["speedup_median"]), p.X(r["speedup_p90"])
        p.parts.append(f'<line class="connector" x1="{xm:.1f}" x2="{x9:.1f}" y1="{y:.1f}" y2="{y:.1f}"/>')
        tip = (f'{label}\nmedian {_fmt(r["speedup_median"])}× · p90 {_fmt(r["speedup_p90"])}× · max '
               f'{_fmt(r["speedup_max"])}×\nnaive median {_fmt(r["speedup_median_naive"])}× · static {r["static_config"]}\n'
               f'{int(r["n_shapes"])} shapes × {int(r["n_configs"])} configs')
        for x, cls in ((xm, "s1"), (x9, "s2")):
            p.parts.append(f'<circle class="dot {cls}" cx="{x:.1f}" cy="{y:.1f}" r="5"{_tip(tip)}/>')
    legend = ('<div class="legend"><span><i class="key dot s1"></i>median speedup</span>'
              '<span><i class="key dot s2"></i>p90 speedup</span>'
              '<span><i class="key gate"></i>gate thresholds (pass if either dot crosses its line)</span></div>')
    return legend + f'<div class="scroll">{p.svg("Gate chart")}</div>'


def spread_charts(ok: pd.DataFrame, spread: pd.DataFrame) -> str:
    out = []
    for _, r in spread.sort_values(["backend", "family", "recipe", "shape_set"]).iterrows():
        g = ok[(ok["backend"] == r["backend"]) & (ok["family"] == r["family"]) & (ok["recipe"] == r["recipe"])
               & (ok["shape_set"] == r["shape_set"])]
        t = _times(g, "median_us")
        ratio = t.div(t.min(axis=1), axis=0)
        static = r["static_config"]
        order = ratio[static].sort_values().index if static in ratio else ratio.index
        ratio = ratio.loc[order]
        n = len(ratio)
        w = max(360, min(980, 60 + 26 * n))
        p = Plot(w, 260, -0.5, n - 0.5, 1.0, SPREAD_CAP, ml=48, mr=12, mt=22, mb=46)
        p.grid_y([1, 1.5, 2, 2.5, 3], fmt=lambda t: f"{t:g}×", label="time ÷ fastest config")
        gy = p.Y(GATE_MEDIAN)
        p.parts.append(f'<line class="gate" x1="{p.ml}" x2="{w - p.mr}" y1="{gy:.1f}" y2="{gy:.1f}"/>')
        for i, (shape, row) in enumerate(ratio.iterrows()):
            x = p.X(i)
            sname = "×".join(str(int(v)) for v in (shape if isinstance(shape, tuple) else (shape,)))
            vals = row.dropna()
            for cfg, v in vals.items():
                if cfg == static:
                    continue
                y = p.Y(min(v, SPREAD_CAP))
                p.parts.append(f'<circle class="cfg" cx="{x:.1f}" cy="{y:.1f}" r="2.5"/>')
            if static in vals:
                v = vals[static]
                p.parts.append(f'<circle class="dot s1" cx="{x:.1f}" cy="{p.Y(min(v, SPREAD_CAP)):.1f}" r="4.5"'
                               + _tip(f"{sname}\nstatic {static}: {_fmt(v)}× the fastest\nfastest: {vals.idxmin()}\n"
                                      f"{len(vals)} legal configs, slowest {_fmt(vals.max())}×") + "/>")
            if n <= 24:
                p.parts.append(f'<text class="tick" transform="translate({x:.1f},{p.h - p.mb + 12}) rotate(35)" '
                               f'text-anchor="start">{esc(sname)}</text>')
        title = f'{_group_name(r)} · {r["shape_set"]}'
        out.append(f'<figure class="panel"><figcaption>{esc(title)} <span class="muted">· {n} shapes, sorted by '
                   f'static-default slowdown</span></figcaption><div class="scroll">{p.svg(title)}</div></figure>')
    legend = ('<div class="legend"><span><i class="key dot s1"></i>static default (best single config)</span>'
              '<span><i class="key cfg"></i>other legal configs</span>'
              f'<span><i class="key gate"></i>{GATE_MEDIAN}× line</span>'
              f'<span class="muted">configs slower than {SPREAD_CAP:g}× sit on the top edge</span></div>')
    return legend + "".join(out)


def legality_chart(df: pd.DataFrame) -> str:
    counts = df.groupby(["backend", "family", "recipe", "status"]).size().unstack(fill_value=0)
    statuses = [s for s in STATUS_ORDER if s in counts.columns] + [s for s in counts.columns if s not in STATUS_ORDER]
    row_h, top = 30, 8
    h = top + row_h * len(counts) + 34
    p = Plot(760, h, 0, 1, 0, 1, ml=250, mr=24, mt=top, mb=34)
    p.grid_x([0, 0.25, 0.5, 0.75, 1], fmt=lambda t: f"{t:.0%}", label="share of (shape, config) pairs")
    for i, (key, row) in enumerate(counts.iterrows()):
        y = top + row_h * i + 5
        total = row.sum()
        p.parts.append(f'<text class="rowlabel" x="{p.ml - 10}" y="{y + 14:.1f}" text-anchor="end">'
                       f'{esc(" · ".join(key))}</text>')
        acc = 0.0
        for s in statuses:
            c = row.get(s, 0)
            if not c:
                continue
            x0, x1 = p.X(acc / total), p.X((acc + c) / total)
            acc += c
            wseg = max(x1 - x0 - 2, 1)
            var = STATUS_VAR.get(s, "--muted")
            p.parts.append(f'<rect x="{x0:.1f}" y="{y:.1f}" width="{wseg:.1f}" height="20" rx="3" '
                           f'style="fill:var({var})"' + _tip(f'{" · ".join(key)}\n{STATUS_LABEL.get(s, s)}: {c} of '
                                                             f'{total} ({c / total:.0%})') + "/>")
    legend = '<div class="legend">' + "".join(
        f'<span><i class="key bar" style="background:var({STATUS_VAR.get(s, "--muted")})"></i>{STATUS_LABEL.get(s, s)}</span>'
        for s in statuses) + "</div>"
    return legend + f'<div class="scroll">{p.svg("Legality map")}</div>'


def noise_charts(ok: pd.DataFrame) -> str:
    if "iqr_us" not in ok:
        return '<p class="empty">No IQR column in these results.</p>'
    ok = ok.assign(rel_iqr=ok["iqr_us"] / ok["median_us"])
    edges = np.linspace(0, 0.30, 31)
    out = []
    for key, g in ok.groupby(["backend", "family", "recipe"]):
        v = g["rel_iqr"].clip(upper=edges[-1] - 1e-9)
        hist, _ = np.histogram(v, bins=edges)
        share = hist / max(len(v), 1)
        p = Plot(360, 190, 0, edges[-1], 0, max(share.max() * 1.1, 0.05), ml=40, mr=10, mt=20, mb=34)
        p.grid_y(_nice_ticks(0, p.y1, 4), fmt=lambda t: f"{t:.0%}", label="share of pairs")
        p.grid_x([0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30], fmt=lambda t: f"{t:.0%}")
        bw = p.X(edges[1]) - p.X(0)
        for i, s in enumerate(share):
            if s <= 0:
                continue
            x, y = p.X(edges[i]), p.Y(s)
            p.parts.append(f'<rect class="bar s1" x="{x + 1:.1f}" y="{y:.1f}" width="{bw - 2:.1f}" '
                           f'height="{p.Y(0) - y:.1f}" rx="2"' + _tip(
                               f'relative IQR {edges[i]:.0%}–{edges[i + 1]:.0%}' + ("+" if i == len(share) - 1 else "")
                               + f': {hist[i]} pairs ({s:.0%})') + "/>")
        gx = p.X(GATE_MEDIAN - 1)
        p.parts.append(f'<line class="gate" x1="{gx:.1f}" x2="{gx:.1f}" y1="{p.mt}" y2="{p.Y(0):.1f}"/>')
        med, p90 = g["rel_iqr"].median(), g["rel_iqr"].quantile(0.9)
        title = " · ".join(key)
        out.append(f'<figure class="panel small"><figcaption>{esc(title)} <span class="muted">· median '
                   f'{med:.1%}, p90 {p90:.1%}</span></figcaption>{p.svg("Noise " + title)}</figure>')
    note = (f'<p class="note">Relative IQR of each (shape, config) timing. The line marks '
            f'{GATE_MEDIAN - 1:.0%}, the speedup the gate looks for: if much of the mass sits near it, raise '
            f'<code>--reps</code> before trusting the spread.</p>')
    return note + f'<div class="grid-panels">{"".join(out)}</div>'


def telemetry_charts(df: pd.DataFrame) -> str:
    ok = df[df["status"] == "ok"]
    have = [c for c in ("sm_clock_med", "sm_clock_min", "temp_max") if c in ok and ok[c].notna().any()]
    if not have:
        return '<p class="empty">No clock or temperature columns in these results.</p>'
    out = []
    seq = ok.reset_index(drop=True)
    specs = [("sm_clock_med", "SM clock, median during samples", "MHz", "s1"),
             ("sm_clock_min", "SM clock, minimum during samples", "MHz", "s1"),
             ("temp_max", "GPU temperature, max during samples", "°C", "s2")]
    for col, title, unit, cls in specs:
        if col not in have:
            continue
        v = seq[col].astype(float)
        lo, hi = float(v.min()), float(v.max())
        pad = max((hi - lo) * 0.15, 5)
        p = Plot(480, 200, 0, max(len(v) - 1, 1), lo - pad, hi + pad, ml=52, mr=12, mt=20, mb=30)
        p.grid_y(_nice_ticks(lo - pad, hi + pad, 4), fmt=lambda t: f"{t:,.0f}", label=unit)
        p.grid_x(_nice_ticks(0, max(len(v) - 1, 1), 4), fmt=lambda t: f"{t:,.0f}", label="row, in measurement order")
        pts = " ".join(f"{p.X(i):.1f},{p.Y(y):.1f}" for i, y in enumerate(v))
        p.parts.append(f'<polyline class="line {cls}" points="{pts}"/>')
        imin = int(v.idxmin())
        p.parts.append(f'<circle class="dot {cls}" cx="{p.X(imin):.1f}" cy="{p.Y(v[imin]):.1f}" r="4"'
                       + _tip(f"lowest: {v[imin]:,.0f} {unit} at row {imin}") + "/>")
        out.append(f'<figure class="panel small"><figcaption>{esc(title)} <span class="muted">· {lo:,.0f}–{hi:,.0f} '
                   f'{esc(unit)}</span></figcaption>{p.svg(title)}</figure>')
    return f'<div class="grid-panels">{"".join(out)}</div>'


def table(df: pd.DataFrame, cols: list[str], fmts: dict | None = None) -> str:
    fmts = fmts or {}
    head = "".join(f"<th>{esc(c)}</th>" for c in cols)
    rows = []
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r.get(c)
            if c in fmts:
                s = fmts[c](v)
            elif isinstance(v, (bool, np.bool_)):
                s = "yes" if v else "no"
            elif isinstance(v, float):
                s = _fmt(v, 3)
            else:
                s = esc(str(v)) if v is not None and not (isinstance(v, float) and math.isnan(v)) else "–"
            num = isinstance(v, (int, float, np.number)) and not isinstance(v, (bool, np.bool_))
            cells.append(f'<td class="{"num" if num else ""}">{s}</td>')
        rows.append(f"<tr>{''.join(cells)}</tr>")
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


# --------------------------------------------------------------------------- page

CSS = """
/* Layout: one reading column of stacked sections; charts sit on a raised surface. */
:root {
  --page: #f6f7f8; --surface: #fdfdfc; --ink: #0d1014; --ink-2: #4c5157; --muted: #878b90;
  --grid: #e3e5e7; --axis: #c3c6ca; --ring: rgba(13,16,20,.10);
  --s1: #2a78d6; --s2: #eb6834; --cfg: rgba(76,81,87,.28);
  --good: #0ca30c; --warning: #fab219; --serious: #ec835a; --critical: #d03b3b;
  --banner: #fff4d6; --banner-ink: #5a4300;
  --sans: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  --mono: ui-monospace, "SFMono-Regular", "JetBrains Mono", Menlo, monospace;
}
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
  --page: #0e1013; --surface: #17191c; --ink: #eef0f2; --ink-2: #c0c4c9; --muted: #8b9096;
  --grid: #2a2d31; --axis: #3a3e43; --ring: rgba(255,255,255,.10);
  --s1: #3987e5; --s2: #d95926; --cfg: rgba(192,196,201,.30);
  --banner: #3a2f10; --banner-ink: #ffe3a1; color-scheme: dark; } }
:root[data-theme="dark"] {
  --page: #0e1013; --surface: #17191c; --ink: #eef0f2; --ink-2: #c0c4c9; --muted: #8b9096;
  --grid: #2a2d31; --axis: #3a3e43; --ring: rgba(255,255,255,.10);
  --s1: #3987e5; --s2: #d95926; --cfg: rgba(192,196,201,.30);
  --banner: #3a2f10; --banner-ink: #ffe3a1; color-scheme: dark; }
body { background: var(--page); color: var(--ink); font: 14px/1.5 var(--sans); }
.wrap { max-width: 1040px; margin: 0 auto; padding-block: 28px 64px;
  padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px));
  display: grid; gap: 28px; }
header { display: grid; gap: 6px; }
h1 { font-size: 1.6rem; line-height: 1.2; margin: 0; letter-spacing: -0.01em; text-wrap: balance; }
h2 { font-size: 1.05rem; margin: 0; text-wrap: balance; }
.sub { color: var(--ink-2); margin: 0; }
.meta { display: flex; flex-wrap: wrap; gap: 6px 18px; color: var(--muted); font-size: 12.5px; }
.meta b { color: var(--ink-2); font-weight: 600; }
.banner { background: var(--banner); color: var(--banner-ink); border-radius: 8px; padding: 10px 14px; font-weight: 500; }
section { background: var(--surface); border: 1px solid var(--ring); border-radius: 10px; padding: 18px;
  display: grid; gap: 12px; min-width: 0; }
.section-head { display: grid; gap: 2px; }
.section-head p { margin: 0; color: var(--ink-2); max-width: 70ch; }
.cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; }
.card { border: 1px solid var(--ring); border-radius: 8px; padding: 12px 14px; display: grid; gap: 6px; background: var(--surface); }
.card-head { display: flex; justify-content: space-between; align-items: center; gap: 8px; font-size: 12.5px; }
.card-title { font-weight: 600; font-size: 1.05rem; }
.card dl { margin: 0; display: grid; grid-template-columns: 1fr auto; gap: 2px 12px; font-size: 13px; }
.card dt { color: var(--ink-2); } .card dd { margin: 0; text-align: right; font-variant-numeric: tabular-nums; }
.pill { display: inline-flex; gap: 5px; align-items: center; font-weight: 600; font-size: 12px; padding: 2px 9px;
  border-radius: 999px; color: #fff; }
.pill.pass { background: var(--good); } .pill.fail { background: var(--critical); }
.muted { color: var(--muted); font-weight: 400; }
.mono, code { font-family: var(--mono); font-size: 12px; }
.legend { display: flex; flex-wrap: wrap; gap: 6px 16px; font-size: 12.5px; color: var(--ink-2); align-items: center; }
.legend span { display: inline-flex; gap: 6px; align-items: center; }
.key { display: inline-block; width: 10px; height: 10px; border-radius: 50%; }
.key.s1 { background: var(--s1); } .key.s2 { background: var(--s2); } .key.cfg { background: var(--cfg); width: 7px; height: 7px; }
.key.bar { border-radius: 2px; width: 12px; }
.key.gate { width: 14px; height: 0; border-radius: 0; border-top: 2px dashed var(--muted); }
.scroll { overflow-x: auto; min-width: 0; }
svg { display: block; width: 100%; height: auto; max-width: 100%; overflow: visible; }
.scroll > svg { min-width: 560px; }
.grid { stroke: var(--grid); stroke-width: 1; }
.tick { fill: var(--muted); font-size: 11px; font-variant-numeric: tabular-nums; }
.axlabel { fill: var(--ink-2); font-size: 11px; }
.rowlabel { fill: var(--ink); font-size: 12px; }
.gate { stroke: var(--muted); stroke-width: 1.5; stroke-dasharray: 4 3; }
.gate-label { fill: var(--ink-2); font-size: 11px; }
.connector { stroke: var(--axis); stroke-width: 2; stroke-linecap: round; }
.dot { stroke: var(--surface); stroke-width: 2; cursor: default; }
.dot.s1, .bar.s1 { fill: var(--s1); } .dot.s2 { fill: var(--s2); }
.cfg { fill: var(--cfg); }
.line { fill: none; stroke-width: 2; stroke-linejoin: round; stroke-linecap: round; }
.line.s1 { stroke: var(--s1); } .line.s2 { stroke: var(--s2); }
[data-tip]:hover, [data-tip]:focus { opacity: .8; outline: none; }
[data-tip]:focus-visible { stroke: var(--ink); stroke-width: 2; }
.panel { margin: 0; display: grid; gap: 6px; min-width: 0; }
.panel figcaption { font-size: 13px; font-weight: 600; }
.grid-panels { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 18px; }
.note, .empty { margin: 0; color: var(--ink-2); max-width: 70ch; }
table { border-collapse: collapse; font-size: 12.5px; width: 100%; }
th, td { padding: 6px 10px; border-bottom: 1px solid var(--grid); text-align: left; white-space: nowrap; }
th { color: var(--ink-2); font-weight: 600; }
td.num { text-align: right; font-variant-numeric: tabular-nums; }
#tip { position: fixed; pointer-events: none; z-index: 20; background: var(--ink); color: var(--page);
  font-size: 12px; line-height: 1.45; padding: 7px 10px; border-radius: 6px; white-space: pre; max-width: 90vw; }
@media (prefers-reduced-motion: no-preference) { [data-tip] { transition: opacity .12s; } }
"""

JS = """
(() => {
  const tip = document.getElementById('tip');
  const show = (el, x, y) => {
    tip.textContent = el.getAttribute('data-tip');
    tip.hidden = false;
    const r = tip.getBoundingClientRect();
    tip.style.left = Math.min(x + 14, innerWidth - r.width - 8) + 'px';
    tip.style.top = Math.max(8, y - r.height - 10) + 'px';
  };
  document.addEventListener('pointermove', e => {
    const el = e.target.closest && e.target.closest('[data-tip]');
    if (el) show(el, e.clientX, e.clientY); else tip.hidden = true;
  });
  document.addEventListener('focusin', e => {
    const el = e.target.closest && e.target.closest('[data-tip]');
    if (!el) return;
    const b = el.getBoundingClientRect(); show(el, b.right, b.top);
  });
  document.addEventListener('focusout', () => { tip.hidden = true; });
})();
"""


def _section(title: str, intro: str, body: str, sid: str) -> str:
    return (f'<section id="{sid}"><div class="section-head"><h2>{esc(title)}</h2>'
            f'{f"<p>{intro}</p>" if intro else ""}</div>{body}</section>')


def build_report(df: pd.DataFrame, sources: list[str], demo: bool = False, bare: bool = False) -> str:
    """The whole page. bare=True leaves out <!doctype>/<html>/<body> (for hosts that add their own)."""
    df = _with_shape_set(df)
    ok = df[df["status"] == "ok"]
    spread = spread_table(df) if not ok.empty else pd.DataFrame()
    gpu = ", ".join(sorted(map(str, df["gpu"].dropna().unique()))) if "gpu" in df else "unknown"
    n_shapes = df[_shape_cols(df)].drop_duplicates().shape[0] if _shape_cols(df) else 0

    meta = (f'<div class="meta"><span><b>{len(df):,}</b> rows</span><span><b>{n_shapes}</b> shapes</span>'
            f'<span><b>{df["config"].nunique()}</b> configs</span>'
            f'<span><b>{len(ok) / max(len(df), 1):.0%}</b> legal</span>'
            f'<span>backends <b>{esc(", ".join(sorted(df["backend"].unique())))}</b></span>'
            f'<span>GPU <b>{esc(gpu)}</b></span>'
            f'<span>generated <b>{datetime.now():%Y-%m-%d %H:%M}</b></span></div>'
            f'<div class="meta"><span>from {esc(", ".join(sources))}</span></div>')
    banner = ('<div class="banner">Demo data from the toy simulator (fp4cost.synthetic), not GPU measurements. '
              'Run <code>python scripts/report.py results/*.csv</code> once a sweep has written results.</div>'
              if demo else "")

    parts = [f'<header><h1>FP4 sweep monitor</h1><p class="sub">How much kernel configuration matters on '
             f'this GPU: gate verdict, spread, legality, noise and telemetry from the sweep CSVs.</p>{meta}</header>',
             banner]
    if spread.empty:
        parts.append('<p class="empty">No legal (status ok) rows yet.</p>')
    else:
        parts.append(_section("Gate verdict", f"Llama shapes only, all L2 regimes pooled. A family passes when, for some recipe, "
                              f"the median speedup reaches {GATE_MEDIAN}× or the p90 reaches {GATE_P90}×.",
                              verdict_cards(spread), "verdict"))
        parts.append(_section("Speedup over the best static config",
                              "Per group: how much faster the per-shape oracle is than the single best fixed config. "
                              "Noise-guarded where split-half medians exist (chosen on half A, scored on half B).",
                              gate_chart(spread), "gate"))
        parts.append(_section("Spread per shape", "Every legal config's time relative to the fastest one on that "
                              "shape. Shapes far above 1× for the static default are where tuning pays.",
                              spread_charts(ok, spread), "spread"))
    parts.append(_section("Legality map", "What happened to every (shape, config): only ok rows are timed.",
                          legality_chart(df), "legality"))
    if not ok.empty:
        parts.append(_section("Measurement noise", "", noise_charts(ok), "noise"))
        ct = clock_table(df)
        parts.append(_section("Clocks and temperature", "Drops in clock or a climbing temperature during a run "
                              f"show up here before they show up as noise. Clock rule: a shape is re-timed once, "
                              f"then left out of the analysis, if NVML reported power or thermal throttling or the "
                              f"clock fell more than {CLOCK_DROP:.0%} below the reference.",
                              table(ct, list(ct.columns)) + telemetry_charts(df), "telemetry"))
        rq3 = rq3_table(df)
        if not rq3.empty:
            parts.append(_section(
                "RQ3: does the best config change with the recipe?",
                f"A pair counts as recipe-dependent when the source recipe's best config is more than "
                f"{RQ3_SLOWDOWN:.0%} slower under the other recipe on at least {RQ3_SHARE:.0%} of legal shapes. "
                f"Illegal configs are a separate outcome.",
                table(rq3, ["backend", "family", "regime", "shape_set", "src", "dst", "n_shapes", "n_legal",
                            "share_slower", "slowdown_median", "share_illegal", "share_slower_fallback",
                            "recipe_matters"]), "rq3"))
        breakdown = regime_breakdown(df)
        if not breakdown.empty:
            parts.append(_section(
                "Breakdown by L2 regime",
                "Descriptive only, never part of the verdict. speedup: the gate group's static default on this "
                "regime's shapes. own: the regime's own static default.",
                table(breakdown, ["backend", "family", "recipe", "pipeline", "shape_set", "regime", "n_shapes",
                                  "static_config",
                                  "speedup_median", "speedup_p90", "speedup_max", "own_static_config",
                                  "own_speedup_median", "own_speedup_p90", "note"]), "regimes"))
        parts.append(_section("All groups", "The numbers behind the charts above.",
                              table(spread, ["backend", "family", "recipe", "pipeline", "shape_set", "n_shapes",
                                             "n_configs", "static_config", "speedup_median", "speedup_p90",
                                             "speedup_max", "speedup_median_naive", "gate_pass", "gate_decides",
                                             "note"],
                                    {"gate_pass": lambda v: "–" if v is None or (isinstance(v, float) and math.isnan(v))
                                     else ("pass" if v else "fail")}), "groups"))

    head = ('<title>FP4 sweep monitor</title>\n<meta name="claude:viewport-fit-sides" content="cover">\n'
            f'<style>{CSS}</style>\n')
    body = f'<main class="wrap">{"".join(parts)}</main><div id="tip" role="tooltip" hidden></div><script>{JS}</script>'
    if bare:
        return head + body
    return ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">'
            f'{head}</head><body>{body}</body></html>')


# --------------------------------------------------------------------------- demo data

def demo_frame(seed: int = 0) -> pd.DataFrame:
    """Toy-simulator data shaped like a real sweep CSV (two recipes, some illegal configs,
    split halves, telemetry), for previewing the page before any GPU results exist."""
    from .synthetic import synthetic_gemm_sweep
    rng = np.random.default_rng(seed)
    frames = []
    for i, recipe in enumerate(("mxfp4-rn", "nvfp4-rn")):
        d = synthetic_gemm_sweep(seed=seed + i).assign(recipe=recipe, backend="triton")
        noise = d["iqr_us"] / 1.35
        d["median_a_us"] = d["median_us"] + rng.normal(0, 1, len(d)) * noise * 0.3
        d["median_b_us"] = d["median_us"] + rng.normal(0, 1, len(d)) * noise * 0.3
        bad = rng.random(len(d))
        d.loc[bad < 0.06, "status"] = "compile_error"
        d.loc[(bad >= 0.06) & (bad < 0.08), "status"] = "not_applicable"
        d.loc[(bad >= 0.08) & (bad < 0.085), "status"] = "runtime_error"
        d.loc[d["status"] != "ok", ["median_us", "median_a_us", "median_b_us", "iqr_us"]] = np.nan
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    t = np.arange(len(df))
    df["temp_max"] = np.round(48 + 22 * (1 - np.exp(-t / 900)) + rng.normal(0, 0.6, len(df)))
    df["sm_clock_med"] = np.round(2790 - 6 * np.clip(df["temp_max"] - 62, 0, None) + rng.normal(0, 8, len(df)))
    df["sm_clock_min"] = df["sm_clock_med"] - np.abs(rng.normal(0, 25, len(df)))
    df["gpu"] = "demo (toy simulator)"
    return df


def load_results(paths: list[str]) -> pd.DataFrame:
    return pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)


def write_report(df: pd.DataFrame, out: str, sources: list[str], demo: bool = False, bare: bool = False) -> str:
    page = build_report(df, sources, demo=demo, bare=bare)
    with open(out, "w") as f:
        f.write(page)
    return out


__all__ = ["build_report", "demo_frame", "load_results", "write_report"]

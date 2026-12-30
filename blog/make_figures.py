#!/usr/bin/env python3
"""Draws every figure in the post from the committed result files.

    python make_figures.py        # writes figures/*.svg

Plain SVG, no plotting library. Colours come from CSS variables so the same file
works on a light or a dark page. One colour means one thing in every figure:
blue = cache on with the default bf16 cache (or tokens the cache can serve),
orange = cache off (or tokens that must be computed), aqua = fp8 cache,
yellow = the second TPU backend with an fp8 cache.
"""
import html
import json
import math
import os
import statistics as st

from results_io import HERE, PRICE, SLO_TTFT_MS, fit, mean_rows, measured, pct, raw, series

OUT = os.path.join(HERE, "figures")
FONT = '-apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif'
STYLE = f"""
.pc{{--pc-surface:#ffffff;--pc-t1:#191919;--pc-t2:#666666;--pc-grid:#e6e6e6;--pc-on:#257de0;--pc-off:#f47230;--pc-fp8:#00b894;--pc-alt:#f2a600;--pc-mid:#b4b4b4;font-family:{FONT}}}
@media (prefers-color-scheme: dark){{.pc{{--pc-surface:#191919;--pc-t1:#efefef;--pc-t2:#9c9c9c;--pc-grid:#353535;--pc-on:#338ced;--pc-off:#e76624;--pc-fp8:#00a888;--pc-alt:#d28e05;--pc-mid:#5e5e5e}}}}
.pc text{{fill:var(--pc-t2);font-size:12px}}
.pc .t1{{fill:var(--pc-t1)}}
.pc .ttl{{fill:var(--pc-t1);font-size:13px;font-weight:600}}
.pc .num{{font-variant-numeric:tabular-nums}}
.pc .grid{{stroke:var(--pc-grid);stroke-width:1;fill:none}}
.pc .ref{{stroke:var(--pc-t2);stroke-width:1.5;stroke-dasharray:6 4;fill:none}}
.pc .ln{{fill:none;stroke-width:2;stroke-linejoin:round;stroke-linecap:round}}
.pc .dot{{stroke:var(--pc-surface);stroke-width:2}}
.pc .pt{{stroke:var(--pc-surface);stroke-width:1;fill-opacity:.75}}
.pc .s-on{{stroke:var(--pc-on)}} .pc .f-on{{fill:var(--pc-on)}}
.pc .s-off{{stroke:var(--pc-off)}} .pc .f-off{{fill:var(--pc-off)}}
.pc .s-fp8{{stroke:var(--pc-fp8)}} .pc .f-fp8{{fill:var(--pc-fp8)}}
.pc .s-alt{{stroke:var(--pc-alt)}} .pc .f-alt{{fill:var(--pc-alt)}}
.pc .f-mid{{fill:var(--pc-mid)}}
.pc .inbar{{fill:#ffffff;font-size:12px;font-weight:600}}
"""


def esc(s):
    return html.escape(str(s), quote=True)


class Fig:
    def __init__(self, w, h, label):
        self.w, self.h, self.label, self.parts = w, h, label, []

    def add(self, s):
        self.parts.append(s)

    def text(self, x, y, s, cls="", anchor="start", size=None):
        style = f' style="font-size:{size}px"' if size else ""
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" text-anchor="{anchor}"{style}>{esc(s)}</text>')

    def legend(self, x, y, items, kind="line"):
        """items: [(colour key, label)]. Returns the x where the legend ends."""
        for key, label in items:
            if kind == "line":
                self.add(f'<line x1="{x}" y1="{y - 4}" x2="{x + 22}" y2="{y - 4}" class="ln s-{key}"/>')
                self.add(f'<circle cx="{x + 11}" cy="{y - 4}" r="4" class="dot f-{key}"/>')
                x += 28
            else:
                self.add(f'<rect x="{x}" y="{y - 10}" width="12" height="12" rx="2" class="f-{key}"/>')
                x += 18
            self.text(x, y, label, "t1")
            x += 7.0 * len(label) + 22
        return x

    def save(self, name):
        body = "\n".join(self.parts)
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" width="{self.w}" height="{self.h}" '
               f'class="pc" role="img" aria-label="{esc(self.label)}">\n<style>{STYLE}</style>\n{body}\n</svg>\n')
        os.makedirs(OUT, exist_ok=True)
        with open(os.path.join(OUT, name), "w") as f:
            f.write(svg)
        print("wrote", name)


class Panel:
    """A plot area with a hairline grid. x is either a list of categories or a linear range."""

    def __init__(self, fig, x0, y0, w, h, title, yticks, yfmt=str, log=False, cats=None, xrange=None, xticks=None,
                 xfmt=str, xlabel=None):
        self.fig, self.x0, self.y0, self.w, self.h, self.log, self.cats, self.xrange = fig, x0, y0, w, h, log, cats, xrange
        self.ylo, self.yhi = yticks[0], yticks[-1]
        fig.text(x0, y0 - 12, title, "ttl")
        for t in yticks:
            y = self.sy(t)
            fig.add(f'<line x1="{x0}" y1="{y:.1f}" x2="{x0 + w}" y2="{y:.1f}" class="grid"/>')
            fig.text(x0 - 8, y + 4, yfmt(t), "num", "end")
        if cats:
            for c in cats:
                fig.text(self.sx(c), y0 + h + 18, str(c), "num", "middle")
        else:
            for t in xticks:
                fig.text(self.sx(t), y0 + h + 18, xfmt(t), "num", "middle")
        if xlabel:
            fig.text(x0 + w / 2, y0 + h + 38, xlabel, "", "middle")

    def sx(self, v):
        if self.cats:
            i = self.cats.index(v)
            return self.x0 + self.w * (i + 0.5) / len(self.cats)
        lo, hi = self.xrange
        return self.x0 + self.w * (v - lo) / (hi - lo)

    def sy(self, v):
        if self.log:
            f = (math.log10(v) - math.log10(self.ylo)) / (math.log10(self.yhi) - math.log10(self.ylo))
        else:
            f = (v - self.ylo) / (self.yhi - self.ylo)
        return self.y0 + self.h * (1 - f)

    def line(self, pts, key, tip=lambda x, y: f"{x}: {y}"):
        d = " ".join(f"{'M' if i == 0 else 'L'}{self.sx(x):.1f},{self.sy(y):.1f}" for i, (x, y) in enumerate(pts))
        self.fig.add(f'<path d="{d}" class="ln s-{key}"/>')
        for x, y in pts:
            self.fig.add(f'<circle cx="{self.sx(x):.1f}" cy="{self.sy(y):.1f}" r="4" class="dot f-{key}"><title>{esc(tip(x, y))}</title></circle>')

    def ref(self, v, label, at=0.38, below=True):
        """Dashed reference line with its name and number, placed where no data runs."""
        y = self.sy(v)
        self.fig.add(f'<line x1="{self.x0}" y1="{y:.1f}" x2="{self.x0 + self.w}" y2="{y:.1f}" class="ref"/>')
        self.fig.text(self.x0 + self.w * at, y + (15 if below else -6), label, "", "middle")

    def note(self, x, y, s, anchor="start", dx=0, dy=0, cls="t1"):
        self.fig.text(self.sx(x) + dx, self.sy(y) + dy, s, cls, anchor)


def fmt_s(ms):
    return f"{ms / 1000:g} s"


def tip(unit, digits=2):
    return lambda x, y: f"{x} agents: {y:,.{digits}f} {unit}"


def pct_fmt(v):
    return f"{v:g}%"


def as_pct(pts):
    return [(x, y * 100) for x, y in pts]


G4_LEVELS = [1, 4, 8, 16, 32, 64]
V6E_LEVELS = [1, 2, 4, 8, 16]
AGENTS = "concurrent agents"


def fig1_session():
    """Prompt size at the first calls of one session (those the runs replayed), split into tokens already sent and new."""
    sid = "PyCQA__pyflakes-761#82"
    calls = {}
    for key in ("g4_on", "g4fp8_on", "g4_off"):
        for r in raw(key):
            if r["session"] == sid and r["prompt_tokens"]:
                calls[r["turn"]] = r["prompt_tokens"]
    turns = sorted(calls)
    assert turns == list(range(len(turns))), "gap in the observed calls"
    fig = Fig(760, 330, "Prompt tokens at the first 29 model calls of one coding-agent session")
    fig.legend(56, 22, [("on", "already sent in the previous call"), ("off", "new since the previous call")], kind="box")
    p = Panel(fig, 56, 58, 690, 215, "Prompt tokens per model call, first 29 calls of one session",
              [0, 5000, 10000, 15000, 20000, 25000], lambda v: f"{v // 1000}K" if v else "0",
              cats=[t + 1 for t in turns], xlabel="model call within the session")
    band = p.w / len(turns)
    bw = min(14, band - 6)
    for t in turns:
        total, prev = calls[t], calls.get(t - 1, 0)
        x = p.sx(t + 1) - bw / 2
        y_prev, y_tot, y0 = p.sy(prev), p.sy(total), p.sy(0)
        if prev:
            fig.add(f'<rect x="{x:.1f}" y="{y_prev:.1f}" width="{bw:.1f}" height="{y0 - y_prev:.1f}" class="f-on">'
                    f'<title>call {t + 1}: {prev:,} tokens already sent</title></rect>')
        top = max(2.0, (y_prev - y_tot) - (2 if prev else 0))
        fig.add(f'<path d="M{x:.1f},{y_tot + top:.1f} v{-(top - 2):.1f} q0,-2 2,-2 h{bw - 4:.1f} q2,0 2,2 v{top - 2:.1f} z" class="f-off">'
                f'<title>call {t + 1}: {total - prev:,} new tokens</title></path>')
    last = turns[-1]
    fig.text(p.sx(last + 1) + 2, p.sy(calls[last]) - 8, f"{calls[last]:,}", "t1 num", "end")
    fig.text(p.sx(1) - bw / 2, p.sy(calls[0]) - 8, f"{calls[0]:,}", "t1 num", "start")
    fig.save("fig1-session.svg")


def fig2_ttft_uncached():
    fig = Fig(760, 345, "First-token wait against uncached prompt tokens, cache on and off")
    fig.legend(56, 22, [("on", "cache on"), ("off", "cache off")], kind="box")
    panels = (("RTX PRO 6000 (G4): time to first token, ms", "g4_on", "g4_off", 56),
              ("TPU v6e (vLLM TorchTPU): time to first token, ms", "tt_on", "tt_off", 426))
    for title, k_on, k_off, x0 in panels:
        p = Panel(fig, x0, 62, 318, 220, title, [0, 500, 1000, 1500, 2000], lambda v: f"{v:,}",
                  xrange=(0, 32), xticks=[0, 8, 16, 24, 32], xfmt=lambda v: f"{v}K" if v else "0",
                  xlabel="prompt tokens not covered by the cache")
        off = measured(k_off, 1)
        a, b, r2 = fit([r["prompt_tokens"] / 1000 for r in off], [r["ttft"] * 1000 for r in off])
        x_end = min(32, (2000 - a) / b)
        fig.add(f'<line x1="{p.sx(0):.1f}" y1="{p.sy(max(a, 0)):.1f}" x2="{p.sx(x_end):.1f}" y2="{p.sy(a + b * x_end):.1f}" class="ref"/>')
        for key, rows in (("off", off), ("on", measured(k_on, 1))):
            for r in rows:
                unc = (r["prompt_tokens"] - (r["cached_tokens"] or 0)) / 1000
                fig.add(f'<circle cx="{p.sx(unc):.1f}" cy="{p.sy(min(r["ttft"] * 1000, 2000)):.1f}" r="3.2" class="pt f-{key}"/>')
        fig.text(p.x0 + p.w - 6, p.y0 + p.h - 30, f"{b:.0f} ms per 1,000 uncached tokens", "t1", "end")
        fig.text(p.x0 + p.w - 6, p.y0 + p.h - 13, f"cache-off fit, r² = {r2:.2f}", "", "end")
    fig.save("fig2-ttft-uncached.svg")


def three_panels(fig, levels, specs, top=62, h=200):
    """specs: [(title, yticks, yfmt, log)] -> three Panels side by side."""
    xs, w = (56, 300, 544), 196
    return [Panel(fig, x0, top, w, h, title, yticks, yfmt, log=log, cats=levels, xlabel=AGENTS)
            for x0, (title, yticks, yfmt, log) in zip(xs, specs)]


def fig3_ladder():
    fig = Fig(760, 330, "G4 load ladder with prefix caching on and off")
    fig.legend(56, 22, [("on", "cache on"), ("off", "cache off")])
    a, b, c = three_panels(fig, G4_LEVELS, [
        ("Model calls per second", [0, 1, 2, 3, 4, 5], str, False),
        ("P95 time to first token", [100, 1000, 10000, 100000], fmt_s, True),
        ("Time per output token (ms)", [0, 100, 200, 300, 400, 500], str, False)])
    for cache in ("off", "on"):
        a.line(series("g4", cache, "calls_per_s"), cache, tip("calls/s"))
        b.line(series("g4", cache, "ttft_p95_ms"), cache, tip("ms", 0))
        c.line(series("g4", cache, "tpot_p50_ms"), cache, tip("ms", 1))
    b.ref(SLO_TTFT_MS, "target: 2 s")
    a.note(32, 4.60, "4.60", "middle", dy=-10)
    a.note(1, 0.57, "0.57", "start", dx=8, dy=14)
    fig.save("fig3-ladder-g4.svg")


def fig4_cliff():
    fig = Fig(760, 310, "KV-cache use and share of the previous turn still cached on the G4")
    specs = (("KV-cache memory in use, peak", "kv_usage_max", 56), ("Previous turn still in the cache", "retention", 426))
    for title, field, x0 in specs:
        p = Panel(fig, x0, 42, 318, 200, title, [0, 25, 50, 75, 100], pct_fmt, cats=G4_LEVELS, xlabel=AGENTS)
        pts = as_pct(series("g4", "on", field))
        p.line(pts, "on", tip("%", 1))
        for x, y in pts:
            if x in (32, 64) or (field == "kv_usage_max" and x == 16):
                p.note(x, y, f"{y:.1f}%" if y < 99 or field == "retention" else f"{y:.0f}%", "end", dx=-9,
                       dy=(16 if (field == "retention" and x == 32) else -8))
    fig.save("fig4-cliff-g4.svg")


def fig5_per_call():
    """Split of calls at 16 agents on the v6e by how much of the previous prompt was still cached."""
    fig = Fig(760, 250, "Calls at 16 agents on a TPU v6e, split by how much of their previous prompt was still cached")
    fig.legend(170, 22, [("on", "kept 90% or more"), ("mid", "kept 50–90%"), ("off", "lost more than half")], kind="box")
    y = 52
    for label, key in (("vLLM TorchTPU", "tt_on"), ("vLLM JAX", "jaxfp8_on")):
        rs = [r for r in measured(key, 16) if r["prev_prompt_tokens"] and r["cached_tokens"] is not None]
        keep = [min(1.0, r["cached_tokens"] / r["prev_prompt_tokens"]) for r in rs]
        groups = [("on", [r for r, k in zip(rs, keep) if k >= 0.9]), ("mid", [r for r, k in zip(rs, keep) if 0.5 <= k < 0.9]),
                  ("off", [r for r, k in zip(rs, keep) if k < 0.5])]
        fig.text(160, y + 19, label, "t1", "end")
        x, width = 170, 570
        for cls, g in groups:
            share = len(g) / len(rs)
            w = width * share
            fig.add(f'<rect x="{x:.1f}" y="{y}" width="{max(w - 2, 1):.1f}" height="28" rx="4" class="f-{cls}">'
                    f'<title>{share * 100:.1f}% of calls</title></rect>')
            if w > 46:
                fig.text(x + 8, y + 19, f"{share * 100:.1f}%", "inbar")
            x += w
        med = [f"{st.median(r['ttft'] * 1000 for r in g):,.0f} ms" for _, g in groups]
        shares = [f"{len(g) / len(rs) * 100:.1f}%" for _, g in groups]
        p95 = pct([r["ttft"] * 1000 for r in rs], 95)
        fig.text(170, y + 48, f"share of calls: {shares[0]} · {shares[1]} · {shares[2]}", "num")
        fig.text(170, y + 66, f"median TTFT: {med[0]} · {med[1]} · {med[2]}", "num")
        fig.text(740, y + 48, f"P95 over all calls: {p95:,.0f} ms", "t1 num", "end")
        y += 96
    fig.save("fig5-per-call.svg")


def fig6_fp8():
    fig = Fig(760, 330, "G4 with a bf16 and an fp8 KV cache")
    fig.legend(56, 22, [("on", "bf16 cache (default)"), ("fp8", "fp8 cache")])
    a, b, c = three_panels(fig, G4_LEVELS, [
        ("KV-cache memory in use, peak", [0, 25, 50, 75, 100], pct_fmt, False),
        ("Model calls per second", [0, 2, 4, 6, 8, 10], str, False),
        ("P95 time to first token", [100, 1000, 10000, 100000], fmt_s, True)])
    for key, cls in (("g4", "on"), ("g4fp8", "fp8")):
        a.line(as_pct(series(key, "on", "kv_usage_max")), cls, tip("%", 1))
        b.line(series(key, "on", "calls_per_s"), cls, tip("calls/s"))
        c.line(series(key, "on", "ttft_p95_ms"), cls, tip("ms", 0))
    c.ref(SLO_TTFT_MS, "target: 2 s")
    b.note(64, 8.31, "8.31", "end", dx=-9, dy=-6)
    b.note(64, 1.11, "1.11", "end", dx=-9, dy=-8)
    a.note(64, 76.2, "76%", "end", dx=-9, dy=14)
    fig.save("fig6-fp8-g4.svg")


def fig7_v6e():
    fig = Fig(760, 330, "TPU v6e: two vLLM backends and two cache formats")
    fig.legend(56, 22, [("on", "vLLM JAX, bf16 cache (default)"), ("fp8", "vLLM TorchTPU, fp8 cache"), ("alt", "vLLM JAX, fp8 cache")])
    a, b, c = three_panels(fig, V6E_LEVELS, [
        ("Previous turn still in the cache", [0, 25, 50, 75, 100], pct_fmt, False),
        ("Model calls per second", [0, 1, 2, 3, 4, 5], str, False),
        ("P95 time to first token", [100, 1000, 10000], fmt_s, True)])
    for key, cls in (("jax", "on"), ("tt", "fp8"), ("jaxfp8", "alt")):
        a.line(as_pct(series(key, "on", "retention")), cls, tip("%", 1))
        b.line(series(key, "on", "calls_per_s"), cls, tip("calls/s"))
        c.line(series(key, "on", "ttft_p95_ms"), cls, tip("ms", 0))
    c.ref(SLO_TTFT_MS, "target: 2 s")
    b.note(16, 4.44, "4.44", "end", dx=-9, dy=-6)
    b.note(16, 3.74, "3.74", "middle", dy=19)
    b.note(16, 1.38, "1.38", "middle", dy=19)
    fig.save("fig7-v6e-backends.svg")


def fig8_27b():
    fig = Fig(760, 310, "Qwen3.8-27B on the G4 with prefix caching on and off")
    fig.legend(56, 22, [("on", "cache on"), ("off", "cache off")])
    a = Panel(fig, 56, 62, 318, 190, "Model calls per second", [0, 0.5, 1, 1.5, 2, 2.5], lambda v: f"{v:g}", cats=G4_LEVELS, xlabel=AGENTS)
    b = Panel(fig, 426, 62, 318, 190, "P95 time to first token", [100, 1000, 10000, 100000], fmt_s, log=True, cats=G4_LEVELS, xlabel=AGENTS)
    for cache in ("off", "on"):
        a.line(series("g4_27b", cache, "calls_per_s"), cache, tip("calls/s"))
        b.line(series("g4_27b", cache, "ttft_p95_ms"), cache, tip("ms", 0))
    b.ref(SLO_TTFT_MS, "target: 2 s")
    a.note(16, 2.13, "2.13", "middle", dy=-10)
    a.note(1, 0.21, "0.21", "start", dx=9, dy=13)
    fig.save("fig8-27b.svg")


def fig9_cost():
    rows = []
    for key, label in (("g4fp8", "G4 · Qwen3-8B · fp8 cache"), ("jaxfp8", "v6e · Qwen3-8B · vLLM JAX · fp8 cache"),
                       ("tt", "v6e · Qwen3-8B · vLLM TorchTPU · fp8 cache"), ("g4", "G4 · Qwen3-8B · bf16 cache"),
                       ("jax", "v6e · Qwen3-8B · vLLM JAX · bf16 cache"), ("g4_27b", "G4 · Qwen3.8-27B · bf16 cache")):
        ok = [(lv, m) for (c, lv), m in mean_rows(key).items() if c == "on" and m["ttft_p95_ms"] <= SLO_TTFT_MS]
        lv, m = max(ok, key=lambda x: x[1]["calls_per_s"])
        if key in ("tt", "jax"):   # P95 sits on the target at the top level: use the last comfortable one
            lv = lv // 2
            m = mean_rows(key)[("on", lv)]
        rows.append((label, lv, PRICE[key] / (m["calls_per_s"] * 3.6)))
    rows.sort(key=lambda r: r[2])
    fig = Fig(760, 60 + 40 * len(rows), "Cost per 1,000 model calls at the latency target, cache on")
    fig.text(300, 22, "US$ per 1,000 model calls at P95 TTFT ≤ 2 s, cache on", "ttl")
    x0, scale = 300, 400 / 0.6
    for i, (label, lv, cost) in enumerate(rows):
        y = 44 + 40 * i
        fig.text(x0 - 10, y + 11, label, "t1", "end")
        fig.text(x0 - 10, y + 27, f"{lv} agents", "", "end", 11)
        w = cost * scale
        fig.add(f'<path d="M{x0},{y} h{w - 4:.1f} q4,0 4,4 v10 q0,4 -4,4 h{-(w - 4):.1f} z" class="f-on"><title>{label}: ${cost:.2f}</title></path>')
        fig.text(x0 + w + 8, y + 13, f"${cost:.2f}", "t1 num")
    fig.save("fig9-cost.svg")


def fig10_hit_rate():
    fig = Fig(760, 300, "Share of prompt tokens served from the cache, as reported by the server")
    p = Panel(fig, 56, 42, 690, 195, "Prompt tokens served from the cache, read from the server's cached_tokens (G4, default cache)",
              [0, 25, 50, 75, 100], pct_fmt, cats=G4_LEVELS, xlabel=AGENTS)
    p.ref(93.75, "a rank-based report prints 15/16 = 93.75% at every load", at=0.42)
    pts = as_pct(series("g4", "on", "hit_rate"))
    p.line(pts, "on", tip("%", 1))
    p.note(64, pts[-1][1], f"{pts[-1][1]:.1f}%", "start", dx=10, dy=4)
    fig.save("fig10-hit-rate.svg")


if __name__ == "__main__":
    for f in (fig1_session, fig2_ttft_uncached, fig3_ladder, fig4_cliff, fig5_per_call, fig6_fp8, fig7_v6e, fig8_27b,
              fig9_cost, fig10_hit_rate):
        f()

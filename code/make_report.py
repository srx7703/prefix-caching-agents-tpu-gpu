#!/usr/bin/env python3
"""Build a self-contained, script-free HTML results page from bench_v2 result files.

  python make_report.py out.html results/*.json --price G4=4.50 --slo-ttft 2 \
      --finding "one plain-language finding" --last A100-80GB

One section per (chip, engine, model): four small charts (throughput, TTFT P95, cache
retention, KV occupancy) against the number of concurrent agents, cache on vs off,
plus the full table. Models measured on more than one chip also get a side-by-side
section (cache on). Numbers are the mean over repetitions. Charts are plain inline
SVG, so the page shows the same in any viewer, with or without JavaScript.
"""
import argparse, html, json, math, statistics, time
from collections import defaultdict

METRICS = ["calls_per_s", "prompt_tok_per_s", "output_tok_per_s", "ttft_p50_ms", "ttft_p95_ms", "ttft_p99_ms", "tpot_p50_ms",
           "tpot_p95_ms", "e2e_p50_ms", "e2e_p95_ms", "hit_rate", "retention", "evicted_share", "kv_usage_max", "errors"]
COLORS = ["var(--s1)", "var(--s2)", "var(--s3)"]
esc = html.escape


def aggregate(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["hw"], r["engine"], r["model"].split("/")[-1], r["cache"], r["level"])].append(r)
    configs = defaultdict(lambda: {"on": [], "off": []})
    for (hw, engine, model, cache, level), rs in sorted(groups.items()):
        point = {"level": level, "reps": len(rs)}
        for k in METRICS:
            vals = [r[k] for r in rs if r.get(k) is not None]
            point[k] = statistics.mean(vals) if vals else None
            point[k + "_sd"] = statistics.stdev(vals) if len(vals) > 1 else None
        configs[(hw, engine, model)][cache].append(point)
    return configs


def capacity(points, slo_ms):
    """Highest load (by throughput) that still meets the latency target with no errors."""
    ok = [p for p in points if p["ttft_p95_ms"] is not None and p["ttft_p95_ms"] <= slo_ms and not p["errors"]]
    return max(ok, key=lambda p: p["calls_per_s"]) if ok else None


# ---------------------------------------------------------------- formatting

def num(v, d=None):
    if v is None:
        return "–"
    if abs(v) >= 1000:
        return f"{v:,.0f}"
    if d is None:
        d = 0 if abs(v) >= 100 else 1 if abs(v) >= 10 else 2
    return f"{v:.{d}f}"


def ms(v):
    if v is None:
        return "–"
    return (f"{v / 1000:.0f} 秒" if v >= 10000 else f"{v / 1000:.1f} 秒") if v >= 1000 else f"{v:.0f} 毫秒"


def pct(v, d=0):
    return "–" if v is None else f"{v * 100:.{d}f}%"


def nice_ticks(top):
    raw = top / 4
    mag = 10 ** math.floor(math.log10(raw))
    n = raw / mag
    step = (1 if n <= 1 else 2 if n <= 2 else 5 if n <= 5 else 10) * mag
    out, v = [], 0.0
    while v <= top * 1.001 + step * 0.5 and len(out) < 7:
        out.append(round(v, 10))
        v += step
    return out


def axis_num(v, ticks):
    if all(float(t).is_integer() for t in ticks):
        return f"{v / 1000:.0f}K" if v >= 10000 else f"{v:,.0f}"
    return f"{v:.1f}" if all(float(round(t * 10, 6)).is_integer() for t in ticks) else f"{v:.2f}"


# ---------------------------------------------------------------- charts

def chart(series, key, title, sub, tip, log=False, top=None, tick=None, ref=None, ref_label=""):
    """One card: title, subtitle, and an inline SVG line chart (x = concurrent agents on a log2 scale)."""
    series = [s for s in series if any(p[key] is not None for p in s["pts"])]
    head = f'<div class="card"><h3>{esc(title)}</h3><p>{esc(sub)}</p>'
    if not series:
        return head + '<p class="empty">还没有数据</p></div>'
    W, H, L, R, T, B = 420, 230, 46, 66, 10, 30
    levels = sorted({p["level"] for s in series for p in s["pts"]})
    x0, x1 = math.log2(levels[0]), math.log2(levels[-1])

    def X(lv):
        return L + (0.5 if x1 == x0 else (math.log2(lv) - x0) / (x1 - x0)) * (W - L - R)

    vals = [p[key] for s in series for p in s["pts"] if p[key] is not None]
    if log:
        span = vals + ([ref * 1.01] if ref is not None else [])
        lo = 10 ** math.floor(math.log10(max(1, min(span))))
        hi = 10 ** math.ceil(math.log10(max(max(span), lo * 10)))
        ticks, v = [], lo
        while v <= hi * 1.001:
            ticks.append(v)
            v *= 10

        def Y(v):
            return H - B - (math.log10(max(v, lo)) - math.log10(lo)) / (math.log10(hi) - math.log10(lo)) * (H - T - B)
    else:
        ticks = [t * top for t in (0, 0.25, 0.5, 0.75, 1)] if top is not None else nice_ticks(max(vals) * 1.08)
        hi = ticks[-1]

        def Y(v):
            return H - B - v / hi * (H - T - B)

    o = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{esc(title)}">']
    for i, t in enumerate(ticks):
        o.append(f'<line x1="{L}" x2="{W - R}" y1="{Y(t):.1f}" y2="{Y(t):.1f}" class="{"axis" if i == 0 else "grid"}"/>')
        o.append(f'<text x="{L - 6}" y="{Y(t) + 3.5:.1f}" text-anchor="end">{esc(tick(t) if tick else axis_num(t, ticks))}</text>')
    for lv in levels:
        o.append(f'<text x="{X(lv):.1f}" y="{H - B + 15}" text-anchor="middle">{lv}</text>')
    o.append(f'<text x="{(L + W - R) / 2:.1f}" y="{H - 2}" text-anchor="middle">同时在跑的 agent 数</text>')
    if ref is not None:
        o.append(f'<line x1="{L}" x2="{W - R}" y1="{Y(ref):.1f}" y2="{Y(ref):.1f}" class="ref"/>')
        o.append(f'<text x="{L + 4}" y="{Y(ref) - 5:.1f}" class="end">{esc(ref_label)}</text>')
    ends = []
    for s in series:
        pts = [p for p in s["pts"] if p[key] is not None]
        d = " ".join(f'{"L" if i else "M"}{X(p["level"]):.1f} {Y(p[key]):.1f}' for i, p in enumerate(pts))
        o.append(f'<path d="{d}" fill="none" style="stroke:{s["color"]}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>')
        for p in pts:   # the marker's <title> is a native hover tooltip; every value is also in the table below
            sd = p.get(key + "_sd")
            label = f'{p["level"]} 个 agent · {s["name"]}：{tip(p[key])}' + (f'（±{tip(sd)}，{p["reps"]} 次）' if sd is not None else "")
            o.append(f'<circle cx="{X(p["level"]):.1f}" cy="{Y(p[key]):.1f}" r="4" style="fill:{s["color"]}" class="dot"><title>{esc(label)}</title></circle>')
        ends.append([Y(pts[-1][key]), X(pts[-1]["level"]), s["name"]])
    if len(series) > 1:   # direct labels at the line ends, kept apart where the lines converge
        ends.sort()
        for i in range(1, len(ends)):
            if ends[i][0] - ends[i - 1][0] < 13:
                ends[i][0] = ends[i - 1][0] + 13
        for y, x, name in ends:
            o.append(f'<text x="{x + 9:.1f}" y="{y + 4:.1f}" class="end">{esc(name)}</text>')
    o.append("</svg>")
    return head + "".join(o) + "</div>"


def legend(series):
    return '<div class="legend">' + "".join(f'<span><i style="background:{s["color"]}"></i>{esc(s["name"])}</span>' for s in series) + "</div>"


def tile(label, value, detail):
    return f'<div class="tile"><div class="label">{esc(label)}</div><div class="value">{esc(value)}</div><div class="detail">{esc(detail)}</div></div>'


def table(cfg):
    heads = ["缓存", "agent 数", "重复", "调用/秒", "提示词 token/秒", "首 token P50", "首 token P95", "每 token P50", "端到端 P95", "命中率", "保留率", "KV 峰值", "出错"]
    o = ['<div class="tablewrap"><table><tr>' + "".join(f"<th>{h}</th>" for h in heads) + "</tr>"]
    for key, name in (("on", "开缓存"), ("off", "关缓存")):
        for p in cfg[key]:
            sd = p["calls_per_s_sd"]
            cells = [name, p["level"], p["reps"], num(p["calls_per_s"]) + (f" ± {num(sd)}" if sd is not None else ""), num(p["prompt_tok_per_s"]),
                     ms(p["ttft_p50_ms"]), ms(p["ttft_p95_ms"]), "–" if p["tpot_p50_ms"] is None else f'{p["tpot_p50_ms"]:.1f} 毫秒', ms(p["e2e_p95_ms"]),
                     pct(p["hit_rate"], 1), pct(p["retention"], 1), pct(p["kv_usage_max"]), num(p["errors"], 0)]
            o.append("<tr>" + "".join(f"<td>{esc(str(c))}</td>" for c in cells) + "</tr>")
    return "".join(o) + "</table></div>"


# ---------------------------------------------------------------- sections

def compare(model, cfgs, slo):
    """Same model on several chips, cache on: one line per chip (at most three, the palette's all-pairs limit)."""
    cfgs = cfgs[:3]
    hw_count = defaultdict(int)
    for c in cfgs:
        hw_count[c["hw"]] += 1
    series = [{"name": c["hw"] + (" " + c["engine"] if hw_count[c["hw"]] > 1 else ""), "color": COLORS[i], "pts": c["on"]} for i, c in enumerate(cfgs)]
    return (f"<h2>{esc(model)}：几种芯片放在一起（都开缓存）</h2>" + legend(series) + '<div class="charts">'
            + chart(series, "calls_per_s", "吞吐", "每秒完成的模型调用数，越高越好", lambda v: num(v) + " 次/秒")
            + chart(series, "ttft_p95_ms", "首 token 延迟 P95", "对数刻度，越低越好", ms, log=True, tick=ms, ref=slo, ref_label="达标线")
            + chart(series, "tpot_p50_ms", "每个输出 token 的时间", "中位数，单位毫秒，越低越好", lambda v: f"{v:.1f} 毫秒")
            + chart(series, "retention", "上一轮上下文的保留率", "掉下来说明缓存被挤掉", lambda v: pct(v, 1), top=1, tick=pct)
            + "</div>")


def section(cfg, slo):
    on, off, has_off = cfg["cap"]["on"], cfg["cap"]["off"], bool(cfg["off"])
    tiles = [tile("延迟达标时最多带多少 agent",
                  (f'{on["level"] if on else 0} 对 {off["level"] if off else 0}' if has_off else str(on["level"] if on else 0)),
                  ("开缓存 对 关缓存" if has_off else "开缓存；关缓存还没测") + f"，首 token P95 ≤ {slo / 1000:g} 秒")]
    if on:
        detail = "关缓存还没测" if not has_off else (f'关缓存 {num(off["calls_per_s"])} 次/秒，相差 {on["calls_per_s"] / off["calls_per_s"]:.1f} 倍' if off else "关缓存没有一档达标")
        tiles.append(tile("达标点的吞吐", num(on["calls_per_s"]) + " 次/秒", detail))
    hits = [p["hit_rate"] for p in cfg["on"] if p["hit_rate"] is not None]
    if hits:
        tiles.append(tile("缓存命中率", f"{pct(hits[0])} – {pct(max(hits))}", "缓存没被挤掉时，提示词里不用重算的比例"))
    if on and cfg["price"]:
        cost = lambda p: cfg["price"] / (p["calls_per_s"] * 3600) * 1000
        tiles.append(tile("每千次模型调用的成本", f"${cost(on):.3f}", (f"关缓存 ${cost(off):.3f}，" if off else "") + f'按 ${cfg["price"]:g}/小时、达标点吞吐算'))
    both = [{"name": "开缓存", "color": COLORS[0], "pts": cfg["on"]}, {"name": "关缓存", "color": COLORS[1], "pts": cfg["off"]}]
    return (f'<h2>{esc(cfg["model"])} · {esc(cfg["hw"])} · {esc(cfg["engine"])}</h2><div class="tiles">' + "".join(tiles) + "</div>"
            + legend([s for s in both if s["pts"]]) + '<div class="charts">'
            + chart(both, "calls_per_s", "吞吐", "每秒完成的模型调用数，越高越好", lambda v: num(v) + " 次/秒")
            + chart(both, "ttft_p95_ms", "首 token 延迟 P95", "对数刻度，越低越好", ms, log=True, tick=ms, ref=slo, ref_label="达标线")
            + chart(both[:1], "retention", "上一轮上下文的保留率", "只画开缓存；掉下来说明缓存被挤掉", lambda v: pct(v, 1), top=1, tick=pct)
            + chart(both, "kv_usage_max", "KV 缓存占用峰值", "正在处理的请求占了多少缓存空间", pct, top=1, tick=pct)
            + "</div><details><summary>看完整数据表</summary>" + table(cfg) + "</details>")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("files", nargs="+")
    ap.add_argument("--price", action="append", default=[], help="CHIP=dollars per hour")
    ap.add_argument("--slo-ttft", type=float, default=2.0, help="seconds")
    ap.add_argument("--title", default="A 档结果：完整 agent 会话上的前缀缓存")
    ap.add_argument("--note", default="")
    ap.add_argument("--finding", action="append", default=[], help="one plain-language finding for the list at the top, repeatable")
    ap.add_argument("--last", action="append", default=[], help="chip label to show last (reference runs), repeatable")
    a = ap.parse_args()
    rows = [r for f in a.files for r in json.load(open(f))]
    price = {k: float(v) for k, v in (p.split("=") for p in a.price)}
    slo = a.slo_ttft * 1e3
    data = []
    for (hw, engine, model), s in sorted(aggregate(rows).items(), key=lambda kv: (kv[0][0] in a.last, kv[0])):   # reference chips go last
        data.append({"hw": hw, "engine": engine, "model": model, "on": s["on"], "off": s["off"], "price": price.get(hw),
                     "cap": {c: capacity(s[c], slo) for c in ("on", "off")}})
    body = []
    if a.note:
        body.append(f'<div class="note">{esc(a.note)}</div>')
    if a.finding:
        body.append('<h2>先说结论</h2><ul class="findings">' + "".join(f"<li>{esc(t)}</li>" for t in a.finding) + "</ul>")
    by_model = defaultdict(list)
    for c in data:
        if c["on"]:
            by_model[c["model"]].append(c)
    for model, cfgs in by_model.items():
        if len(cfgs) > 1:
            body.append(compare(model, cfgs, slo))
    body += [section(c, slo) for c in data]
    page = (TEMPLATE.replace("__TITLE__", esc(a.title)).replace("__STAMP__", time.strftime("%Y-%m-%d %H:%M"))
            .replace("__SLO__", f"{a.slo_ttft:g}").replace("__BODY__", "\n".join(body)))
    open(a.out, "w").write(page)
    print("wrote", a.out, "configs:", len(data), "rows:", len(rows))


TEMPLATE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
  :root {
    color-scheme: light;
    --page: #f9f9f7; --surface: #fcfcfb; --ink: #0b0b0b; --ink2: #52514e; --muted: #898781;
    --grid: #e1e0d9; --axis: #c3c2b7; --border: rgba(11,11,11,0.10);
    --s1: #2a78d6; --s2: #eb6834; --s3: #1baf7a; --warnbg: #fff6dd;
  }
  @media (prefers-color-scheme: dark) {
    :root:not([data-theme="light"]) {
      color-scheme: dark;
      --page: #0d0d0d; --surface: #1a1a19; --ink: #f0efec; --ink2: #c3c2b7; --muted: #898781;
      --grid: #2c2c2a; --axis: #383835; --border: rgba(255,255,255,0.10);
      --s1: #3987e5; --s2: #d95926; --s3: #199e70; --warnbg: #2a2413;
    }
  }
  :root[data-theme="dark"] {
    color-scheme: dark;
    --page: #0d0d0d; --surface: #1a1a19; --ink: #f0efec; --ink2: #c3c2b7; --muted: #898781;
    --grid: #2c2c2a; --axis: #383835; --border: rgba(255,255,255,0.10);
    --s1: #3987e5; --s2: #d95926; --s3: #199e70; --warnbg: #2a2413;
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--page); color: var(--ink); font: 15px/1.6 system-ui, -apple-system, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif; }
  main { max-width: 1040px; margin: 0 auto; padding: 28px 16px 64px; }
  h1 { font-size: 24px; margin: 0 0 4px; }
  h2 { font-size: 18px; margin: 36px 0 4px; }
  .sub { color: var(--ink2); margin: 0 0 4px; }
  .note { background: var(--warnbg); border-radius: 8px; padding: 10px 14px; margin: 14px 0; }
  .findings { margin: 6px 0 0; padding-left: 20px; }
  .findings li { margin: 6px 0; }
  .tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 210px), 1fr)); gap: 12px; margin: 16px 0 8px; }
  .tile { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; }
  .tile .label { color: var(--ink2); font-size: 13px; }
  .tile .value { font-size: 26px; font-weight: 600; line-height: 1.25; }
  .tile .detail { color: var(--ink2); font-size: 13px; }
  .legend { display: flex; flex-wrap: wrap; gap: 6px 18px; color: var(--ink2); font-size: 13px; margin: 10px 0 2px; }
  .legend i { display: inline-block; width: 18px; height: 2px; vertical-align: middle; margin-right: 6px; border-radius: 1px; }
  .charts { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 340px), 1fr)); gap: 12px; }
  .card { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 12px 12px 6px; }
  .card h3 { font-size: 14px; margin: 0; font-weight: 600; }
  .card p { margin: 0 0 4px; color: var(--ink2); font-size: 12.5px; }
  .card .empty { padding: 60px 0; text-align: center; }
  svg { display: block; width: 100%; height: auto; overflow: visible; }
  svg text { fill: var(--muted); font-size: 11px; font-variant-numeric: tabular-nums; }
  svg text.end { fill: var(--ink2); font-size: 11.5px; }
  svg .grid { stroke: var(--grid); stroke-width: 1; }
  svg .axis { stroke: var(--axis); stroke-width: 1; }
  svg .ref { stroke: var(--muted); stroke-width: 1; }
  svg .dot { stroke: var(--surface); stroke-width: 2; }
  details { margin: 10px 0 0; }
  summary { cursor: pointer; color: var(--ink2); font-size: 13.5px; }
  .tablewrap { overflow-x: auto; }
  table { border-collapse: collapse; width: 100%; font-size: 13px; margin-top: 8px; font-variant-numeric: tabular-nums; }
  th, td { text-align: right; padding: 5px 8px; border-bottom: 1px solid var(--grid); white-space: nowrap; }
  th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) { text-align: left; }
  th { color: var(--ink2); font-weight: 600; }
  .foot { color: var(--ink2); font-size: 13px; margin-top: 28px; }
</style>
</head>
<body>
<main>
<h1>__TITLE__</h1>
<p class="sub">生成时间 __STAMP__ · 每个点是多次重复的平均值</p>
__BODY__
<p class="foot">读图方法：横轴是同时在跑的 agent 数。每个 agent 回放一段真实的多轮编程会话，等上一轮回复后才发下一轮。"保留率"指这一轮请求里，上一轮的提示词还有多少留在缓存里可以直接复用；掉下来说明缓存装不下、被挤掉了。延迟达标线取首 token 延迟 P95 不超过 __SLO__ 秒。把鼠标停在图上的圆点上可以看到具体数值，所有数值也都在每节下面的数据表里。</p>
</main>
</body>
</html>
"""

if __name__ == "__main__":
    main()

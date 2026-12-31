#!/usr/bin/env python3
"""Builds a self-contained HTML page from post.md (figures inlined as SVG).

    python make_figures.py && python build.py

Needs pandoc on the PATH. Output: prefix-caching-agents-tpu-gpu.html
"""
import html
import os
import re
import subprocess

from make_figures import STYLE

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "prefix-caching-agents-tpu-gpu.html")
CANONICAL = "https://srx7703.github.io/posts/prefix-caching-coding-agents/"

CSS = """
:root{--bg:#ffffff;--fg:#191919;--muted:#666666;--line:#e6e6e6;--soft:#f6f7f8;--link:#1b64be;--code:#f3f4f6}
@media (prefers-color-scheme: dark){:root{--bg:#191919;--fg:#efefef;--muted:#9c9c9c;--line:#353535;--soft:#222325;--link:#84b9f3;--code:#242528}}
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%}
body{margin:0;background:var(--bg);color:var(--fg);font:17px/1.7 -apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif}
main{max-width:800px;margin:0 auto;padding:56px 20px 96px}
.kicker{font-size:13px;letter-spacing:.08em;text-transform:uppercase;color:var(--muted);margin:0 0 14px}
.kicker a{color:inherit;text-transform:none;letter-spacing:0}
h1{font-size:38px;line-height:1.18;margin:0 0 16px;letter-spacing:-.01em;text-wrap:balance}
.deck{font-size:20px;line-height:1.5;color:var(--muted);margin:0 0 22px}
.byline{font-size:15px;color:var(--muted);margin:0 0 6px}
.repo{font-size:15px;color:var(--muted);margin:0 0 30px}
h2{font-size:26px;line-height:1.25;margin:60px 0 14px;padding-top:8px;letter-spacing:-.005em;text-wrap:balance}
p{margin:0 0 18px}
a{color:var(--link);text-decoration:none}
a:hover{text-decoration:underline}
ul,ol{margin:0 0 18px;padding-left:24px}
li{margin:0 0 8px}
strong{font-weight:650}
.summary{background:var(--soft);border:1px solid var(--line);border-radius:10px;padding:22px 26px 10px;margin:0 0 30px}
.summary p{margin-bottom:10px}
.summary li{margin-bottom:10px}
nav.toc{border-top:1px solid var(--line);border-bottom:1px solid var(--line);padding:16px 0;margin:0 0 8px;font-size:15px;line-height:1.9;color:var(--muted)}
nav.toc b{color:var(--fg);font-weight:650;margin-right:6px}
nav.toc a{white-space:nowrap}
figure{margin:30px 0 30px}
figure svg{display:block;width:100%;height:auto}
figure .scroll{overflow-x:auto}
figure .scroll svg{min-width:640px}
.swipe{display:none;font-size:12.5px;color:var(--muted);margin:6px 0 0}
@media (max-width:700px){.swipe{display:block}}
figcaption{font-size:14.5px;line-height:1.55;color:var(--muted);margin-top:10px}
figcaption strong{color:var(--fg)}
.tw{overflow-x:auto;margin:22px 0 10px}
table{border-collapse:collapse;width:100%;font-size:14px;line-height:1.45;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:8px 12px 8px 0;border-bottom:1px solid var(--line);vertical-align:top}
th{font-weight:650;border-bottom:1.5px solid var(--fg)}
td:first-child,th:first-child,td.nw{white-space:nowrap}
.tw + p > em:only-child{font-size:14.5px;color:var(--muted);font-style:normal}
pre{background:var(--code);border-radius:8px;padding:14px 16px;overflow-x:auto;font-size:13.5px;line-height:1.55;margin:0 0 20px}
code{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:.88em}
p code,li code,td code,figcaption code{background:var(--code);border-radius:4px;padding:1px 5px}
pre code{font-size:inherit;background:none;padding:0}
blockquote{margin:0 0 20px;padding:12px 18px;border-left:3px solid var(--fg);background:var(--soft);border-radius:0 8px 8px 0}
blockquote p{margin:0}
.src{font-size:14.5px;color:var(--muted)}
.src em{font-style:normal}
#references + ol{font-size:15px;line-height:1.6;overflow-wrap:anywhere}
#references + ol li{margin-bottom:10px}
@media (max-width:600px){body{font-size:16px}h1{font-size:30px}h2{font-size:22px}.deck{font-size:18px}}
@media print{main{max-width:none;padding:0}figure,table,pre{break-inside:avoid}}
"""


def pandoc(md):
    return subprocess.run(["pandoc", "-f", "gfm", "-t", "html5", "--no-highlight", "--wrap=none"],
                          input=md, capture_output=True, text=True, check=True).stdout


def inline_svg(match):
    name, alt = match.group(1), html.unescape(match.group(2))
    svg = open(os.path.join(HERE, "figures", name)).read()
    svg = re.sub(r"<style>.*?</style>\n?", "", svg, flags=re.S)
    svg = re.sub(r'aria-label="[^"]*"', f'aria-label="{html.escape(alt, quote=True)}"', svg, count=1)
    svg = re.sub(r'(<svg[^>]*?) width="\d+" height="\d+"', r"\1", svg, count=1)
    return f'<div class="scroll">{svg.strip()}</div><p class="swipe">Swipe sideways to see the whole figure.</p>'


def main():
    md = open(os.path.join(HERE, "post.md")).read()
    lines = md.split("\n")
    title = lines[0].lstrip("# ").strip()
    blocks = [b for b in md.split("\n\n")]
    deck = blocks[1].strip().strip("*")
    byline = blocks[2].strip()
    repo = blocks[3].strip()
    body_md = "\n\n".join(blocks[4:])

    body = pandoc(body_md)
    # summary box
    body = re.sub(r"<p><strong>Summary\.</strong></p>\s*(<ul>.*?</ul>)",
                  r'<div class="summary"><p><strong>Summary</strong></p>\1</div>\n<!--TOC-->', body, count=1, flags=re.S)
    # figures inline, tables scrollable, links in new tabs, source lines
    body = re.sub(r'<img src="figures/([^"]+)"\s+alt="([^"]*)"\s*/?>', inline_svg, body)
    body = re.sub(r"<td>([^<]{1,30})</td>", r'<td class="nw">\1</td>', body)   # short cells stay on one line
    body = re.sub(r"<table>.*?</table>", lambda m: f'<div class="tw">{m.group(0)}</div>', body, flags=re.S)
    body = re.sub(r'<a\s+href="http', '<a target="_blank" rel="noopener" href="http', body)
    body = re.sub(r"<p><em>(Source: .*?)</em></p>", r'<p class="src">\1</p>', body, flags=re.S)
    # contents line from the h2 headings
    heads = re.findall(r'<h2 id="([^"]+)">(.*?)</h2>', body)
    short = []
    for hid, text in heads:
        text = re.sub(r"<[^>]+>", "", text)
        short.append((hid, text))
    toc = '<nav class="toc"><b>Contents</b> ' + " · ".join(f'<a href="#{hid}">{html.escape(html.unescape(t))}</a>' for hid, t in short) + "</nav>"
    body = body.replace("<!--TOC-->", toc)

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<meta name="description" content="{html.escape(deck)}">
<meta name="author" content="Song Ruoxuan">
<link rel="canonical" href="{CANONICAL}">
<meta property="og:type" content="article">
<meta property="og:title" content="{html.escape(title)}">
<meta property="og:description" content="{html.escape(deck)}">
<meta property="og:url" content="{CANONICAL}">
<link rel="icon" href="/favicon.svg" type="image/svg+xml">
<style>{CSS}</style>
<style>{STYLE}</style>
</head>
<body>
<main>
<article>
<p class="kicker"><a href="/">srx7703.github.io</a> · Research · LLM serving</p>
<h1>{html.escape(title)}</h1>
<p class="deck">{html.escape(deck)}</p>
<p class="byline">{pandoc(byline).replace("<p>", "").replace("</p>", "").strip()}</p>
<p class="repo">{pandoc(repo).replace("<p>", "").replace("</p>", "").strip()}</p>
{body}
</article>
</main>
</body>
</html>
"""
    with open(OUT, "w") as f:
        f.write(page)
    words = len(re.sub(r"<[^>]+>", " ", body).split())
    print(f"wrote {os.path.basename(OUT)}: {len(page) / 1024:.0f} KB, about {words:,} words, "
          f"{body.count('<figure>')} figures, {body.count('<table>')} tables, {len(heads)} sections")


if __name__ == "__main__":
    main()

"""Static pages for search engines and AI crawlers, next to the site and without touching how it looks.

Reads the data of the built site (docs/benchmarks.html, the "payload" JSON) and writes:
  docs/methods/index.html, docs/methods/<method>.html     one page per paper: scores on every test set, speed, weights
  docs/datasets/index.html, docs/datasets/<set>.html      one page per test set: what it is, the top of its table
  docs/leaderboard/index.html, docs/leaderboard/<set>.html  the full tables as plain HTML, and short dated answers
  docs/leaderboard.md, docs/llms.txt, docs/sitemap.xml
and adds invisible head tags (Open Graph, canonical, JSON-LD) to the four pages of the site. Nothing visible on those
pages changes and they do not link to the new ones; search engines find them through sitemap.xml.
03.12 (Bing site scan): descriptions are kept to 155 characters, the test-set collages get alt text, and the four
pages move their shared payload (~0.94 MB), large scripts and the main style sheet into docs/assets/<kind>.<sha1>.js|css
(loaded synchronously at the same place, so nothing runs in a different order): each page drops from 1.6 MB to
about 0.4 MB and the browser fetches the shared parts once for the whole site. Run it last, after build_site.py.

    python tools/seo_pages.py        # after tools/build_site.py
"""
import datetime
import hashlib
import html
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
SITE = "https://deblurring.io/"
CODE = "https://github.com/illaitar/deblurring-is-solved"
HF = "https://huggingface.co/Illaitar/dbis"
HFF = "https://huggingface.co/Illaitar/dbisf"   # 08.12: the dbisf files
# 04.12: Search Console asks every Dataset for "license". Our scores live in the repository under its MIT LICENSE; a test
# set gets the Creative Commons URL only when its own terms are CC BY 4.0 (no URL is invented for sets that state none)
DATA_LICENSE = CODE + "/blob/main/LICENSE"
CC_BY_4 = "https://creativecommons.org/licenses/by/4.0/"
PIP = 'pip install "deblurring-is-solved @ git+https://github.com/illaitar/deblurring-is-solved"'
AUTHORS = ["Nikita Alutis", "Egor Chistov"]
TODAY = datetime.date.today().isoformat()
INDEXNOW_KEY = "51e2b443db6c4f2dfaab99b670e7103c"  # 03.12: public by design (IndexNow: Bing, Yandex, Seznam, Naver); served as docs/<key>.txt

def _read_payload():
    """The payload of the built site: inline in benchmarks.html (fresh build) or in assets/payload.*.js (a page that
    this script already processed)."""
    s = (DOCS / "benchmarks.html").read_text(encoding="utf-8")
    m = re.search(r'<script id="payload" type="application/json">(.*?)</script>', s, re.S)
    if m:
        return json.loads(m.group(1))
    m = re.search(r'<script src="assets/(payload\.[0-9a-f]+\.js)"></script>', s)
    js = (DOCS / "assets" / m.group(1)).read_text(encoding="utf-8")
    return json.loads(js[len("window.__DBIS_PAYLOAD="):].rstrip().rstrip(";"))


def clamp(t, n=155):
    """A meta description of at most n characters (Bing flags > 160): whole sentences when they fit, else whole words."""
    if len(t) <= n:
        return t
    cut = t[:n]
    k = cut.rfind(". ")
    if k >= 80:
        return cut[:k + 1]
    return cut[:cut.rfind(" ", 0, n - 1)].rstrip(",;:") + "\u2026"


D = _read_payload()
SETS, LBL, ROWS = D["sets"], D["setLabel"], D["rows"]
PAPERS = json.loads((ROOT / "tools" / "seo_papers.json").read_text(encoding="utf-8")) if (ROOT / "tools" / "seo_papers.json").exists() else {}
E = html.escape


def unit(r):
    """The paper a row belongs to: "X + DCPT" rows to DCPT, checkpoints trained by the UniMotionDeblur authors to them."""
    for t in ("DCPT", "ID-Blau", "ORNet"):
        if " + " + t in r["name"]:
            return t
    if "(UniMotionDeblur)" in (r.get("train") or ""):
        return "UniDeblur"
    if r["name"] == "SelfHVD":
        return "SelfHVD"
    return r["base"]


def slug(s):
    s = s.lower().replace("++", "-plus-plus").replace("+", "-plus")
    return re.sub(r"[^a-z0-9]+", "-", s).strip("-")


def ok(r, d):
    c = r["s"].get(d)
    return c if c and c.get("ok") and c.get("psnr") is not None else None


def f(x, nd):
    return "–" if x is None else f"{x:.{nd}f}"


def ms(x):
    if x is None:
        return "–"
    return f"{x / 1000:.1f} s" if x >= 1000 else (f"{x:.1f} ms" if x < 100 else f"{x:.0f} ms")


for r in ROWS:
    r["unit"] = unit(r)
UNITS = {}
for r in ROWS:
    UNITS.setdefault(r["unit"], []).append(r)
USLUG = {u: slug(u) for u in UNITS}
SSLUG = {d: slug(LBL[d]) for d in SETS}
NBASE = len({r["base"] for r in ROWS})

# method ranks per set: the best row of each paper, ordered by PSNR
RANK, NMETH = {}, {}
for d in SETS:
    best = {}
    for r in sorted([r for r in ROWS if ok(r, d)], key=lambda r: -ok(r, d)["psnr"]):
        best.setdefault(r["unit"], r)
    NMETH[d] = len(best)
    for i, (u, r) in enumerate(best.items()):
        RANK[(u, d)] = (i + 1, r)


def dbis_models(rs):
    out, seen = [], set()
    for r in rs:
        for m in (D["dbis"].get(r["key"]) or {}).get("models", []):
            if m.get("url") and m["name"] not in seen:
                seen.add(m["name"])
                out.append((r, m))
    return out


CSS = """
:root { color-scheme: light; --paper: #ffffff; --paper-2: #f5f6f8; --ink: #0d0e11; --ink-72: #4a4c52; --ink-56: #6e7178;
  --ink-40: #9a9da4; --ink-16: #d8dade; --ink-8: #ebecef; --accent: #eb6834;
  --sans: "Geologica", system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; --mono: "JetBrains Mono", ui-monospace, Consolas, monospace; }
* { box-sizing: border-box; }
body { margin: 0; background: var(--paper); color: var(--ink); font: 400 16px/1.6 var(--sans); }
.wrap { max-width: 64rem; margin: 0 auto; padding: 0 max(16px, env(safe-area-inset-right, 0px)) 0 max(16px, env(safe-area-inset-left, 0px)); }
header.top { border-bottom: 1px solid var(--ink-8); }
header.top .wrap { display: flex; flex-wrap: wrap; gap: .4rem 1.2rem; align-items: center; padding-block: .8rem; }
header.top a { color: var(--ink-72); text-decoration: none; font-size: .92rem; }
header.top a.home { color: var(--ink); font-weight: 600; margin-right: auto; }
main { padding-block: 1.6rem 3rem; }
nav.crumbs { font-size: .82rem; color: var(--ink-56); margin-bottom: .6rem; }
nav.crumbs a { color: inherit; }
h1 { font: 600 clamp(1.7rem, 1.2rem + 2vw, 2.5rem)/1.15 var(--sans); margin: 0 0 .5rem; letter-spacing: -.01em; text-wrap: balance; }
h2 { font: 600 1.3rem/1.25 var(--sans); margin: 2.2rem 0 .7rem; }
p { max-width: 46rem; }
.sub { color: var(--ink); margin: 0 0 1rem; }
.lead { font-size: 1.05rem; }
em { font-style: normal; color: var(--accent); font-weight: 500; }
a { color: var(--ink); text-decoration-color: var(--ink-40); text-underline-offset: 2px; }
.scroll { overflow-x: auto; border: 1px solid var(--ink-8); border-radius: 12px; }
table { border-collapse: collapse; width: 100%; font-size: .9rem; }
th, td { padding: .45rem .7rem; text-align: left; border-bottom: 1px solid var(--ink-8); white-space: nowrap; }
th { font: 500 .72rem/1.3 var(--mono); letter-spacing: .04em; text-transform: uppercase; color: var(--ink-56); background: var(--paper-2); }
td.n, th.n { text-align: right; font-variant-numeric: tabular-nums; }
tr:last-child td { border-bottom: 0; }
td b { font-weight: 600; }
pre { background: var(--paper-2); border-radius: 10px; padding: .8rem 1rem; overflow-x: auto; font: .82rem/1.6 var(--mono); }
ul.facts { padding-left: 1.1rem; max-width: 46rem; }
ul.cols { columns: 3 14rem; padding-left: 1.1rem; }
.note { font-size: .85rem; color: var(--ink); }
footer { border-top: 1px solid var(--ink-8); font-size: .85rem; color: var(--ink-56); padding-block: 1.2rem 2rem; }
footer a { color: inherit; }
"""


def page(path, title, desc, body, crumbs, jsonld=None):
    desc = clamp(desc)
    assert len(title) <= 70, (path, len(title), title)  # Bing flags longer titles
    """One static page: head with title, description, canonical, Open Graph and JSON-LD, a plain header, the body."""
    url = SITE + path
    depth = path.count("/")
    up = "../" * depth
    crumb = " / ".join(f'<a href="{up}{p}">{E(t)}</a>' if p is not None else E(t) for t, p in crumbs)
    ld = {"@context": "https://schema.org", "@graph": [
        {"@type": "BreadcrumbList", "itemListElement": [
            {"@type": "ListItem", "position": i + 1, "name": t, "item": SITE + (p or path)} for i, (t, p) in enumerate(crumbs)]}]}
    if jsonld:
        ld["@graph"].append(jsonld)
    doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>{E(title)}</title>
<meta name="description" content="{E(desc)}">
<link rel="canonical" href="{url}">
<meta property="og:type" content="website"><meta property="og:site_name" content="deblurring is solved">
<meta property="og:title" content="{E(title)}"><meta property="og:description" content="{E(desc)}"><meta property="og:url" content="{url}">
<meta property="og:image" content="{SITE}collage/gopro.jpg"><meta name="twitter:card" content="summary_large_image">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Geologica:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap">
<style>{CSS}</style>
<script type="application/ld+json">{json.dumps(ld, ensure_ascii=False)}</script>
</head><body>
<header class="top"><div class="wrap"><a class="home" href="{up}index.html">deblurring is solved</a>
<a href="{up}leaderboard/index.html">Leaderboards</a><a href="{up}methods/index.html">Methods</a><a href="{up}datasets/index.html">Test sets</a>
<a href="{up}benchmarks.html">Interactive table</a><a href="{up}download.html">Download</a></div></header>
<main class="wrap"><nav class="crumbs">{crumb}</nav>
{body}
</main>
<footer><div class="wrap">deblurring is solved, by {" and ".join(AUTHORS)}. Numbers as of {TODAY}.
<a href="https://arxiv.org/abs/2612.10878">Paper</a> · <a href="{CODE}">Code</a> · <a href="{HF}">dbis weights</a> · <a href="{HFF}">dbisf weights</a> · <a href="{up}leaderboard.csv">Every score (CSV)</a></div></footer>
</body></html>
"""
    out = DOCS / path
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(doc, encoding="utf-8")
    PAGES.append(path)


PAGES = []
GOPRO = "gopro"


def train_txt(r):
    return r.get("train") or "–"


# ------------------------------------------------------------------------------------------------- method pages
def method_page(u, rs):
    p = PAPERS.get(u) or {}
    r0 = rs[0]
    task = "video" if r0.get("task") == "video" else "image"
    venue = " ".join(x for x in (str(r0.get("venue") or ""), str(r0.get("year") or "")) if x).strip()
    best = {d: RANK[(u, d)] for d in SETS if (u, d) in RANK}
    lines = []
    if GOPRO in best:
        k, br = best[GOPRO]
        lines.append(f"Its best checkpoint scores <em>{f(ok(br, GOPRO)['psnr'], 2)} dB PSNR on GoPro</em>, "
                     f"{k} of {NMETH[GOPRO]} methods.")
    good = [(d, k) for d, (k, _) in best.items() if d != GOPRO and k <= max(3, NMETH[d] // 4)]
    if good:
        lines.append("It is among the top quarter on " + ", ".join(f"{LBL[d]} ({k} of {NMETH[d]})" for d, k in good) + ".")
    fast = min((r["ms"] for r in rs if r.get("ms")), default=None)
    if fast:
        lines.append(f"The fastest of its variants takes {ms(fast)} per 1280×720 frame on one A100 with the authors' code.")
    mods = dbis_models(rs)
    fm = [m for _, m in mods if m["kind"] == "dbisf" and m.get("ms")]
    if fm:
        m = min(fm, key=lambda m: m["ms"])
        lines.append(f"Our fast version <code>{E(m['name'])}</code> runs in {ms(m['ms'])}.")
    title = f"{u}: deblurring results on 8 test sets, speed and weights"
    names = ", ".join(sorted({r['name'] for r in rs}))
    desc = (f"{u} ({venue}, {task} deblurring) on 8 test sets: "
            f"PSNR, SSIM, LPIPS, A100 latency and PyTorch weights.")
    if GOPRO in best:
        desc = f"{u}: {f(ok(best[GOPRO][1], GOPRO)['psnr'], 2)} dB PSNR on GoPro ({best[GOPRO][0]} of {NMETH[GOPRO]} methods). " + desc
    paper = (f'<a href="{E(p["url"])}">{E(p["title"] or "Paper")}</a>' if p.get("url") else E(p.get("title") or "")) if p else ""
    repo = D["repo"].get(u) or D["repo"].get(r0["base"]) or next((D["repo"][r["name"]] for r in rs if r["name"] in D["repo"]), None)
    body = [f"<h1>{E(u)}</h1>",
            f'<p class="sub">{E(venue)}{" · " if venue else ""}{task} deblurring{" · " + E(r0["family"]) if r0.get("family") else ""}'
            f'{" · checkpoints: " + E(names) if names != u else ""}</p>']
    if paper:
        body.append(f"<p>Paper: {paper}</p>")
    body.append(f'<p class="lead">{E(u)} is one of the methods of <a href="../index.html">deblurring is solved</a>, which runs every '
                f'released checkpoint of a motion deblurring method on 8 test sets with one protocol and one GPU. ' + " ".join(lines) + "</p>")
    # PSNR on every set, a row per checkpoint and variant
    head = "".join(f'<th class="n">{E(LBL[d])}</th>' for d in SETS)
    trs = []
    for r in sorted(rs, key=lambda r: -(ok(r, GOPRO) or {}).get("psnr", 0)):
        tds = "".join(f'<td class="n">{f(ok(r, d)["psnr"], 2) if ok(r, d) else "–"}</td>' for d in SETS)
        trs.append(f'<tr><td><b>{E(r["name"])}</b></td><td>{E(r["variant"])}</td><td>{E(train_txt(r))}</td>{tds}'
                   f'<td class="n">{ms(r.get("ms"))}</td><td class="n">{f(r.get("params"), 1)}</td></tr>')
    body.append("<h2>PSNR on every test set, dB</h2>")
    body.append(f'<div class="scroll"><table><thead><tr><th>Checkpoint</th><th>Variant</th><th>Trained on</th>{head}'
                f'<th class="n">Latency</th><th class="n">Params, M</th></tr></thead><tbody>{"".join(trs)}</tbody></table></div>')
    body.append('<p class="note">Whole frame or the variant shown (tiles, TLC, the temporal window of a video method), batch 1, every '
                'frame of each set, 8-bit outputs. RealBlur after the official ECC alignment. Latency per 1280×720 output frame '
                'on one A100 with the authors\' code. A dash: not run on that set (video methods run on the four video sets).</p>')
    # all three main metrics of the best checkpoint per set
    rows3 = []
    for d in SETS:
        if (u, d) in RANK:
            k, br = RANK[(u, d)]
            c = ok(br, d)
            rows3.append(f'<tr><td>{E(LBL[d])}</td><td>{E(br["name"])} ({E(br["variant"])})</td><td class="n">{f(c["psnr"], 2)}</td>'
                         f'<td class="n">{f(c.get("ssim"), 3)}</td><td class="n">{f(c.get("lpips"), 3)}</td><td class="n">{k} of {NMETH[d]}</td>'
                         f'<td><a href="../leaderboard/{SSLUG[d]}.html">table</a></td></tr>')
    if rows3:
        body.append("<h2>Best checkpoint on each set</h2>")
        body.append('<div class="scroll"><table><thead><tr><th>Test set</th><th>Checkpoint</th><th class="n">PSNR</th><th class="n">SSIM</th>'
                    f'<th class="n">LPIPS</th><th class="n">Rank among methods</th><th></th></tr></thead><tbody>{"".join(rows3)}</tbody></table></div>')
    if mods:
        body.append("<h2>Run it in plain PyTorch</h2>")
        first = next((m for _, m in mods if m["kind"] == "dbisf"), mods[0][1])
        body.append(f"<pre>{E(PIP)}\n\nimport dbis\nnet = dbis.load(\"{E(first['name'])}\")\nout = net.restore(frames)</pre>")
        li = []
        for r, m in mods:
            what = ("gives the authors' outputs" if m["kind"] == "dbis" and m.get("status") != "close" else
                    "close to the authors' outputs" if m["kind"] == "dbis" else "fast and light version")
            gains = [x[0] for x in (m.get("d_ms"), m.get("d_mb")) if x and x[1]]
            folder = m["url"].replace("/resolve/main/", "/tree/main/").rsplit("/", 1)[0]
            li.append(f'<li><a href="{E(folder)}"><code>{E(m["name"])}</code></a>: {what}'
                      f'{", " + ", ".join(E(g) for g in gains) if gains else ""}{", " + ms(m["ms"]) if m.get("ms") else ""}</li>')
        body.append(f'<ul class="facts">{"".join(li)}</ul>')
        body.append('<p class="note">dbis loads the authors\' checkpoint and gives their outputs. dbisf is a faster and lighter version of '
                    'the same network. Every file keeps the license terms of its source.</p>')
    links = []
    if p.get("url"):
        links.append(f'<li>Paper: <a href="{E(p["url"])}">{E(p["url"])}</a></li>')
    if repo:
        links.append(f'<li>Authors\' code: <a href="{E(repo)}">{E(repo)}</a></li>')
    links.append('<li><a href="../benchmarks.html">Interactive leaderboard and Pareto front</a></li>')
    links.append('<li><a href="../download.html">All models with download buttons</a></li>')
    others = sorted({x["unit"] for x in ROWS if x["base"] == r0["base"] and x["unit"] != u} |
                    ({x["base"] for x in rs if x["base"] in UNITS and x["base"] != u}))
    if others:
        links.append("<li>Other checkpoints of this architecture: " + ", ".join(f'<a href="{USLUG[o]}.html">{E(o)}</a>' for o in others) + "</li>")
    body.append(f'<h2>Links</h2><ul class="facts">{"".join(links)}</ul>')
    ld = {"@type": "TechArticle", "headline": title, "description": desc, "dateModified": TODAY, "url": SITE + f"methods/{USLUG[u]}.html",
          "author": [{"@type": "Person", "name": a} for a in AUTHORS], "keywords": ["motion deblurring", "image deblurring", "video deblurring", u]}
    if p.get("url"):
        ld["about"] = {"@type": "ScholarlyArticle", "name": p.get("title") or u, "url": p["url"]}
    page(f"methods/{USLUG[u]}.html", title, desc, "\n".join(body),
         [("deblurring is solved", "index.html"), ("Methods", "methods/index.html"), (u, None)], ld)


for u, rs in UNITS.items():
    method_page(u, rs)

# methods index
items = []
for u in sorted(UNITS, key=str.lower):
    r0 = UNITS[u][0]
    g = RANK.get((u, GOPRO))
    items.append(f'<tr><td><a href="{USLUG[u]}.html"><b>{E(u)}</b></a></td><td>{E(str(r0.get("venue") or ""))} {E(str(r0.get("year") or ""))}</td>'
                 f'<td>{"video" if r0.get("task") == "video" else "image"}</td>'
                 f'<td class="n">{f(ok(g[1], GOPRO)["psnr"], 2) if g else "–"}</td><td class="n">{g[0] if g else "–"}</td>'
                 f'<td class="n">{len(UNITS[u])}</td></tr>')
page("methods/index.html", "Motion deblurring methods: every released checkpoint on 8 test sets",
     f"{NBASE} image and video deblurring methods with released weights, each with its scores on GoPro, REDS, BSD, DVD, "
     f"RealBlur-J, RealBlur-R, GS-Blur and MIORe, its speed on one A100 and plain-PyTorch weights.",
     f"<h1>Deblurring methods</h1><p class=\"lead\">{NBASE} methods with released code and weights, {len(ROWS)} checkpoints and variants, "
     "all run with one protocol. A page per paper has its scores on every test set, its speed and its weights. Checkpoints that "
     "another paper trained (with its own data or recipe) are on that paper's page, linked from the architecture's page.</p>"
     '<div class="scroll"><table><thead><tr><th>Method</th><th>Venue</th><th>Type</th><th class="n">GoPro PSNR</th>'
     f'<th class="n">GoPro rank</th><th class="n">Variants</th></tr></thead><tbody>{"".join(items)}</tbody></table></div>',
     [("deblurring is solved", "index.html"), ("Methods", None)],
     {"@type": "CollectionPage", "name": "Deblurring methods", "dateModified": TODAY})


# ------------------------------------------------------------------------------------------------- leaderboards
def full_table(d, limit=None):
    rs = sorted([r for r in ROWS if ok(r, d)], key=lambda r: -ok(r, d)["psnr"])
    trs = []
    for i, r in enumerate(rs[:limit] if limit else rs):
        c = ok(r, d)
        trs.append(f'<tr><td class="n">{i + 1}</td><td><a href="../methods/{USLUG[r["unit"]]}.html"><b>{E(r["name"])}</b></a></td>'
                   f'<td>{E(r["variant"])}</td><td>{E(train_txt(r))}</td><td class="n">{f(c["psnr"], 2)}</td><td class="n">{f(c.get("ssim"), 3)}</td>'
                   f'<td class="n">{f(c.get("lpips"), 3)}</td><td class="n">{ms(r.get("ms"))}</td><td class="n">{f(r.get("params"), 1)}</td></tr>')
    return rs, ('<div class="scroll"><table><thead><tr><th class="n">#</th><th>Method</th><th>Variant</th><th>Trained on</th>'
                '<th class="n">PSNR</th><th class="n">SSIM</th><th class="n">LPIPS</th><th class="n">Latency</th><th class="n">Params, M</th>'
                f'</tr></thead><tbody>{"".join(trs)}</tbody></table></div>')


INP = D.get("input") or {}
for d in SETS:
    rs, tab = full_table(d)
    if not rs:
        continue
    gp = next((r for r in rs if r.get("gopro_trained")), None)
    lead = (f"{len(rs)} variants of {NMETH[d]} methods on the {E(LBL[d])} test set, ordered by PSNR. "
            + (f"The blurry input scores {f(INP.get(d), 2)} dB. " if isinstance(INP.get(d), (int, float)) else "")
            + f"The best is <em>{E(rs[0]['name'])}</em> ({E(train_txt(rs[0]))}) at {f(ok(rs[0], d)['psnr'], 2)} dB"
            + (f"; the best checkpoint trained on GoPro only is {E(gp['name'])} at {f(ok(gp, d)['psnr'], 2)} dB." if gp and gp is not rs[0] and d != GOPRO else ".")
            )
    page(f"leaderboard/{SSLUG[d]}.html", f"{LBL[d]} deblurring leaderboard: {len(rs)} variants of {NMETH[d]} methods",
         f"Motion deblurring results on {LBL[d]}: PSNR, SSIM, LPIPS, latency and size of {len(rs)} variants of {NMETH[d]} methods, "
         f"best {rs[0]['name']} at {f(ok(rs[0], d)['psnr'], 2)} dB. Updated {TODAY}.",
         f'<h1>{E(LBL[d])} leaderboard</h1><p class="lead">{lead}</p>{tab}'
         '<p class="note">Whole frame or the variant shown, batch 1, every frame, 8-bit outputs; RealBlur after the official ECC '
         'alignment; latency per 1280×720 frame on one A100 with the authors\' code. Seven more metrics, filters and the Pareto front '
         'are in the <a href="../benchmarks.html">interactive table</a>.</p>'
         f'<p><a href="../datasets/{SSLUG[d]}.html">About the {E(LBL[d])} test set</a></p>',
         [("deblurring is solved", "index.html"), ("Leaderboards", "leaderboard/index.html"), (LBL[d], None)],
         {"@type": "Dataset", "name": f"{LBL[d]} deblurring leaderboard", "description": f"Scores of {len(rs)} deblurring model variants on {LBL[d]}",
          "url": SITE + f"leaderboard/{SSLUG[d]}.html", "dateModified": TODAY, "isAccessibleForFree": True, "license": DATA_LICENSE,
          "creator": [{"@type": "Person", "name": a} for a in AUTHORS],
          "variableMeasured": ["PSNR", "SSIM", "LPIPS", "latency per 720p frame", "parameters"],
          "distribution": {"@type": "DataDownload", "encodingFormat": "text/csv", "contentUrl": SITE + "leaderboard.csv"}})

# short answers, recomputed at every build
ANS = []
for d in SETS:
    rs = sorted([r for r in ROWS if ok(r, d)], key=lambda r: -ok(r, d)["psnr"])
    if rs:
        gp = next((r for r in rs if r.get("gopro_trained")), None)
        ANS.append(f"Best on {LBL[d]}: {rs[0]['name']} ({rs[0]['variant']}, trained on {train_txt(rs[0])}), {f(ok(rs[0], d)['psnr'], 2)} dB PSNR"
                   + (f"; best trained on GoPro only: {gp['name']}, {f(ok(gp, d)['psnr'], 2)} dB" if gp and gp is not rs[0] and d != GOPRO else "") + ".")
for th in (33.0, 34.0, 35.0):
    cand = [r for r in ROWS if ok(r, GOPRO) and ok(r, GOPRO)["psnr"] >= th and r.get("ms")]
    if cand:
        r = min(cand, key=lambda r: r["ms"])
        ANS.append(f"Fastest with at least {th:.0f} dB on GoPro (authors' code, one A100, 1280×720): {r['name']} ({r['variant']}), "
                   f"{ms(r['ms'])}, {f(ok(r, GOPRO)['psnr'], 2)} dB.")
    vers = []
    for x in ROWS:
        c = ok(x, GOPRO)
        if not c:
            continue
        for m in (D["dbis"].get(x["key"]) or {}).get("models", []):
            if m["kind"] == "dbisf" and m.get("ms") and m.get("psnr") is not None and abs(m["psnr"] - c["psnr"]) <= 0.05 and m["psnr"] >= th:
                vers.append(m)
    if vers:
        m = min(vers, key=lambda m: m["ms"])
        ANS.append(f"Fastest of our dbisf versions with at least {th:.0f} dB on GoPro: {m['name']}, {ms(m['ms'])}, {f(m['psnr'], 2)} dB.")
small = [r for r in ROWS if ok(r, GOPRO) and ok(r, GOPRO)["psnr"] >= 33 and r.get("params")]
if small:
    r = min(small, key=lambda r: r["params"])
    ANS.append(f"Smallest with at least 33 dB on GoPro: {r['name']}, {f(r['params'], 2)} M parameters, {f(ok(r, GOPRO)['psnr'], 2)} dB.")

li = "".join(f'<li><a href="{SSLUG[d]}.html">{E(LBL[d])}</a>: {sum(1 for r in ROWS if ok(r, d))} variants of {NMETH[d]} methods</li>'
             for d in SETS)
page("leaderboard/index.html", "Motion deblurring leaderboards: 8 test sets, one protocol",
     "Deblurring leaderboards on GoPro, REDS, BSD, DVD, RealBlur-J, RealBlur-R, GS-Blur and MIORe, with short answers: the best "
     f"and the fastest deblurring models as of {TODAY}.",
     '<h1>Deblurring leaderboards</h1><p class="lead">Every released checkpoint of a motion deblurring method, run with one '
     'protocol on one GPU and scored on every frame of 8 test sets.</p>'
     f'<h2>Short answers, as of {TODAY}</h2><ul class="facts">{"".join("<li>" + E(a) + "</li>" for a in ANS)}</ul>'
     f'<h2>Tables</h2><ul class="facts">{li}</ul>',
     [("deblurring is solved", "index.html"), ("Leaderboards", None)],
     {"@type": "CollectionPage", "name": "Deblurring leaderboards", "dateModified": TODAY})

# ------------------------------------------------------------------------------------------------- test sets
for d in SETS:
    c = D["datasets"].get(d) or {}
    rs, tab = full_table(d, 15)
    facts = [("Authors", c.get("authors_short")), ("Venue", f'{c.get("venue") or ""} {c.get("year") or ""}'.strip()),
             ("Blur", c.get("blur_source")), ("Camera", c.get("capture")), ("Frames", c.get("resolution")),
             ("Used here", c.get("used_here")), ("Whole dataset", c.get("splits")), ("Terms of use", c.get("licence"))]
    dl = "".join(f"<tr><th>{E(k)}</th><td style=\"white-space:normal\">{E(v)}</td></tr>" for k, v in facts if v)
    bib = f"<h2>Cite</h2><pre>{E(c['bibtex'])}</pre>" if c.get("bibtex") else ""
    page(f"datasets/{SSLUG[d]}.html", f"{LBL[d]} deblurring dataset: what it is and how methods score on it",
         f"The {LBL[d]} motion deblurring test set: how its blur is made, its size and terms, and the best of "
         f"{len(rs)} deblurring model variants on it (best {f(ok(rs[0], d)['psnr'], 2) if rs else '–'} dB PSNR).",
         f'<h1>{E(LBL[d])}</h1><p class="lead">{E(c.get("description") or "")}</p>'
         f'<div class="scroll"><table><tbody>{dl}</tbody></table></div>'
         + (f'<p>Official page: <a href="{E(c["url"])}">{E(c["url"])}</a></p>' if c.get("url") else "")
         + f"<h2>Top 15 on {E(LBL[d])}</h2>{tab}<p><a href=\"../leaderboard/{SSLUG[d]}.html\">Full table</a></p>{bib}",
         [("deblurring is solved", "index.html"), ("Test sets", "datasets/index.html"), (LBL[d], None)],
         {"@type": "Dataset", "name": LBL[d], "description": c.get("description") or LBL[d], "url": c.get("url") or SITE,
          "isAccessibleForFree": True, **({"license": CC_BY_4} if (c.get("licence") or "").startswith("CC BY 4.0") else {})})
li = "".join(f'<li><a href="{SSLUG[d]}.html">{E(LBL[d])}</a>: {E((D["datasets"].get(d) or {}).get("blur_source") or "")}</li>' for d in SETS)
page("datasets/index.html", "Motion deblurring test sets: GoPro, REDS, BSD, DVD, RealBlur, MIORe",
     "The eight motion deblurring test sets of deblurring is solved: synthetic blur averaged from high-speed video, real blur "
     "from beam-splitter cameras and blur rendered from 3D scenes.",
     f'<h1>Deblurring test sets</h1><ul class="facts">{li}</ul>', [("deblurring is solved", "index.html"), ("Test sets", None)])

# ------------------------------------------------------------------------------------------------- text files
md = [f"# deblurring is solved: motion deblurring leaderboards ({TODAY})", "",
      "Every released checkpoint of a motion deblurring method, one protocol, one A100. Full tables: " + SITE + "leaderboard/index.html", ""]
for d in SETS:
    rs = sorted([r for r in ROWS if ok(r, d)], key=lambda r: -ok(r, d)["psnr"])[:20]
    if not rs:
        continue
    md += [f"## {LBL[d]} (top 20 of {sum(1 for r in ROWS if ok(r, d))})", "",
           "| # | Method | Variant | Trained on | PSNR | SSIM | LPIPS | Latency |", "|---|---|---|---|---|---|---|---|"]
    md += [f"| {i + 1} | {r['name']} | {r['variant']} | {train_txt(r)} | {f(ok(r, d)['psnr'], 2)} | {f(ok(r, d).get('ssim'), 3)} | "
           f"{f(ok(r, d).get('lpips'), 3)} | {ms(r.get('ms'))} |" for i, r in enumerate(rs)]
    md.append("")
(DOCS / "leaderboard.md").write_text("\n".join(md), encoding="utf-8")

llms = [f"# deblurring is solved", "",
        f"> A benchmark and a Python package for motion deblurring. {NBASE} methods with released weights ({len(ROWS)} "
        "checkpoints and variants) run with one protocol (whole frame, batch 1, every frame, 8-bit outputs, one A100) on 8 test sets: "
        "GoPro, REDS, BSD, DVD, RealBlur-J, RealBlur-R, GS-Blur and MIORe, scored with 10 metrics. The package deblurring-is-solved "
        "(import dbis) loads every model in plain PyTorch, with faster dbisf versions.", "",
        f"Numbers as of {TODAY}. By {' and '.join(AUTHORS)}.", "",
        "## Short answers", ""] + [f"- {a}" for a in ANS] + ["",
        "## Leaderboards", ""] + [f"- [{LBL[d]}]({SITE}leaderboard/{SSLUG[d]}.html)" for d in SETS] + [
        f"- [Top 20 of every set, Markdown]({SITE}leaderboard.md)", f"- [Every score, CSV]({SITE}leaderboard.csv)",
        f"- [Interactive table and Pareto front]({SITE}benchmarks.html)", "",
        "## Methods", ""] + [f"- [{u}]({SITE}methods/{USLUG[u]}.html)" for u in sorted(UNITS, key=str.lower)] + ["",
        "## Test sets", ""] + [f"- [{LBL[d]}]({SITE}datasets/{SSLUG[d]}.html)" for d in SETS] + ["",
        "## Package", "", f"- Install: `{PIP}`", "- Use: `import dbis; net = dbis.load(\"dbisf-NAFNet-64\"); out = net.restore(frames)`",
        f"- Code: {CODE}", f"- Weights: {HF} (dbis), {HFF} (dbisf)", f"- All models: {SITE}download.html", ""]
(DOCS / "llms.txt").write_text("\n".join(llms), encoding="utf-8")

# ------------------------------------------------------------------------------------------------- head tags of the site
MAIN = {"index.html": ("deblurring is solved: motion deblurring benchmark and models",
                       "Motion deblurring benchmark and plain-PyTorch model zoo: every released method on 8 test sets, one protocol, faster versions, all weights."),
        "benchmarks.html": ("Motion deblurring benchmark and leaderboard · deblurring is solved",
                            f"Leaderboard of {NBASE} motion deblurring methods on 8 test sets (GoPro, REDS, BSD, DVD, RealBlur, GS-Blur, MIORe): 10 metrics, A100 latency, Pareto front."),
        "visualizations.html": ("Deblurring visualizations · deblurring is solved",
                                "Two deblurring methods side by side on the frames of 8 test sets, how the networks are built, and what the test sets are like."),
        "download.html": ("Download deblurring models · deblurring is solved",
                          "Every deblurring model of the benchmark in plain PyTorch: pip install, one-line loading, raw weights on Hugging Face, faster dbisf versions."),
        # 03.12: the History page (tools/history.py)
        "history.html": ("History of image deblurring, 1942 to today · deblurring is solved",
                         "From the Wiener filter and Richardson-Lucy to blind deconvolution and deep networks: the milestones of image and video deblurring."),
        # 05.12: the Try it page (tools/demo.py)
        "demo.html": ("Deblur a photo in your browser with NAFNet · deblurring is solved",
                      "Free motion deblurring demo: NAFNet-64 restores a blurry photo on your own graphics card with WebGPU. Nothing is uploaded. Compare checkpoints trained on GoPro and on six datasets.")}
MAIN = {k: v for k, v in MAIN.items() if (DOCS / k).exists()}
ASSETS = DOCS / "assets"
ASSETS.mkdir(exist_ok=True)
_used = set()


def _asset(content, kind, ext):
    name = f"{kind}.{hashlib.sha1(content.encode('utf-8')).hexdigest()[:10]}.{ext}"
    (ASSETS / name).write_bytes(content.encode("utf-8"))
    _used.add(name)
    return name


def externalize(s):
    """Shared payload, large inline scripts and the main style sheet -> docs/assets (same place, same order)."""
    m = re.search(r'<script id="payload" type="application/json">(.*?)</script>', s, re.S)
    if m:
        name = _asset("window.__DBIS_PAYLOAD=" + m.group(1) + ";\n", "payload", "js")
        s = s.replace(m.group(0), f'<script src="assets/{name}"></script>', 1)
    for name in re.findall(r'<script src="assets/([^"]+)"></script>', s):
        _used.add(name)                        # a page processed before keeps its files
    for name in re.findall(r'<link rel="stylesheet" href="assets/([^"]+)">', s):
        _used.add(name)

    def js(m):
        attrs, body = m.group(1), m.group(2)
        if attrs.strip() or len(body) < 2048:
            return m.group(0)
        body = body.replace('h("img", { src: e.thumb, alt: "", loading: "lazy" })',   # frame thumbnails of a page built
                            'h("img", { src: e.thumb, alt: "Blurry input frame " + e.seq + " " + e.stem, loading: "lazy" })')  # before 03.12
        if "__DBIS_PAYLOAD" not in body:
            body = body.replace('JSON.parse(document.getElementById("payload").textContent)',
                                '(window.__DBIS_PAYLOAD || JSON.parse(document.getElementById("payload").textContent))')
        return f'<script src="assets/{_asset(body, "app", "js")}"></script>'

    def css(m):
        if len(m.group(1)) < 4096:
            return m.group(0)
        return f'<link rel="stylesheet" href="assets/{_asset(m.group(1), "site", "css")}">'

    s = re.sub(r'<script([^>]*)>(.*?)</script>', js, s, flags=re.S)
    return re.sub(r'<style>(.*?)</style>', css, s, flags=re.S)


def one_h1(s, name):
    """The three inner pages keep the home page's hero (hidden there) with its wordmark <h1> next to their own page
    <h1>; one <h1> per page, so the hidden wordmark becomes a <div> (same class, same look; it is display:none)."""
    if name == "index.html":
        return s
    i = s.find('<h1 class="wordmark"')                 # 03.12: the tag carries translate="no" too
    if i < 0:
        return s
    k = s.find(">", i)
    j = s.find("</h1>", i)
    return s[:i] + '<div' + s[i + 3:k + 1] + s[k + 1:j] + "</div>" + s[j + len("</h1>"):]


def alts(s):
    """Test-set collages built with an empty alt get one (Bing counts alt="" as missing)."""
    return re.sub(r'<img src="collage/([a-z0-9_]+)\.jpg" alt=""',
                  lambda m: f'<img src="collage/{m.group(1)}.jpg" alt="Blurry test frames of {E(LBL.get(m.group(1), m.group(1)))}"', s)


for name, (t, dsc) in MAIN.items():
    dsc = clamp(dsc)
    p = DOCS / name
    s = one_h1(alts(externalize(p.read_text(encoding="utf-8"))), name)
    s = re.sub(r"\n?<!-- seo -->.*?<!-- /seo -->", "", s, flags=re.S)
    s = re.sub(r'<meta name="description" content="[^"]*">', f'<meta name="description" content="{E(dsc)}">', s, count=1)
    s = re.sub(r"<title>.*?</title>", lambda m: f"<title>{E(t)}</title>", s, count=1, flags=re.S)  # 03.12: search title = og:title
    ld = {"@context": "https://schema.org", "@type": "Dataset" if name == "benchmarks.html" else "WebSite",
          "name": t, "description": dsc, "url": SITE + ("" if name == "index.html" else name), "dateModified": TODAY,
          "creator": [{"@type": "Person", "name": a} for a in AUTHORS]}
    if name == "index.html":
        ld["sameAs"] = [CODE, HF]
    if name == "benchmarks.html":
        ld.update({"isAccessibleForFree": True, "license": DATA_LICENSE, "keywords": ["motion deblurring", "image deblurring", "video deblurring", "benchmark", "leaderboard"],
                   "variableMeasured": ["PSNR", "SSIM", "LPIPS", "MS-SSIM", "LPIPS-VGG", "DISTS", "PaQ-2-PiQ", "MUSIQ", "CLIP-IQA+", "BASED-4", "latency"],
                   "distribution": {"@type": "DataDownload", "encodingFormat": "text/csv", "contentUrl": SITE + "leaderboard.csv"}})
    tags = (f'\n<!-- seo --><link rel="canonical" href="{SITE}{"" if name == "index.html" else name}">'
            f'<meta property="og:type" content="website"><meta property="og:site_name" content="deblurring is solved">'
            f'<meta property="og:title" content="{E(t)}"><meta property="og:description" content="{E(dsc)}">'
            f'<meta property="og:url" content="{SITE}{"" if name == "index.html" else name}"><meta property="og:image" content="{SITE}collage/gopro.jpg">'
            f'<meta name="twitter:card" content="summary_large_image">'
            f'<script type="application/ld+json">{json.dumps(ld, ensure_ascii=False)}</script><!-- /seo -->\n')
    s = s.replace("</head>", tags + "</head>", 1)
    p.write_text(s, encoding="utf-8")

for f in ASSETS.iterdir():                     # files of an older build that no page uses any more
    if f.name not in _used:
        f.unlink()

# 02.12: the site's own domain (GitHub Pages reads docs/CNAME) and a robots.txt at its root
DOMAIN = SITE.split("//", 1)[1].strip("/")
(DOCS / "CNAME").write_text(DOMAIN + "\n", encoding="utf-8")
(DOCS / f"{INDEXNOW_KEY}.txt").write_text(INDEXNOW_KEY, encoding="utf-8")  # IndexNow ownership file
BOTS = ["GPTBot", "OAI-SearchBot", "ChatGPT-User", "ClaudeBot", "Claude-SearchBot", "Claude-User", "anthropic-ai", "PerplexityBot",
        "Google-Extended", "Applebot-Extended", "CCBot", "cohere-ai", "Meta-ExternalAgent", "Amazonbot", "DuckAssistBot", "YandexBot"]
(DOCS / "robots.txt").write_text("User-agent: *\nAllow: /\n\n" + "".join(f"User-agent: {b}\nAllow: /\n\n" for b in BOTS)
                                 + f"Sitemap: {SITE}sitemap.xml\n", encoding="utf-8")
urls = [""] + [n for n in MAIN if n != "index.html"] + PAGES + ["leaderboard.md", "llms.txt"]
sm = ['<?xml version="1.0" encoding="UTF-8"?>', '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">']
sm += [f"  <url><loc>{SITE}{u}</loc><lastmod>{TODAY}</lastmod></url>" for u in urls]
sm.append("</urlset>")
(DOCS / "sitemap.xml").write_text("\n".join(sm) + "\n", encoding="utf-8")
print(f"seo: {len(PAGES)} static pages ({len(UNITS)} methods), sitemap {len(urls)} URLs, {len(ANS)} short answers")

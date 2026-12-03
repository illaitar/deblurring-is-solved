"""history.py: the History page (history.html), made from site/history/history.json (03.12).

    import history
    html = history.section()          # the <section id="history"> that tools/pages.py puts on history.html only
    history.copy_assets(docs)         # site/history/img/* -> docs/history/

The page is one ordered list: eras as chapter rows, milestones as cards along a line that fills as the reader scrolls.
A card comes into view the way a blurry photo is restored (blur -> sharp); a breakthrough lights its dot with a small
burst of sparks; a method with a picture shows the same crop of a GoPro test frame going from the blurry input to that
method's output as the card passes the middle of the screen (cross-fade with the blur fading out), its PSNR counting
up with it. The year of the card in the middle of the screen stays in a bar under the top bar. Text comes from the
JSON only (so tools/i18n.py translates it like the rest of the site); every number on the page is either in the JSON
with its source or computed from the site's own data. Reduced motion: no travel and no sparks, the blur-to-sharp
cross-fades stay (they do not move anything).
"""
import html
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "site" / "history"
E = lambda s: html.escape(str(s or ""), quote=True)


def load():
    f = SRC / "history.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def copy_assets(docs):
    d = SRC / "img"
    if d.is_dir():
        (Path(docs) / "history").mkdir(parents=True, exist_ok=True)
        for p in d.iterdir():
            if p.is_file():
                shutil.copyfile(p, Path(docs) / "history" / p.name)


def _people(ids, P):
    out = []
    for i in ids or []:
        p = P.get(i)
        if not p:
            continue
        por = p.get("portrait") or {}
        ws = [w for w in p["name"].replace("-", " ").split() if w.strip(".") not in ("Jr", "Sr", "II", "III")]
        ini = (ws[0][:1] + (ws[-1][:1] if len(ws) > 1 else "")).upper()
        if por.get("file"):
            face = (f'<img src="history/{E(por["file"])}" alt="{E(p["name"])}" loading="lazy" decoding="async" '
                    f'width="96" height="96">')
        else:
            face = f'<span class="hp-ini" aria-hidden="true" translate="no">{E(ini)}</span>'
        credit = ""
        if por.get("file"):
            credit = (f'<a class="hp-cr" href="{E(por.get("source"))}" target="_blank" rel="noopener" '
                      f'title="{E(por.get("credit"))}, {E(por.get("license"))}">{E(por.get("license"))}</a>')
        out.append(f'<li class="hp rv"><span class="hp-face">{face}</span><span class="hp-t"><b translate="no">{E(p["name"])}</b>'
                   f'<span>{E(p.get("role"))}</span>{credit}</span></li>')
    return f'<ul class="h-people">{"".join(out)}</ul>' if out else ""


def _demo(d, D):
    if not d:
        return ""
    if d.get("still"):          # one picture, no scrub (the camera path of a blind method)
        a = D["images"][d["still"]]
        return (f'<figure class="hs hs-still rv"><div class="hs-box hs-k-box"><img src="history/{E(a["file"])}" alt="{E(a["alt"])}" '
                f'width="{a.get("w", 132)}" height="{a.get("h", 132)}" loading="lazy" decoding="async"></div>'
                f'<figcaption>{E(d["caption"])}</figcaption></figure>')
    a, b = D["images"][d["from"]], D["images"][d["to"]]
    kern = ""
    if d.get("kernel"):
        kern = (f'<img class="hs-k" src="history/{E(D["images"]["kernel"]["file"])}" alt="{E(D["images"]["kernel"]["alt"])}" '
                f'width="66" height="66" loading="lazy">')
    return (f'<figure class="hs rv" data-from="{a["psnr"]:.2f}" data-to="{b["psnr"]:.2f}">'
            f'<div class="hs-box">'
            f'<img class="hs-a" src="history/{E(a["file"])}" alt="{E(a["alt"])}" width="640" height="400" loading="lazy" decoding="async">'
            f'<img class="hs-b" src="history/{E(b["file"])}" alt="{E(b["alt"])}" width="640" height="400" loading="lazy" decoding="async">'
            f'<span class="hs-edge" aria-hidden="true"></span>{kern}'
            f'<button type="button" class="hs-re" aria-label="{E(D["ui"].get("replay", "Play again"))}" title="{E(D["ui"].get("replay", "Play again"))}">'
            f'<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M15.6 7.2A6.2 6.2 0 1 0 16 12" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/>'
            f'<path d="M16.2 3.6v3.9h-3.9" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg></button>'
            f'<span class="hs-l"><b class="hs-n">{E(a["label"])}</b> <span class="hs-v">{a["psnr"]:.1f}</span> dB</span>'
            f'<span class="hs-l2" hidden>{E(b["label"])}</span><span class="hs-l1" hidden>{E(a["label"])}</span>'
            f'</div><figcaption>{E(d["caption"])}</figcaption></figure>')


def section():
    D = load()
    if not D:
        return ""
    P = {p["id"]: p for p in D["people"]}
    eras = {e["id"]: e for e in D["eras"]}
    items, seen = [], set()
    for m in D["milestones"]:
        if m["era"] not in seen:
            seen.add(m["era"])
            e = eras[m["era"]]
            items.append(f'<li class="h-era rv" id="era-{E(e["id"])}" data-era="{E(e["title"])}"><p class="h-era-y">{E(e["years"])}</p>'
                         f'<h2>{E(e["title"])}</h2><p class="h-era-t">{E(e["text"])}</p></li>')
        bt = m.get("breakthrough")
        links = []
        if m.get("source"):
            links.append(f'<a href="{E(m["source"])}" target="_blank" rel="noopener">{E(D["ui"]["paper"])}&nbsp;&nearr;</a>')
        if m.get("code"):
            links.append(f'<a href="{E(m["code"])}" target="_blank" rel="noopener">{E(D["ui"]["code"])}&nbsp;&nearr;</a>')
        if m.get("bench"):
            links.append(f'<a href="benchmarks.html#leaderboard" data-row="{E(m["bench"])}">{E(D["ui"]["bench"])}</a>')
        kind = D["ui"]["kinds"].get(m.get("kind", "method"), "")
        items.append(
            f'<li class="h-ms{" bt" if bt else ""}" id="m-{E(m["id"])}" data-year="{E(m["year"])}">'
            f'<span class="h-dot" aria-hidden="true"><i></i></span>'
            f'<span class="h-yr" aria-hidden="true">{E(m["year"])}</span>'
            f'<article class="h-card rv">'
            f'<p class="h-meta"><time datetime="{E(m["year"])}">{E(m["year"])}</time><span>{E(kind)}</span>'
            + (f'<span class="h-bt">{E(D["ui"]["breakthrough"])}</span>' if bt else "") + '</p>'
            f'<h3>{E(m["short"])}</h3>'
            f'<p class="h-title" translate="no">&ldquo;{E(m["title"])}&rdquo;</p>'
            f'<p class="h-by">' + (f'<span translate="no">{E(m["authors"])}</span> &middot; ' if m.get("authors") else "")
            + f'<span translate="no">{E(m["venue"])}</span></p>'
            f'<p class="h-sig">{E(m["significance"])}</p>'
            + _demo(m.get("demo"), D) + _people(m.get("people"), P)
            + (f'<p class="h-links">{" ".join(links)}</p>' if links else "")
            + '</article></li>')
    intro = D["intro"]
    hero = _demo(intro["demo"], D).replace('class="hs rv"', 'class="hs hs-hero"', 1)
    close = D["closing"]
    nx = close.get("next")
    nxt = ""
    if nx:                      # 03.12 (user): what is measured next: new metrics and the challenges of recent years
        def col(title, items, link=None):
            li = "".join(
                f'<li><p class="hn-h"><time datetime="{E(x["year"])}">{E(x["year"])}</time>'
                + (f'<a href="{E(x["source"])}" target="_blank" rel="noopener" translate="no">{E(x["name"])}&nbsp;&nearr;</a>' if x.get("source")
                   else f'<b translate="no">{E(x["name"])}</b>')
                + f'<span translate="no">{E(x["venue"])}</span></p><p class="hn-t">{E(x["text"])}</p></li>' for x in items)
            more = f'<p class="hn-more"><a href="benchmarks.html#metrics">{E(link)}&nbsp;&rarr;</a></p>' if link else ""
            return f'<section class="hn-col"><h3>{E(title)}</h3><ol class="hn-l" role="list">{li}</ol>{more}</section>'
        nxt = (f'<div class="h-next rv"><h2>{E(nx["title"])}</h2><p class="h-close-t">{E(nx["text"])}</p><div class="hn-cols">'
               + col(nx["metrics_title"], nx["metrics"], nx.get("metrics_link")) + col(nx["challenges_title"], nx["challenges"]) + "</div></div>")
    return f"""
  <div class="h-now" id="h-now" aria-hidden="true"><div class="wrap"><span class="h-now-y" id="h-now-y" translate="no">{E(D["milestones"][0]["year"])}</span>
    <span class="h-now-e" id="h-now-e">{E(D["eras"][0]["title"])}</span><span class="h-now-p"><i id="h-now-p"></i></span></div></div>
  <section class="wrap hist" id="history" aria-label="{E(D["title"])}">
    <div class="h-intro">
      <div class="h-intro-t"><p class="h-kick">{E(intro["kicker"])}</p><p class="h-lead">{E(intro["text"])}</p>
        <p class="h-hint" aria-hidden="true">{E(intro["hint"])}</p></div>
      {hero}
    </div>
    <ol class="tl" id="tl" role="list">
      <li class="tl-line" aria-hidden="true"><i id="tl-fill"></i></li>
      {"".join(items)}
    </ol>
    <div class="h-close rv" id="h-close">
      <h2>{E(close["title"])}</h2>
      <p class="h-close-t">{E(close["text"])}</p>
      <figure class="h-chart"><svg id="h-chart" role="img" aria-label="{E(close["chart_alt"])}"></svg>
        <figcaption>{E(close["chart_caption"])}</figcaption></figure>
      <p class="h-close-t" id="h-solved" data-tpl="{E(close["solved"])}"></p>
      {nxt}
      <p class="h-links"><a class="btn" href="benchmarks.html">{E(close["cta"])}</a></p>
      <p class="h-src">{E(close["sources"])}</p>
    </div>
    <canvas class="h-fx" id="h-fx" aria-hidden="true"></canvas>
  </section>
"""


CSS = r"""
/* ---------------------------------------------------------------- History page (tools/history.py) */
.hist { --tl-x: 50%; padding-block: .5rem 5rem; position: relative; }
.h-intro { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 36rem); gap: clamp(1.5rem, 4vw, 3.5rem); align-items: center;
  padding-block: .5rem 3rem; }
.h-kick { font: 500 var(--t-xs)/1.2 var(--mono); letter-spacing: .08em; text-transform: uppercase; color: var(--ink-56); margin-bottom: .8rem; }
.h-lead { font: 400 clamp(1.15rem, 1rem + .6vw, 1.45rem)/1.5 var(--sans); color: var(--ink); max-width: 34rem; text-wrap: pretty; }
.h-hint { margin-top: 1.4rem; font: 500 var(--t-s)/1.3 var(--sans); color: var(--ink-56); display: flex; align-items: center; gap: .5rem; }
.h-hint::before { content: ""; width: 1px; height: 2.2rem; background: linear-gradient(var(--ink-56), transparent); transform-origin: top;
  animation: h-drip 2.4s var(--ease) 4; }   /* 03.12 (speed): transform and opacity only (runs off the main thread), four times */
@keyframes h-drip { 0% { transform: scaleY(0); opacity: 1; } 55% { transform: scaleY(1); opacity: 1; } 100% { transform: scaleY(1); opacity: 0; } }
@media (max-width: 60rem) { .h-intro { grid-template-columns: minmax(0, 1fr); padding-bottom: 2rem; } }

/* the scrubbed picture: the input below, the output above it, cross-faded with its blur fading out (--p 0..1) */
.hs { margin: 0; display: grid; gap: .55rem; }
.hs-box { position: relative; aspect-ratio: 16 / 10; border-radius: 14px; overflow: hidden; background: var(--paper-2);
  box-shadow: inset 0 0 0 1px var(--ink-8); --p: 0; }
.hs-box > img.hs-a, .hs-box > img.hs-b { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover; display: block; }
.hs-box > img.hs-b { --e: calc(var(--p) * 124% - 12%);
  /* a wipe with a soft edge: left of the band the real output, right of it the real input, inside it the two mixed */
  -webkit-mask-image: linear-gradient(90deg, #000 calc(var(--e) - 12%), transparent calc(var(--e) + 12%));
  mask-image: linear-gradient(90deg, #000 calc(var(--e) - 12%), transparent calc(var(--e) + 12%)); }
.hs-edge { position: absolute; top: 0; bottom: 0; left: calc(var(--p) * 124% - 12%); width: 2px; margin-left: -1px; pointer-events: none;
  background: linear-gradient(transparent, var(--ours) 18%, var(--ours) 82%, transparent); opacity: calc(1 - abs(var(--p) * 2 - 1)); }
@supports not (opacity: abs(1)) { .hs-edge { opacity: .8; } }
.hs-box { cursor: pointer; }
.hs-re { position: absolute; left: .55rem; top: .55rem; width: 2.1rem; height: 2.1rem; padding: 0; border: 0; border-radius: 50%;
  display: grid; place-items: center; background: rgba(13, 14, 17, .62); color: #fff; backdrop-filter: blur(6px); cursor: pointer;
  opacity: 0; transform: scale(.85); transition: opacity .35s var(--ease), transform .35s var(--ease); }
.hs-re svg { width: 1.05rem; height: 1.05rem; display: block; }
.hs.done .hs-re, .hs-re:focus-visible { opacity: 1; transform: none; }
.hs-re:hover { background: rgba(13, 14, 17, .8); }
.hs-l { position: absolute; left: .6rem; bottom: .6rem; padding: .28rem .6rem; border-radius: 999px; background: rgba(13, 14, 17, .72);
  color: #fff; font: 500 .78rem/1.2 var(--mono); letter-spacing: .01em; backdrop-filter: blur(6px); }
.hs-l b { font-weight: 600; font-family: var(--sans); }
.hs-k { position: absolute; right: .6rem; top: .6rem; width: 66px; height: 66px; border-radius: 10px; background: #000;
  box-shadow: 0 0 0 1px rgba(255, 255, 255, .18); image-rendering: pixelated; }
.hs figcaption { font-size: var(--t-s); line-height: 1.45; color: var(--ink-72); }
.hs-hero .hs-box { border-radius: 18px; }
.hs-still { grid-template-columns: auto minmax(0, 1fr); align-items: center; gap: .9rem; }
.hs-still .hs-k-box { aspect-ratio: 1; width: 96px; border-radius: 12px; background: #000; }
.hs-still .hs-k-box img { width: 100%; height: 100%; display: block; image-rendering: pixelated; }

/* a strip under the top bar while the line is on screen: the year in the middle of the screen, its era, how far */
.h-now { position: fixed; top: var(--bar-h, 3.5rem); left: 0; right: 0; z-index: 19; background: var(--bar-bg);
  backdrop-filter: saturate(1.4) blur(10px); border-bottom: 1px solid var(--ink-8); transform: translateY(-100%); opacity: 0;
  transition: transform .35s var(--ease), opacity .35s var(--ease); pointer-events: none; }
.h-now.show { transform: none; opacity: 1; }
.h-now > .wrap { display: flex; align-items: center; gap: .9rem; height: 2.7rem; }
html:has(#h-now) { scroll-padding-top: calc(var(--bar-h, 3.5rem) + 3.9rem); }
.h-now-y { font: 700 1.35rem/1 var(--display); letter-spacing: -.02em; font-variant-numeric: tabular-nums; min-width: 3.2ch; }
.h-now-e { font: 500 var(--t-s)/1.2 var(--sans); color: var(--ink-72); max-width: 22rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.h-now-p { flex: 1 1 auto; max-width: 16rem; margin-left: auto; height: 3px; border-radius: 3px; background: var(--ink-8); overflow: hidden; }
.h-now-p > i { display: block; height: 100%; width: 100%; background: var(--fast); transform-origin: left; transform: scaleX(0); }

/* the line and its cards: two columns around the line on wide screens, one column right of it on phones */
.tl { list-style: none; margin: 0; padding: 0; position: relative; display: grid; gap: 2.4rem; }
.tl-line { position: absolute; top: 0; bottom: 0; left: var(--tl-x); width: 2px; margin-left: -1px; background: var(--ink-8); overflow: clip; }
/* 03.12 (user: no animation): the dark part is a still segment from the top of the screen to its 55 % line, where the
   dots light up. It is sticky inside the line and starts one screen above it, so it shows only where the line is,
   from the line's top or the screen's top down to the 55 % line, and stops at the line's end; no script moves it */
.tl-line > i { display: block; position: sticky; top: -45vh; top: -45svh; height: 100vh; height: 100svh; margin-top: -100vh;
  margin-top: -100svh; background: var(--ink); }   /* svh: does not change when a phone shows or hides its address bar */
.h-era { position: relative; z-index: 1; text-align: center; padding: 2.2rem 1rem 1.2rem; background: var(--paper); margin-inline: auto;
  max-width: 40rem; }
.h-era-y { font: 500 var(--t-xs)/1.2 var(--mono); letter-spacing: .1em; text-transform: uppercase; color: var(--fast); margin-bottom: .55rem; }
.h-era h2 { font-size: clamp(1.6rem, 1.2rem + 1.6vw, 2.4rem); letter-spacing: -.03em; }
.h-era-t { margin-top: .7rem; color: var(--ink-72); text-wrap: pretty; }
.h-ms { position: relative; display: grid; grid-template-columns: minmax(0, 1fr) 4.5rem minmax(0, 1fr); align-items: start; }
.h-ms > .h-card { grid-column: 1; grid-row: 1; justify-self: end; }
.h-ms > .h-yr { grid-column: 3; grid-row: 1; justify-self: start; }
.h-ms:nth-child(odd of .h-ms) > .h-card { grid-column: 3; justify-self: start; }
.h-ms:nth-child(odd of .h-ms) > .h-yr { grid-column: 1; justify-self: end; }
.h-dot { grid-column: 2; grid-row: 1; justify-self: center; margin-top: 1.55rem; position: relative; z-index: 2; width: 15px; height: 15px;
  border-radius: 50%; background: var(--paper); box-shadow: 0 0 0 2px var(--ink-16); transition: box-shadow .5s var(--ease), background .5s var(--ease); }
.h-dot > i { position: absolute; inset: 3px; border-radius: 50%; background: transparent; transition: background .5s var(--ease); }
.h-ms.on > .h-dot { box-shadow: 0 0 0 2px var(--ink); }
.h-ms.on > .h-dot > i { background: var(--ink); }
.h-ms.bt > .h-dot { width: 21px; height: 21px; margin-top: 1.35rem; }
.h-ms.bt.on > .h-dot { box-shadow: 0 0 0 2px var(--ours), 0 0 0 7px rgba(235, 104, 52, .16); }
.h-ms.bt.on > .h-dot > i { background: var(--ours); inset: 4px; }
.h-yr { margin-top: .55rem; font: 700 clamp(2.4rem, 1.6rem + 2.6vw, 4rem)/1 var(--display); letter-spacing: -.04em;
  font-variant-numeric: tabular-nums; color: var(--ink-8); transition: color .8s var(--ease); user-select: none; }
.h-ms.on > .h-yr { color: var(--ink-16); }
.h-ms.bt.on > .h-yr { color: rgba(235, 104, 52, .35); }
.h-card { width: 100%; max-width: 31rem; display: grid; gap: .5rem; padding: 1.1rem 1.2rem 1.2rem; border-radius: 18px; background: var(--paper);
  box-shadow: 0 0 0 1px var(--ink-8); transition: box-shadow .4s var(--ease); }
.h-ms.bt > .h-card { box-shadow: 0 0 0 1px rgba(235, 104, 52, .45), 0 10px 30px rgba(235, 104, 52, .08); }
.h-meta { display: flex; flex-wrap: wrap; gap: .4rem .7rem; align-items: center; font: 500 var(--t-xs)/1.2 var(--mono); letter-spacing: .06em;
  text-transform: uppercase; color: var(--ink-56); }
.h-meta time { color: var(--ink); }
.h-bt { color: var(--fast); padding: .18rem .45rem; border-radius: 999px; box-shadow: inset 0 0 0 1px currentColor; }
.h-card h3 { font: 600 1.35rem/1.2 var(--display); letter-spacing: -.02em; }
.h-title { font-size: var(--t-s); line-height: 1.45; color: var(--ink-72); font-style: italic; text-wrap: pretty; }
.h-by { font-size: var(--t-s); line-height: 1.45; color: var(--ink-56); }
.h-sig { line-height: 1.55; text-wrap: pretty; }
.h-links { display: flex; flex-wrap: wrap; gap: .3rem 1.1rem; font: 500 var(--t-s)/1.4 var(--sans); }
.h-links a { color: var(--ink-72); }
.h-links a:hover { color: var(--ink); }
.h-card .hs { margin-top: .35rem; }

/* people: a round portrait (free licence, credited) or initials, and one line on what they did */
.h-people { list-style: none; margin: .35rem 0 0; padding: 0; display: grid; gap: .55rem; }
.hp { display: flex; align-items: center; gap: .75rem; }
.hp-face { flex: none; width: 48px; height: 48px; border-radius: 50%; overflow: hidden; background: var(--paper-2);
  box-shadow: 0 0 0 1px var(--ink-8); display: grid; place-items: center; }
.hp-face img { width: 100%; height: 100%; object-fit: cover; filter: grayscale(1) contrast(1.05); }
.hp-ini { font: 600 1rem/1 var(--display); letter-spacing: -.02em; color: var(--ink-56); }
.hp-t { display: grid; gap: .05rem; font-size: var(--t-s); line-height: 1.35; color: var(--ink-72); }
.hp-t b { color: var(--ink); font-weight: 600; }
.hp-cr { font: 400 .68rem/1.2 var(--mono); color: var(--ink-40); text-decoration: none; }
.hp-cr:hover { color: var(--ink-72); }

/* coming into view the way a photo is deblurred; hidden only once the script runs (no script, print: all shown) */
.hist.js .rv { transition: opacity .9s cubic-bezier(.2, .7, .2, 1), filter 1.1s cubic-bezier(.2, .7, .2, 1), transform .9s cubic-bezier(.2, .7, .2, 1); }
.hist.js .rv:not(.in) { opacity: .08; filter: blur(10px); transform: translateY(1.2rem); }
.hist.js .hp.rv { transition-delay: .25s; }
.hist.js .hp.rv + .hp.rv { transition-delay: .4s; }

/* the closing: GoPro's best PSNR by year, from the site's own measurements, and the question of the title */
.h-close { max-width: 46rem; margin: 4rem auto 0; display: grid; gap: 1rem; text-align: left; position: relative; z-index: 1;
  background: var(--paper); padding-top: 1rem; }
.h-close h2 { font-size: clamp(1.8rem, 1.3rem + 2vw, 2.8rem); letter-spacing: -.03em; }
.h-close-t { line-height: 1.6; text-wrap: pretty; }
.h-close-t b { font-weight: 600; }
.h-chart { margin: .5rem 0 0; display: grid; gap: .5rem; }
.h-chart svg { width: 100%; height: 16rem; display: block; overflow: visible; }
.h-chart figcaption { font-size: var(--t-s); color: var(--ink-72); line-height: 1.45; }
.h-chart .ax { font: 400 10.5px var(--mono); fill: var(--ink-56); }
.h-chart .grid { stroke: var(--ink-8); stroke-width: 1; }
.h-chart .pt { fill: var(--img); fill-opacity: .28; }
.h-chart .pt.v { fill: var(--vid); }
.h-chart .best { fill: none; stroke: var(--ink); stroke-width: 2; stroke-linejoin: round; }
.h-chart .bp { fill: var(--paper); stroke: var(--ink); stroke-width: 2; }
.h-chart .bl { font: 500 11px var(--sans); fill: var(--ink); paint-order: stroke; stroke: var(--paper); stroke-width: 3.5px; stroke-linejoin: round; }
.h-src { font-size: var(--t-xs); color: var(--ink-56); line-height: 1.5; }
/* the end: new metrics and recent challenges, two short lists */
.h-next { display: grid; gap: .9rem; margin-top: 1.6rem; padding-top: 1.6rem; border-top: 1px solid var(--ink-8); }
.h-next h2 { font-size: clamp(1.4rem, 1.15rem + 1vw, 1.9rem); letter-spacing: -.025em; }
.hn-cols { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 1.2rem 2rem; margin-top: .3rem; }
@media (max-width: 48rem) { .hn-cols { grid-template-columns: minmax(0, 1fr); } }
.hn-col h3 { font: 500 var(--t-xs)/1.2 var(--mono); letter-spacing: .08em; text-transform: uppercase; color: var(--fast); margin-bottom: .7rem; }
.hn-l { list-style: none; margin: 0; padding: 0; display: grid; gap: .85rem; }
.hn-h { display: flex; flex-wrap: wrap; align-items: baseline; gap: .15rem .6rem; font-size: var(--t-s); }
.hn-h time { font: 500 var(--t-xs)/1 var(--mono); color: var(--ink-56); min-width: 2.6rem; }
.hn-h b, .hn-h a { font: 600 1rem/1.25 var(--display); color: var(--ink); letter-spacing: -.01em; }
.hn-h a { text-decoration-color: var(--ink-16); }
.hn-h span { color: var(--ink-56); font-size: var(--t-xs); }
.hn-t { margin-top: .15rem; padding-left: 3.2rem; font-size: var(--t-s); line-height: 1.5; color: var(--ink-72); text-wrap: pretty; }
@media (max-width: 48rem) { .hn-t { padding-left: 0; } }
.hn-more { margin-top: .8rem; font: 500 var(--t-s)/1.3 var(--sans); }
.hn-more a { color: var(--ink-72); }
.h-fx { position: fixed; inset: 0; width: 100vw; height: 100vh; pointer-events: none; z-index: 15; }

@media (max-width: 48rem) {
  .hist { --tl-x: 1.05rem; }
  .h-ms { grid-template-columns: 2.1rem minmax(0, 1fr); }
  .h-ms > .h-dot { grid-column: 1; justify-self: start; margin-left: calc(var(--tl-x) - 7.5px); }
  .h-ms.bt > .h-dot { margin-left: calc(var(--tl-x) - 10.5px); }
  .h-ms > .h-card, .h-ms:nth-child(odd of .h-ms) > .h-card { grid-column: 2; justify-self: stretch; max-width: none; }
  .h-ms > .h-yr { display: none; }
  .h-era { text-align: left; margin-left: 2.1rem; padding-inline: 0; }
  .h-now-e { max-width: 12rem; }
  .h-now-p { max-width: 5rem; }
}
@media (prefers-reduced-motion: reduce) {
  .hs-box > img.hs-b { -webkit-mask-image: none; mask-image: none; opacity: var(--p); }
  .hs-edge { display: none; }
  .hist.js .rv:not(.in) { transform: none; }
  .hist.js .rv { transition: opacity .6s linear, filter .7s linear; }
  .h-hint::before { animation: none; }
}
@media print { .hist.js .rv:not(.in) { opacity: 1; filter: none; transform: none; } .h-now, .h-fx { display: none; } }
"""

JS = r"""
<script>
  /* History page: reveal, the line, the year bar, the scrubbed pictures, sparks for breakthroughs, the closing chart */
  (function () {
    var H = document.getElementById("history");
    if (!H) return;
    H.classList.add("js");
    var reduce = window.matchMedia && matchMedia("(prefers-reduced-motion: reduce)").matches;
    var rv = H.querySelectorAll(".rv");
    if ("IntersectionObserver" in window) {
      var io = new IntersectionObserver(function (es) {
        es.forEach(function (e) { if (e.isIntersecting) { e.target.classList.add("in"); io.unobserve(e.target); } });
      }, { rootMargin: "0px 0px -10% 0px", threshold: 0.12 });
      rv.forEach(function (el) { io.observe(el); });
    } else rv.forEach(function (el) { el.classList.add("in"); });

    var tl = document.getElementById("tl"), fill = document.getElementById("tl-fill");
    var ms = Array.prototype.slice.call(H.querySelectorAll(".h-ms"));
    var eras = Array.prototype.slice.call(H.querySelectorAll(".h-era"));
    var nowBar = document.getElementById("h-now");
    var yEl = document.getElementById("h-now-y"), eEl = document.getElementById("h-now-e"), pEl = document.getElementById("h-now-p");
    var scrubs = Array.prototype.slice.call(H.querySelectorAll(".hs:not(.hs-still)"));
    var shown = null, yShown = +(yEl && yEl.textContent) || 0, yAnim = 0;

    function yearTo(y) {
      if (!yEl || y === yShown) return;
      var a = yShown, b = y, t0 = performance.now();
      yShown = y;
      cancelAnimationFrame(yAnim);
      if (reduce || Math.abs(b - a) > 60) { yEl.textContent = b; return; }
      (function step(t) {
        var k = Math.min(1, (t - t0) / 420), e = 1 - Math.pow(1 - k, 3);
        yEl.textContent = Math.round(a + (b - a) * e);
        if (k < 1) yAnim = requestAnimationFrame(step);
      })(t0);
    }

    /* sparks: one fixed canvas, particles kept in page coordinates so a scroll during a burst keeps them on the dot */
    var cv = document.getElementById("h-fx"), cx = cv && cv.getContext && cv.getContext("2d"), parts = [], rings = [], fxOn = false;
    var DPR = 1;
    /* 03.12 (speed): the canvas gets its size at the first burst, not while the page loads (reading the window size then
       made the browser lay out the page early) */
    var sized = false;
    function size() { if (!cv) return; DPR = Math.min(2, window.devicePixelRatio || 1); cv.width = innerWidth * DPR; cv.height = innerHeight * DPR; sized = true; }
    window.addEventListener("resize", function () { if (fxOn) size(); else sized = false; });
    function css(v) { return getComputedStyle(document.documentElement).getPropertyValue(v).trim() || "#eb6834"; }
    function burst(r) {   /* r: the dot's rectangle, read by frame() with its other reads */
      if (!cx) return;
      if (!sized) size();
      var x = r.left + r.width / 2 + scrollX, y = r.top + r.height / 2 + scrollY;
      rings.push({ x: x, y: y, t: 0 });
      if (!reduce) {
        var cols = [css("--ours"), css("--ours"), css("--ink"), css("--ds-miore"), css("--ds-gopro"), css("--ds-reds_val")];
        for (var i = 0; i < 46; i++) {
          var a = Math.PI * 2 * i / 46 + Math.random() * .3, s = 1.6 + Math.random() * 3.4;
          parts.push({ x: x, y: y, px: x, py: y, vx: Math.cos(a) * s, vy: Math.sin(a) * s - .8, life: 55 + Math.random() * 35, t: 0,
            c: cols[i % cols.length], w: 1.1 + Math.random() * 1.4 });
        }
      }
      if (!fxOn) { fxOn = true; requestAnimationFrame(draw); }
    }
    function draw() {
      cx.setTransform(DPR, 0, 0, DPR, 0, 0);
      cx.clearRect(0, 0, innerWidth, innerHeight);
      var ox = scrollX, oy = scrollY;
      rings = rings.filter(function (g) {
        g.t += 1;
        var k = g.t / 48;
        if (k >= 1) return false;
        cx.beginPath(); cx.arc(g.x - ox, g.y - oy, 8 + 46 * Math.pow(k, .6), 0, Math.PI * 2);
        cx.strokeStyle = css("--ours"); cx.globalAlpha = (1 - k) * .55; cx.lineWidth = 2 * (1 - k) + .5; cx.stroke();
        return true;
      });
      parts = parts.filter(function (p) {
        p.t += 1;
        if (p.t > p.life) return false;
        p.px = p.x; p.py = p.y;
        p.vx *= .965; p.vy = p.vy * .965 + .07;
        p.x += p.vx; p.y += p.vy;
        var k = 1 - p.t / p.life;
        cx.globalAlpha = Math.max(0, k);
        cx.strokeStyle = p.c; cx.lineWidth = p.w; cx.lineCap = "round";
        cx.beginPath(); cx.moveTo(p.px - ox, p.py - oy); cx.lineTo(p.x - ox, p.y - oy); cx.stroke();
        return true;
      });
      cx.globalAlpha = 1;
      if (parts.length || rings.length) requestAnimationFrame(draw); else { fxOn = false; cx.clearRect(0, 0, innerWidth, innerHeight); }
    }

    var fired = new WeakSet(), ticking = false;
    var dots = ms.map(function (m) { return m.querySelector(".h-dot"); });
    function frame() {
      ticking = false;
      /* the dots light up where the dark segment ends (its bottom: the 55 % line, the line's top before it, its end after).
         03.12 (speed): every layout read first, then the writes; a class change between two reads made the browser
         recompute the page's style once per dot */
      var vh = innerHeight, mid = fill ? fill.getBoundingClientRect().bottom : vh * 0.55;
      var r = tl && fill ? tl.getBoundingClientRect() : null;
      var rs = dots.map(function (d) { return d.getBoundingClientRect(); });
      if (r) {
        var f = Math.max(0, Math.min(1, (mid - r.top) / Math.max(1, r.height)));
        if (pEl) pEl.style.transform = "scaleX(" + f.toFixed(4) + ")";
        if (nowBar) nowBar.classList.toggle("show", r.top < vh * 0.35 && r.bottom > vh * 0.45);
      }
      var cur = null;
      for (var i = 0; i < ms.length; i++) {
        var d = rs[i], on = d.top < mid;
        ms[i].classList.toggle("on", on);
        if (on) cur = ms[i];
        if (on && ms[i].classList.contains("bt") && !fired.has(ms[i]) && d.top > vh * 0.25) { fired.add(ms[i]); burst(d); }
      }
      if (cur && cur !== shown) {
        shown = cur;
        yearTo(+cur.getAttribute("data-year"));
        var era = null;
        for (var j = 0; j < eras.length; j++) if (eras[j].compareDocumentPosition(cur) & Node.DOCUMENT_POSITION_FOLLOWING) era = eras[j];
        if (era && eEl) { var h2 = era.querySelector("h2"); if (h2) eEl.textContent = h2.textContent; }
      }
    }
    function req() { if (!ticking) { ticking = true; requestAnimationFrame(frame); } }
    /* 03.12 (user: not tied to the scroll): a picture well in view plays by itself, a short look at the blurry input,
       then the wipe to the method's output with its PSNR counting up; out of view it resets, so coming back plays it
       again, and a click (or the round button) replays it. Reduced motion: a short cross-fade instead of the wipe */
    function setP(s, p) {
      s._box.style.setProperty("--p", p.toFixed(4));
      if (s._v) s._v.textContent = (s._a + (s._z - s._a) * p).toFixed(1);
      if (s._n) { var want = p > 0.5 ? s._l2 : s._l1; if (want && s._n.textContent !== want) s._n.textContent = want; }
    }
    function stop(s) { cancelAnimationFrame(s._raf); clearTimeout(s._t); }
    function play(s, delay) {
      stop(s);
      setP(s, 0);
      s.classList.remove("done");
      var dur = reduce ? 650 : 1900;
      s._t = setTimeout(function () {
        var t0 = performance.now();
        (function step(t) {
          var k = Math.min(1, Math.max(0, (t - t0) / dur)), e = k < .5 ? 4 * k * k * k : 1 - Math.pow(-2 * k + 2, 3) / 2;
          setP(s, e);
          if (k < 1) s._raf = requestAnimationFrame(step); else s.classList.add("done");
        })(t0);
      }, delay);
    }
    scrubs.forEach(function (s) {
      s._box = s.querySelector(".hs-box");
      s._a = +s.getAttribute("data-from"); s._z = +s.getAttribute("data-to");
      s._v = s.querySelector(".hs-v"); s._n = s.querySelector(".hs-n");
      s._l1 = (s.querySelector(".hs-l1") || {}).textContent; s._l2 = (s.querySelector(".hs-l2") || {}).textContent;
      setP(s, 0);
      s._box.addEventListener("click", function () { play(s, 120); });
      var re = s.querySelector(".hs-re");
      if (re) re.addEventListener("click", function (e) { e.stopPropagation(); play(s, 120); });
    });
    if ("IntersectionObserver" in window) {
      var io3 = new IntersectionObserver(function (es) {
        es.forEach(function (e) {
          var s = e.target.closest(".hs");
          if (e.intersectionRatio >= 0.55 && !s._seen) { s._seen = true; play(s, s.classList.contains("hs-hero") ? 700 : 450); }
          else if (e.intersectionRatio === 0 && s._seen) { s._seen = false; stop(s); setP(s, 0); s.classList.remove("done"); }
        });
      }, { threshold: [0, 0.55] });
      scrubs.forEach(function (s) { io3.observe(s._box); });
    } else scrubs.forEach(function (s) { setP(s, 1); s.classList.add("done"); });
    window.addEventListener("scroll", req, { passive: true });
    window.addEventListener("resize", req);
    req();   /* 03.12 (speed): the first look in the first frame, not while the scripts still run */

    /* the closing chart: the best GoPro PSNR among GoPro-trained checkpoints published up to each year, from DBIS.rows */
    function chart() {
      var svg = document.getElementById("h-chart");
      if (!svg || !window.DBIS) return;
      var pts = [];
      DBIS.rows.forEach(function (r) {
        var c = r.gopro_trained && r.s.gopro;
        if (c && c.ok && c.psnr != null && r.year) pts.push({ y: r.year, v: c.psnr, n: r.name, task: r.task });
      });
      if (!pts.length) return;
      var W = svg.clientWidth || 600, Hh = svg.clientHeight || 256, L = 40, R = 16, T = 14, B = 26;
      var y0 = Math.min.apply(null, pts.map(function (p) { return p.y; })), y1 = Math.max.apply(null, pts.map(function (p) { return p.y; }));
      var vs = pts.map(function (p) { return p.v; }).sort(function (a, b) { return a - b; });
      var v0 = Math.floor(vs[Math.floor(vs.length * .04)]), v1 = Math.ceil(vs[vs.length - 1] + .2);
      var X = function (y) { return L + (y - y0 + .5) / (y1 - y0 + 1) * (W - L - R); };
      var Y = function (v) { return T + (1 - (Math.max(v, v0) - v0) / (v1 - v0)) * (Hh - T - B); };
      var NS = "http://www.w3.org/2000/svg", el = function (t, a, txt) { var e = document.createElementNS(NS, t); for (var k in a) e.setAttribute(k, a[k]); if (txt != null) e.textContent = txt; return e; };
      svg.setAttribute("viewBox", "0 0 " + W + " " + Hh);
      svg.replaceChildren();
      for (var v = Math.ceil(v0); v <= v1; v += 2) { svg.append(el("line", { class: "grid", x1: L, x2: W - R, y1: Y(v), y2: Y(v) })); svg.append(el("text", { class: "ax", x: L - 8, y: Y(v) + 3.5, "text-anchor": "end" }, v)); }
      for (var y = y0; y <= y1; y++) if ((y - y0) % (W < 520 ? 2 : 1) === 0) svg.append(el("text", { class: "ax", x: X(y), y: Hh - 6, "text-anchor": "middle" }, y));
      pts.forEach(function (p, i) { svg.append(el("circle", { class: "pt" + (p.task === "video" ? " v" : ""), cx: (X(p.y) + ((i * 37) % 17 - 8) * (W - L - R) / (y1 - y0 + 1) / 40).toFixed(1), cy: Y(p.v).toFixed(1), r: 2.6 })); });
      var best = [], top = -1, d = "";
      for (var yy = y0; yy <= y1; yy++) {
        var b = null;
        pts.forEach(function (p) { if (p.y <= yy && (!b || p.v > b.v)) b = p; });
        if (b && b.v > top) { top = b.v; best.push({ y: yy, v: b.v, n: b.n }); } else if (b) best.push({ y: yy, v: top, n: null });
      }
      best.forEach(function (p, i) { d += (i ? " L" : "M") + X(p.y).toFixed(1) + " " + Y(p.v).toFixed(1); });
      var path = el("path", { class: "best", d: d });
      svg.append(path);
      best.forEach(function (p) { if (p.n) { svg.append(el("circle", { class: "bp", cx: X(p.y), cy: Y(p.v), r: 4 })); svg.append(el("text", { class: "bl", x: X(p.y) + 7, y: Y(p.v) - 7 }, p.n)); } });
      if (!reduce && path.getTotalLength) {
        var len = path.getTotalLength();
        path.style.strokeDasharray = len; path.style.strokeDashoffset = len;
        var io2 = new IntersectionObserver(function (es) { if (es[0].isIntersecting) { path.style.transition = "stroke-dashoffset 2.2s cubic-bezier(.3,.6,.2,1)"; path.style.strokeDashoffset = 0; io2.disconnect(); } }, { threshold: .4 });
        io2.observe(svg);
      }
      /* the question of the title, from the same rows: does the GoPro rank say anything about real blur (BSD)? */
      var sv = document.getElementById("h-solved");
      if (sv) {
        var pr = [];
        DBIS.rows.forEach(function (r) { var g = r.gopro_trained && r.s.gopro, b2 = r.gopro_trained && r.s.bsd2; if (g && b2 && g.ok && b2.ok && g.psnr != null && b2.psnr != null) pr.push([g.psnr, b2.psnr]); });
        var rank = function (a) { var o = a.map(function (v, i) { return [v, i]; }).sort(function (p, q) { return p[0] - q[0]; }), r = []; o.forEach(function (p, i) { r[p[1]] = i; }); return r; };
        var ra = rank(pr.map(function (p) { return p[0]; })), rb = rank(pr.map(function (p) { return p[1]; })), n = pr.length, s2 = 0;
        for (var q = 0; q < n; q++) s2 += Math.pow(ra[q] - rb[q], 2);
        var PL = window.__DBIS_PAYLOAD; if (!PL) { try { PL = JSON.parse(document.getElementById("payload").textContent); } catch (x) { PL = {}; } }
        var rho = 1 - 6 * s2 / (n * (n * n - 1)), inp = (PL.input || {}).bsd2;
        var below = inp == null ? null : pr.filter(function (p) { return p[1] < inp; }).length;
        sv.textContent = sv.getAttribute("data-tpl").replace("{rho}", (rho < 0 ? "−" : "") + Math.abs(rho).toFixed(2)).replace("{n}", n).replace("{below}", below == null ? "?" : below);
      }
    }
    /* 03.12 (speed): the closing chart is drawn when it comes near the screen, by the resize observer's first call (it was
       drawn twice on load, once directly and once by that call) */
    var hc = document.getElementById("h-chart");
    var startChart = function () {
      if ("ResizeObserver" in window) { var lastW = 0; new ResizeObserver(function () { var w = hc.clientWidth; if (Math.abs(w - lastW) > 8) { lastW = w; chart(); } }).observe(hc); }
      else chart();
    };
    if (hc && "IntersectionObserver" in window) {
      var cio = new IntersectionObserver(function (es) { if (es.some(function (e) { return e.isIntersecting; })) { cio.disconnect(); startChart(); } }, { rootMargin: "1500px 0px" });
      cio.observe(hc);
    } else startChart();
  })();
</script>
"""

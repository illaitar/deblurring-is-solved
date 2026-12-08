"""pages.py: the site as a home page and three pages (Benchmarks, Visualizations, Download), made from the one built page.

    import pages
    for name, html in pages.split(page).items():     # index.html, benchmarks.html, visualizations.html, download.html
        (docs / name).write_text(html, encoding="utf-8")

tools/build_site.py builds one page with every section (site/template.html) and calls split() on it. Every page is that
page with: the header links replaced by the three pages (the current one marked), in-page links pointed at the page that
now holds the section, a head with the page's title, line and links, and a stylesheet that shows only the page's
sections in its order. The home page keeps the title, authors and method cloud, and gets the subtitle, the problem,
"We do" and the three doors (a picture, the title, one line, the same three links as the page head). Moving between
pages: the bar stays and the door title grows into the page title (cross-document view transitions; other browsers
simply load the page). Links to the old one-page sections (#dbis, #methods, ...) are sent on to their page.
"""
import json
import re

import demo as DEMO          # 05.12: the Try it page (tools/demo.py, data in site/demo/)
import history as HISTORY    # 03.12: the History page (tools/history.py, data in site/history/)

# section -> the page that holds it
PAGES = {
    "top": "index.html", "data": "visualizations.html", "methods": "benchmarks.html", "protocol": "benchmarks.html",
    "analysis": "benchmarks.html", "metrics": "benchmarks.html", "sets": "benchmarks.html", "leaderboard": "benchmarks.html", "pareto": "benchmarks.html", "pairs": "visualizations.html",
    "method": "visualizations.html", "frames": "visualizations.html", "anatomy": "visualizations.html",
    "dbis": "download.html", "start": "download.html", "history": "history.html", "demo": "demo.html",
}
# 03.12: pages with a head but no door on the home page (the History page): key, title, line, links
HEADS = {
    "history.html": ("hist", "History",
                     "Eighty years of turning a blurry photograph back into a sharp one, from Wiener's filter to the networks of this benchmark.",
                     [("Inverting a known blur", "#era-classical"), ("Blind deconvolution", "#era-blind"),
                      ("Learning to deblur", "#era-learned"), ("Is it solved?", "#h-close")]),
    # 05.12: the Try it page (tools/demo.py)
    "demo.html": ("demo", "Try it",
                  "Deblur your own photo with NAFNet-64. The network runs on your graphics card inside the browser, and the photo never leaves your computer.",
                  [("Deblur a photo", "#demo-app"), ("Which model", "#demo-models"), ("How it works", "#demo-how")]),
}
# pages that exist only when their data does (site/history/history.json, site/demo/models.json)
OPTIONAL = {"history.html": HISTORY.load, "demo.html": DEMO.load}

# the door on the home page and the head of the page it opens: key, title, line, links
DOOR = {
    "benchmarks.html": ("bench", "Benchmarks",
                        "Every released checkpoint on 8 test sets: the Pareto front, the leaderboard, the protocol and the metrics.",
                        [("Pareto front", "#pareto"), ("Leaderboard", "#leaderboard"), ("Protocol", "#protocol"), ("Metrics", "#metrics")]),
    "visualizations.html": ("vis", "Visualizations",
                            "Two methods on the same frames, how the networks are built, and what the test sets are like.",
                            [("Side by side", "#frames"), ("Anatomy", "#anatomy"), ("Datasets", "#data")]),
    "download.html": ("dl", "Download",
                      "dbis and dbisf weights in plain PyTorch, one call for every model, and how to start.",
                      [("Install the package", "#dl-pkg"), ("Raw weights", "#dl-raw"), ("All models", "#dbc-top")]),
}
FIG = {
    "benchmarks.html": '<svg class="door-pareto" id="door-pareto" aria-hidden="true" focusable="false"></svg>',
    "visualizations.html": '<img src="collage/gopro_door.webp" width="1136" height="320" alt="Blurry test frames of GoPro" loading="lazy" decoding="async">',   # 03.12: small copy (build_site.py)
    "download.html": ('<pre class="code"><code><span class="c"># every model the same way</span>\nimport dbis\n'
                      'net = dbis.load("dbisf-Turtle")\nout = net.restore(frames)</code></pre>'),
}

# the head of the Benchmarks page: the protocol as one paragraph, its key words in orange; the counts come from the
# Methods block of the built page (hidden on every page now)
BENCH_LEDE = ('<em>{m} methods</em>, {c} released checkpoints and {v} variants, all through <em>one harness</em>: '
              'whole frame, batch 1, <em>every frame</em> of <em>8 test sets</em> scored on 8-bit outputs with '
              '<em>10 metrics</em>, RealBlur after the <em>official ECC alignment</em>, latency per '
              '<em>720p frame on one A100</em>.')
BENCH_CSS = """
#sets > .sh { display: none; }
main > #sets { padding-top: 1rem; }
#sets > .tabs { order: 1; } #sets > .controls { order: 2; } #sets > #pareto { order: 3; }
#sets > #leaderboard { order: 4; } #sets > .dcard { order: 5; }
#protocol > .chips2 { display: none; }
/* 03.12 (speed): below the first screen, laid out only when they come near it (the leaderboard alone is ~8,000 boxes) */
#lb-panel { content-visibility: auto; contain-intrinsic-size: auto 2400px; }
main > #protocol, main > #metrics, #sets > .dcard { content-visibility: auto; contain-intrinsic-size: auto 1400px; }
"""
TAGLINE = '\n    <p class="tagline">Universal Deblurring Framework</p>'
PROBLEM = '<p class="lede problem">Deblurring papers mostly use the old GoPro dataset, different implementations and different metrics.</p>'
WEDO = ('\n    <div class="wedo"><h2 class="wedo-h">We do</h2><ul>'
        '<li><em>Pure PyTorch</em> code</li>'
        '<li>Much <em>smaller weights</em>, with <em>parity</em> in results</li>'
        '<li>Performance tweaks: <em>up to {mx}&times; faster</em>, {md}&times; on median</li>'
        '<li>A <em>unified protocol</em>: 8 test sets, 10 metrics, one GPU</li></ul></div>')

# phones get their own cloud: three rows of names that drift sideways (every method fits in ~8rem), same colours, the
# front in bold, the same caption walking over the front; static and swipeable with "reduce motion"
MCLOUD = ('\n    <div class="mcloud" id="mcloud"><div class="mc-rows" id="mc-rows" aria-hidden="true"></div>'
          '<p class="cloud-cap" id="mc-cap" aria-live="off"></p></div>')
MSCRIPT = """
<script>
  /* phone cloud: the names of the desktop cloud (best GoPro-trained variant per method, GoPro PSNR rank -> size),
     dealt round-robin into three rows that drift in turn left and right; the front lights up in turn as above */
  (function () {
    var box = document.getElementById("mcloud"), rows = document.getElementById("mc-rows"), cap = document.getElementById("mc-cap");
    if (!box || !rows || !window.DBIS || !dbisShown(box) || !matchMedia("(max-width: 40rem)").matches) return;   /* 03.12: phones on the home page only */
    var best = {};
    DBIS.rows.forEach(function (r) {
      var c = r.gopro_trained && r.s.gopro;
      if (!c || !c.ok || c.psnr == null) return;
      var b = best[r.name];
      if (!b || c.psnr > b.psnr) best[r.name] = { name: r.name, psnr: c.psnr, ms: r.ms, task: r.task };
    });
    var items = Object.keys(best).map(function (k) { return best[k]; }).sort(function (a, b) { return b.psnr - a.psnr; });
    var front = [], top = -1, inFront = {};
    items.filter(function (i) { return i.ms; }).sort(function (a, b) { return a.ms - b.ms; })
      .forEach(function (i) { if (i.psnr > top) { front.push(i); top = i.psnr; } });
    front.forEach(function (i) { inFront[i.name] = 1; });
    var ms = function (v) { return v == null ? "?" : v < 100 ? v.toFixed(1) + " ms" : v < 1000 ? Math.round(v) + " ms" : (v / 1000).toFixed(1) + " s"; };
    var reduce = window.matchMedia && matchMedia("(prefers-reduced-motion: reduce)").matches;
    var R = 3, n = items.length, tracks = [];
    for (var r = 0; r < R; r++) {
      var row = document.createElement("div"), tr = document.createElement("div");
      row.className = "mc-row"; tr.className = "mc-track" + (r % 2 ? " rev" : "");
      row.append(tr); rows.append(row); tracks.push(tr);
    }
    function name(it, i, copy) {
      var el = document.createElement("span");
      el.textContent = it.name;
      el.dataset.n = it.name;
      el.style.setProperty("--fs", (inFront[it.name] ? Math.max(17, 13 + 9 * Math.pow(1 - i / Math.max(1, n - 1), 2))
        : 12.5 + 8 * Math.pow(1 - i / Math.max(1, n - 1), 2)).toFixed(1) + "px");
      el.style.setProperty("--c", it.task === "video" ? "var(--vid)" : "var(--img)");
      if (inFront[it.name]) el.className = "front";
      if (copy) el.setAttribute("aria-hidden", "true");
      el.addEventListener("click", function () { hold = Date.now(); light(it); });
      return el;
    }
    items.forEach(function (it, i) { tracks[i % R].append(name(it, i, false)); });
    /* a second copy of each row makes the drift seamless (the track moves by half its width) */
    if (!reduce) tracks.forEach(function (tr) {
      Array.prototype.slice.call(tr.children).forEach(function (el) {
        var it = best[el.dataset.n]; tr.append(name(it, items.indexOf(it), true));
      });
    });
    function speed() {
      tracks.forEach(function (tr, r) {
        if (tr.scrollWidth > 0) tr.style.setProperty("--t", (tr.scrollWidth / 2 / (22 + 5 * r)).toFixed(1) + "s");
      });
    }
    speed();
    if (document.fonts && document.fonts.ready) document.fonts.ready.then(speed);
    window.addEventListener("resize", speed);
    var cur = null, pend = null, hold = 0;
    function light(it) {
      if (cur === it.name) return;
      cur = it.name;
      clearTimeout(pend);
      var d = box.classList.contains("hl") ? 400 : 0;
      rows.querySelectorAll(".on").forEach(function (e) { e.classList.remove("on"); });
      box.classList.add("hl");
      if (d) cap.classList.add("out");
      pend = setTimeout(function () {
        rows.querySelectorAll("span").forEach(function (e) { if (e.dataset.n === it.name) e.classList.add("on"); });
        cap.replaceChildren(DBIS.h("b", {}, it.name), (inFront[it.name] ? " is on the GoPro Pareto front: " : ": ")
          + it.psnr.toFixed(2) + " dB at " + ms(it.ms) + " per 720p frame" + (inFront[it.name] ? "" : ", not on the front"));
        cap.classList.remove("out");
      }, d);
    }
    var idx = 0;
    function tick() {
      if (box.offsetParent === null || document.hidden || Date.now() - hold < 6000 || !front.length) return;
      /* the next name of the front that is on screen now (rows drift, so a lit name off screen would light nothing) */
      var W = document.documentElement.clientWidth, pick = null;
      for (var k = 0; k < front.length && !pick; k++) {
        var f = front[(idx + k) % front.length];
        rows.querySelectorAll("span").forEach(function (e) {
          if (pick || e.dataset.n !== f.name) return;
          var b = e.getBoundingClientRect();
          var c = (b.left + b.right) / 2;
          if (c > W * .22 && c < W * .78) pick = f;
        });
        if (pick) idx += k;
      }
      if (pick) { light(pick); idx++; return; }
      /* none of the front on screen: light the name nearest the middle instead (its caption says it is off the front) */
      var bestD = 1e9;
      rows.querySelectorAll("span").forEach(function (e) {
        var b = e.getBoundingClientRect(), d = Math.abs((b.left + b.right) / 2 - W / 2);
        if (d < bestD && e.dataset.n !== cur) { bestD = d; pick = best[e.dataset.n]; }
      });
      if (pick) light(pick);
    }
    if ("IntersectionObserver" in window) new IntersectionObserver(function (es) { box.classList.toggle("off", !es[0].isIntersecting); }).observe(box);
    tick();
    setInterval(tick, reduce ? 6000 : 2400);
  })();
</script>
"""
DSCRIPT = """
<script>
  /* the Benchmarks door: every method's best GoPro-trained variant, GoPro PSNR against latency (log), the Pareto front as a step line */
  (function () {
    var svg = document.getElementById("door-pareto");
    if (!svg || !window.DBIS) return;
    var best = {};
    DBIS.rows.forEach(function (r) {
      var c = r.gopro_trained && r.s.gopro;
      if (!c || !c.ok || c.psnr == null || !r.ms) return;
      var b = best[r.name];
      if (!b || c.psnr > b.psnr) best[r.name] = { psnr: c.psnr, ms: r.ms, task: r.task };
    });
    var pts = Object.keys(best).map(function (k) { return best[k]; });
    var front = [], top = -1;
    pts.slice().sort(function (a, b) { return a.ms - b.ms; }).forEach(function (p) { if (p.psnr > top) { front.push(p); top = p.psnr; } });
    var NS = "http://www.w3.org/2000/svg";
    function el(t, a) { var e = document.createElementNS(NS, t); Object.keys(a).forEach(function (k) { e.setAttribute(k, a[k]); }); return e; }
    var col = function (p) { return p.task === "video" ? "var(--vid)" : "var(--img)"; };
    function draw() {
      var W = svg.clientWidth, H = svg.clientHeight;
      if (W < 40 || H < 40 || !pts.length) return;
      svg.setAttribute("viewBox", "0 0 " + W + " " + H);
      svg.replaceChildren();
      var lx = pts.map(function (p) { return Math.log10(p.ms); });
      var x0 = Math.min.apply(null, lx), x1 = Math.max.apply(null, lx);
      var ys = pts.map(function (p) { return p.psnr; }).sort(function (a, b) { return a - b; });
      var y0 = ys[Math.floor(ys.length * .08)], y1 = ys[ys.length - 1];
      var L = 14, R = 14, T = 22, B = 24;
      var X = function (m) { return (L + (Math.log10(m) - x0) / (x1 - x0) * (W - L - R)).toFixed(1); };
      var Y = function (v) { return (T + (1 - (Math.max(v, y0) - y0) / (y1 - y0)) * (H - T - B)).toFixed(1); };
      /* the weakest 8 % stay out of the picture instead of piling up on its lower edge */
      pts.forEach(function (p) { if (p.psnr >= y0) svg.append(el("circle", { cx: X(p.ms), cy: Y(p.psnr), r: 2.4, style: "fill:" + col(p) + ";fill-opacity:.4" })); });
      var d = "";
      front.forEach(function (p, i) { d += i ? " H" + X(p.ms) + " V" + Y(p.psnr) : "M" + X(p.ms) + " " + Y(p.psnr); });
      svg.append(el("path", { d: d, style: "fill:none;stroke:var(--ink);stroke-width:1.5;stroke-linejoin:round" }));
      front.forEach(function (p) { svg.append(el("circle", { cx: X(p.ms), cy: Y(p.psnr), r: 3.2, style: "fill:" + col(p) + ";stroke:var(--paper);stroke-width:1.5" })); });
      var a = el("text", { x: L, y: 13 }), b = el("text", { x: W - R, y: H - 8, "text-anchor": "end" });
      a.textContent = "PSNR on GoPro"; b.textContent = "ms per 720p frame";
      svg.append(a, b);
    }
    draw();
    if ("ResizeObserver" in window) new ResizeObserver(draw).observe(svg); else window.addEventListener("resize", draw);
  })();
</script>
"""

BASE = """
main#top { display: flex; flex-direction: column; }   /* so each page can order its sections */
main#top > * { min-width: 0; }
.bar nav a[aria-current="page"] { color: var(--ink); font-weight: 600; }
/* the home text: a real subtitle, then the problem, then "We do" as a plain list with the words that carry it in orange */
.tagline { font: 600 clamp(1.25rem, 1.05rem + .9vw, 1.7rem)/1.2 var(--display); letter-spacing: -.02em; color: var(--ink);
  text-wrap: balance; }
.hero-main .problem { max-width: 34rem; }
.wedo { display: grid; gap: .45rem; }
.wedo-h { font: 600 1.15rem/1.2 var(--display); letter-spacing: -.01em; color: var(--ink); }
.wedo ul { margin: 0; padding-left: 1.25rem; display: grid; gap: .25rem; font-size: 1.1rem; line-height: 1.45; color: var(--ink); }
.wedo li::marker { color: var(--ink-40); }
/* the orange of our versions, its darker shade (4.7:1 on white) */
.wedo em { font-style: normal; font-weight: 600; color: var(--fast); white-space: nowrap; }
/* phone cloud (the desktop cloud scatters ~100 names over 17rem there): three drifting rows, edge to edge */
.mcloud { display: none; }
@media (max-width: 40rem) {
  .hero .cloud { display: none; }
  .mcloud { display: grid; gap: .6rem; min-width: 0; margin-left: calc(-1 * max(16px, env(safe-area-inset-left, 0px)));
    margin-right: calc(-1 * max(16px, env(safe-area-inset-right, 0px))); }
  .mcloud .cloud-cap { position: static; min-height: 2.9rem; padding-left: max(16px, env(safe-area-inset-left, 0px));
    padding-right: max(16px, env(safe-area-inset-right, 0px)); }
}
.mc-rows { display: grid; gap: .15rem; }
.mc-row { overflow: hidden; -webkit-mask-image: linear-gradient(90deg, transparent, #000 7%, #000 93%, transparent);
  mask-image: linear-gradient(90deg, transparent, #000 7%, #000 93%, transparent); }
.mc-track { display: flex; align-items: baseline; width: max-content; animation: mc-x var(--t, 60s) linear infinite; }
.mc-track.rev { animation-direction: reverse; }
.mcloud.off .mc-track { animation-play-state: paused; }
@keyframes mc-x { to { transform: translateX(-50%); } }
.mc-track > span { padding: .1rem .55rem; white-space: nowrap; font: 500 var(--fs)/1.25 var(--display); letter-spacing: -.01em;
  color: var(--c); opacity: .55; cursor: pointer; transition: opacity .6s cubic-bezier(.45, 0, .55, 1); }
.mc-track > span.front { font-weight: 600; opacity: .85; }
.mcloud.hl .mc-track > span { opacity: .28; }
.mcloud.hl .mc-track > span.on { opacity: 1; }
@media (prefers-reduced-motion: reduce) {
  .mc-track { animation: none; }
  .mc-row { overflow-x: auto; scrollbar-width: none; }
  .mc-row::-webkit-scrollbar { display: none; }
}
/* the top bar on phones and tablets: the page links take a row of their own under the wordmark
   (05.12: up to 64rem, since five pages no longer fit beside the wordmark there and the last one scrolled out of sight) */
@media (max-width: 64rem) {
  .bar .wrap { flex-wrap: wrap; height: auto; row-gap: .1rem; padding-block: .6rem .5rem; }
  .bar nav { order: 3; width: 100%; gap: .05rem 1.15rem; flex-wrap: wrap; overflow: visible; }   /* 03.12: four pages; long languages wrap */
  .bar nav a { font-size: .9rem; padding-block: .3rem; }
}
/* the bar stays on screen in every browser (sticky fails in some phone browsers): fixed, the page starts below it;
   --bar-h is its measured height (two rows on phones), set by the script right after the bar */
.bar { position: fixed; top: 0; left: 0; right: 0; padding-top: env(safe-area-inset-top, 0px); }
body { padding-top: var(--bar-h, 3.5rem); }
html { scroll-padding-top: calc(var(--bar-h, 3.5rem) + 1rem); }
@media (max-width: 64rem) { body { padding-top: var(--bar-h, 5.8rem); } html { scroll-padding-top: calc(var(--bar-h, 5.8rem) + 1rem); } }
/* doors: one pattern for all three. A picture of what is inside, the title with an arrow (the whole door is the link),
   one line, then the same row of three links into the page */
.doors { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 1rem; padding-block: 1.5rem 1rem; }
.door { position: relative; display: grid; grid-template-rows: auto auto 1fr auto; gap: .45rem; padding: .7rem .7rem 1.05rem;
  border-radius: 18px; background: var(--paper-2); transition: box-shadow .25s var(--ease); min-width: 0; }
.door:hover { box-shadow: inset 0 0 0 1px var(--ink-16); }
.door:has(.door-a:focus-visible) { outline: 2px solid var(--focus); outline-offset: 2px; }
.door-a:focus-visible { outline: none; }
.door-fig { height: 9.5rem; border-radius: 12px; background: var(--paper); overflow: hidden; margin-bottom: .5rem; }
.door-fig > img { display: block; width: 100%; height: 100%; object-fit: cover; object-position: 0 0; transition: scale .6s var(--ease); }
.door:hover .door-fig > img { scale: 1.04; }
.door-fig > svg { display: block; width: 100%; height: 100%; }
.door-pareto text { font: 400 9.5px var(--mono); fill: var(--ink-56); }
.door-fig > pre.code { height: 100%; display: flex; flex-direction: column; justify-content: center; background: none; border-radius: 0;
  padding: .9rem 1.1rem; font-size: .78rem; line-height: 1.7; white-space: pre; overflow: hidden; }
.door-fig > pre.code .c { color: var(--ink-56); }
.door-t { margin: 0; padding-inline: .45rem; font: 600 var(--t-h2)/1.15 var(--display); letter-spacing: -.02em; }
.door-a { color: var(--ink); text-decoration: none; display: inline-flex; align-items: baseline; gap: .5rem; width: fit-content; }
.door-a::after { content: ""; position: absolute; inset: 0; border-radius: 18px; }
.door-a .arr { font-weight: 400; color: var(--ink-40); transition: translate .25s var(--ease), color .25s var(--ease); }
.door:hover .door-a .arr { translate: .3rem 0; color: var(--ink); }
.door-d { padding-inline: .45rem; color: var(--ink); font-size: var(--t-s); line-height: 1.5; }
.door-links { list-style: none; margin: 0; padding: 0; display: flex; flex-wrap: wrap; gap: .35rem 1.3rem; font: 500 var(--t-s)/1.3 var(--sans); }
.door .door-links { margin: .3rem .45rem 0; padding-top: .8rem; border-top: 1px solid var(--ink-8); }
.door-links a { position: relative; z-index: 1; color: var(--ink-72); text-decoration: none; }
.door-links a:hover { color: var(--ink); text-decoration: underline; text-decoration-color: var(--ink-40); }
@media (max-width: 60rem) { .doors { grid-template-columns: minmax(0, 1fr); } .door-fig { height: 8rem; } }
/* the head of every page: the door's title, line and links again */
.pagehead { padding-block: clamp(2.25rem, 5vw, 3.5rem) .25rem; display: grid; gap: .75rem; }
.pagehead h1 { font: 700 clamp(2.2rem, 1.5rem + 2.8vw, 3.4rem)/1 var(--display); letter-spacing: -.035em; width: fit-content; }
.pagehead .lede { max-width: 40rem; }
.pagehead .door-links { font-size: 1rem; gap: .4rem 1.6rem; }
.pagehead .lede { max-width: 46rem; }
.pagehead .lede em { font-style: normal; font-weight: 600; color: var(--fast); }
/* the method cloud beside the text is as tall as the text, title to the last line of the list */
@media (min-width: 60.01rem) {
  .hero { align-items: stretch; }
  .hero > .cloud { height: auto; min-height: 22rem; }
}
.sh .k { display: none; }   /* the 01-06 numbers belonged to the one long page */
/* moving between pages: the bar stays, the door title grows into the page title, the rest cross-fades */
@view-transition { navigation: auto; }
.bar { view-transition-name: bar; }
::view-transition-group(*) { animation-duration: .38s; animation-timing-function: cubic-bezier(.25, .1, .25, 1); }
@media (prefers-reduced-motion: reduce) { ::view-transition-group(*), ::view-transition-old(*), ::view-transition-new(*) { animation: none !important; } }
"""
SECTIONS = ["hero", "why", "doors", "data", "methods", "protocol", "sets", "metrics", "pairs", "method", "frames", "dbis", "start", "history", "demo"]
SEL = {"hero": ".hero", "why": ".why", "doors": "#doors"}
PLAN = {   # page -> the sections it shows, in this order, and its own rules
    "index.html": (["hero", "doors"], ""),
    "benchmarks.html": (["sets", "protocol", "metrics"], BENCH_CSS),
    "visualizations.html": (["frames", "dbis", "data"], "#dbis > :not(#anatomy) { display: none; }"),
    # 08.12: the paper's BibTeX (the Cite step of Get started) at the end of Download
    "download.html": (["dbis", "start"], "#anatomy { display: none; } #dbis > pre.code { display: none; } #dbis > .sh { display: none; }"
                      " #start > .sh { display: none; } #start .step:not(.cite) { display: none; } #start .steps { grid-template-columns: 1fr; }"),
    "history.html": (["history"], HISTORY.CSS),     # 03.12: its section is added to this page only
    "demo.html": (["demo"], DEMO.CSS),              # 05.12: likewise
}
BARH = """
<script>(function () { var b = document.querySelector("header.bar"); if (!b) return;
  var set = function () { document.documentElement.style.setProperty("--bar-h", b.offsetHeight + "px"); }; set();
  if ("ResizeObserver" in window) new ResizeObserver(set).observe(b); else window.addEventListener("resize", set); })();</script>
"""
REDIRECT = """<script>
  /* links to the old one-page site (README, papers, model cards) point at #section: send them on to its page */
  (function () { var m = %s, h = location.hash.slice(1); if (m[h] && m[h] !== "index.html") location.replace(m[h] + "#" + h); })();
</script>
"""


def _span(s, i):
    """(start, end) of the element whose start tag begins at i, nested tags of the same name counted."""
    tag = re.match(r"<([a-zA-Z0-9]+)", s[i:]).group(1)
    depth, pos = 0, i
    pat = re.compile(r"<(/?)" + tag + r"\b[^>]*>")
    for m in pat.finditer(s, i):
        depth += -1 if m.group(1) else 1
        if depth == 0:
            return i, m.end()
    raise SystemExit(f"pages.py: <{tag}> at {i} is never closed")


def _prune(p, name, show):
    """03.12 (speed): the download catalog (#dbis, ~350 KB of HTML) only on the pages that show it; Visualizations
    keeps its Anatomy part. Hidden sections cost nothing to see but everything to download and parse."""
    i = p.find('<section class="wrap sec" id="dbis"')
    if i < 0 or ("dbis" in show and name == "download.html"):
        return p
    a, b = _span(p, i)
    head_end = p.index(">", a) + 1
    keep = ""
    if "dbis" in show:                                       # Visualizations: the anatomy of the networks only
        j = p.find('id="anatomy"', a, b)
        if j >= 0:
            k = p.rfind("<", a, j)
            keep = p[slice(*_span(p, k))]
    return p[:head_end] + keep + "</section>" + p[b:]


def _need(cond, what):
    if not cond:
        raise SystemExit(f"pages.py: the built page has no {what}; site/template.html changed, update tools/pages.py")


def _links(page, here):
    out = []
    for label, h in (DOOR.get(page) or HEADS[page])[3]:
        if h.startswith("http"):
            out.append(f'<li><a href="{h}" target="_blank" rel="noopener">{label}&nbsp;&nearr;</a></li>')
        else:
            out.append(f'<li><a href="{"" if here else page}{h}">{label}</a></li>')
    return '<ul class="door-links">' + "".join(out) + "</ul>"


HIDE = {"download.html": ["anatomy"]}   # parts hidden inside a shown section by the page's own rules (PLAN)
SHOWN = """<script>
  /* 03.12 (speed): is a part of the one-page site shown on this page? From the page's own list, not from layout: asking
     the layout (getClientRects) while the page is still being built made the browser lay out the whole page several times */
  window.DBIS_SHOW = %s; window.DBIS_HIDE = %s;
  window.dbisShown = function (e) {
    e = typeof e === "string" ? document.getElementById(e) : e;
    if (!e) return false;
    for (var a = e; a; a = a.parentElement) {
      if (a.id && DBIS_HIDE.indexOf(a.id) >= 0) return false;
      var p = a.parentElement;
      if (p && p.tagName === "MAIN") return DBIS_SHOW.indexOf(a.id || (a.classList.contains("hero") ? "hero" : a.classList.contains("why") ? "why" : "")) >= 0;
    }
    return true;
  };
</script>"""


def _css(show, extra, name=""):
    rules = []
    for k in SECTIONS:
        sel = SEL.get(k, f"#{k}")
        rules.append(f"main > {sel} {{ order: {show.index(k)}; }}" if k in show else f"main > {sel} {{ display: none; }}")
    return ("<style>" + BASE + "\n".join(rules) + "\n" + extra + "</style>\n"
            + SHOWN % (json.dumps(show), json.dumps(HIDE.get(name, []))))


def split(page, facts=None):
    """The built one-page site -> {file name: full HTML document} for the home page and the three pages."""
    s = page
    for k, pg in PAGES.items():
        if pg not in OPTIONAL:
            _need(f'id="{k}"' in s, f'section id="{k}" (for {pg})')
    # 1. header: the wordmark goes home, the links are the three pages
    nav = re.search(r'(<header class="bar">.*?)<nav aria-label="Sections">.*?</nav>', s, re.S)
    _need(nav, "section nav in the bar")
    s = (s[:nav.start()] + nav.group(1) + '<nav aria-label="Pages">\n      <a href="benchmarks.html">Benchmarks</a>\n'
         '      <a href="visualizations.html">Visualizations</a>\n      <a href="download.html">Download</a>\n'
         + ('      <a href="history.html">History</a>\n' if HISTORY.load() else "")
         + ('      <a href="demo.html">Try it</a>\n' if DEMO.load() else "") + '    </nav>' + s[nav.end():])
    _need('<a class="mark" href="#top" translate="no">' in s, "wordmark link")
    s = s.replace('<a class="mark" href="#top" translate="no">', '<a class="mark" href="index.html" translate="no">', 1)
    # 2. in-page links -> the page that holds the section
    s = re.sub(r'href="#([a-z0-9-]+)"', lambda m: f'href="{PAGES[m.group(1)]}#{m.group(1)}"' if m.group(1) in PAGES else m.group(0), s)
    s = re.sub(r'href: "#([a-z0-9-]+)"', lambda m: f'href: "{PAGES[m.group(1)]}#{m.group(1)}"' if m.group(1) in PAGES else m.group(0), s)
    # a name of the cloud opens its row in the leaderboard, which is on the Benchmarks page now
    s = s.replace('var lb = document.getElementById("leaderboard"); if (lb) lb.scrollIntoView();', 'location.href = "benchmarks.html#leaderboard";', 1)
    # 3. home text: subtitle under the authors, the problem instead of the lede, "We do" under it
    s = re.sub(r'\s*<p class="eyebrow">[^<]*</p>(?=\s*<h1 class="wordmark")', "", s, count=1)
    authors = re.search(r'<p class="authors">.*?</p>', s, re.S)
    _need(authors, "authors line")
    s = s[:authors.end()] + TAGLINE + s[authors.end():]
    lede = re.search(r'<p class="lede">.*?</p>', s, re.S)
    _need(lede, "hero lede")
    fx = facts or {}
    wedo = WEDO.replace("{mx}", fx.get("dbisf_speed_max") or "5.6").replace("{md}", fx.get("dbisf_speed_med") or "2")
    s = s[:lede.start()] + PROBLEM + wedo + s[lede.end():]
    # the bar's height for the page offset, measured as soon as the bar exists (no jump on load)
    _need("</header>" in s, "end of the bar")
    s = s.replace("</header>", "</header>" + BARH, 1)
    # 4. the phone cloud after the desktop one, the doors after the hero, the scripts at the end
    cloud = re.search(r'<div class="cloud" id="cloud".*?</p></div>', s, re.S)
    _need(cloud, "method cloud")
    s = s[:cloud.end()] + MCLOUD + s[cloud.end():]
    doors = '\n  <section class="wrap doors" id="doors" aria-label="Pages">\n' + "".join(
        f'    <article class="door"><div class="door-fig">{FIG[pg]}</div>'
        f'<h2 class="door-t"><a class="door-a" href="{pg}" style="view-transition-name: vt-{k}">{t}<span class="arr" aria-hidden="true">&rarr;</span></a></h2>'
        f'<p class="door-d">{d}</p>{_links(pg, False)}</article>\n'
        for pg, (k, t, d, _) in DOOR.items()) + "  </section>\n"
    hero_end = s.index("</section>", s.index('<section class="wrap hero"')) + len("</section>")
    s = s[:hero_end] + doors + s[hero_end:]
    s = s.replace("</body>", MSCRIPT + DSCRIPT + "</body>", 1)
    # 5. one document per page
    counts = {}
    for key, word in (("m", "methods"), ("c", "released checkpoints"), ("v", "variants")):
        mo = re.search(r'<div class="stat"><b>([0-9,]+)</b><span>' + word, s)
        _need(mo, f"count of {word} in the Methods block")
        counts[key] = mo.group(1)
    out = {}
    for name, (show, extra) in PLAN.items():
        if name in OPTIONAL and not OPTIONAL[name]():
            continue
        p = _prune(s.replace("</head>", _css(show, extra, name) + "\n</head>", 1), name, show)
        if name == "history.html":       # 03.12: the History section and its script, on this page only
            p = p.replace("</main>", HISTORY.section() + "</main>", 1).replace("</body>", HISTORY.JS + "</body>", 1)
        if name == "demo.html":          # 05.12: the Try it section and its script, on this page only
            p = p.replace("</main>", DEMO.section(facts) + "</main>", 1).replace("</body>", DEMO.JS + "</body>", 1)
        if name == "index.html":
            p = p.replace("</head>", REDIRECT % json.dumps(PAGES) + "</head>", 1)
        else:
            k, t, d, _ = DOOR.get(name) or HEADS[name]
            if name == "benchmarks.html":
                d = BENCH_LEDE.format(**counts)
            p = re.sub(r"<title>(.*?)</title>", lambda m: f"<title>{t} · {m.group(1)}</title>", p, count=1)
            p = p.replace(f'<a href="{name}">', f'<a href="{name}" aria-current="page">', 1)
            head = (f'\n  <header class="wrap pagehead" id="pagehead" style="order: -1"><h1 style="view-transition-name: vt-{k}">{t}</h1>'
                    f'<p class="lede">{d}</p>{_links(name, True)}</header>')
            mo = re.search(r"<main[^>]*>", p)
            p = p[:mo.end()] + head + p[mo.end():]
        out[name] = p
    return out


if __name__ == "__main__":   # python tools/pages.py docs/one_page.html docs/  (the same split by hand)
    import sys
    from pathlib import Path
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    for n, h in split(src.read_text(encoding="utf-8")).items():
        (dst / n).write_text(h, encoding="utf-8")
        print(n, len(h))

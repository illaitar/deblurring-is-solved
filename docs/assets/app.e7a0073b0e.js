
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

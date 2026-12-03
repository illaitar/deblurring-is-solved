
  /* method cloud: one name per method (its best GoPro-trained variant on GoPro), sized by the rank of that score;
     the methods on the GoPro Pareto front (latency against PSNR) light up in turn and a click opens the method's row */
  (function () {
    var box = document.getElementById("cloud"), inn = document.getElementById("cloud-in"), cap = document.getElementById("cloud-cap");
    if (!box || !inn || !window.DBIS || !dbisShown(box) || matchMedia("(max-width: 40rem)").matches) return;   /* 03.12: the home page only, not on phones */
    var best = {};
    DBIS.rows.forEach(function (r) {
      var c = r.gopro_trained && r.s.gopro;
      if (!c || !c.ok || c.psnr == null) return;
      var b = best[r.name];
      if (!b || c.psnr > b.psnr) best[r.name] = { name: r.name, psnr: c.psnr, ms: r.ms, task: r.task, key: r.key };
    });
    var items = Object.keys(best).map(function (k) { return best[k]; }).sort(function (a, b) { return b.psnr - a.psnr; });
    var front = [], top = -1;
    items.filter(function (i) { return i.ms; }).sort(function (a, b) { return a.ms - b.ms; })
      .forEach(function (i) { if (i.psnr > top) { front.push(i); top = i.psnr; } });
    var inFront = {};
    front.forEach(function (i) { inFront[i.name] = 1; });
    var rnd = function (i) { var x = Math.sin(i * 12.9898 + 78.233) * 43758.5453; return x - Math.floor(x); };
    var ms = function (v) { return v == null ? "?" : v < 100 ? v.toFixed(1) + " ms" : v < 1000 ? Math.round(v) + " ms" : (v / 1000).toFixed(1) + " s"; };
    var spans = [], lastW = 0, lastH = 0, anims = [];
    /* the cloud fills its box at any aspect ratio: every name is measured once at its base size; the type scale is the
       largest at which every name of the front and nearly all others fit without touching (centres on a 4 px grid,
       nearest the middle first in rectangular rings, so the corners fill too; an occupancy grid keeps the gaps); then the
       names are spread out until they reach every edge of the box (spreading centres apart keeps every gap) */
    function layout() {
      var W = inn.clientWidth, H = inn.clientHeight;
      if (W < 60 || H < 60) return;
      lastW = W; lastH = H;
      box.classList.remove("hl");
      inn.replaceChildren();
      spans = [];
      anims.forEach(function (a) { a.cancel(); });
      anims = [];
      var n = items.length, rank = {};
      items.forEach(function (it, i) { rank[it.name] = i; });
      /* the front goes in first, so it takes the middle and never falls out */
      var order = items.filter(function (it) { return inFront[it.name]; }).concat(items.filter(function (it) { return !inFront[it.name]; }));
      var amp = reduce ? .5 : 1;
      var names = order.map(function (it) {
        var i = rank[it.name];
        var fs = 10.5 + 9.5 * Math.pow(1 - i / Math.max(1, n - 1), 2);
        if (inFront[it.name]) fs = Math.max(fs, 14.5);
        var el = document.createElement("span"), inner = document.createElement("span");
        inner.textContent = it.name;
        el.append(inner);
        el.title = it.name + ": " + it.psnr.toFixed(2) + " dB on GoPro, " + ms(it.ms) + " per frame";
        el.style.setProperty("--fs", fs.toFixed(1) + "px");
        el.style.setProperty("--c", it.task === "video" ? "var(--vid)" : "var(--img)");
        /* its own small trajectory: left-right, up-down and nearer-farther, each a slow back-and-forth with a period of its own */
        var ax = (4 + 2.5 * rnd(i + 3)) * amp, ay = (2.5 + 1.5 * rnd(i + 5)) * amp, az = reduce ? 0 : .04 + .03 * rnd(i + 11);
        var tx = 3.4 + 2 * rnd(i + 13), ty = 2.8 + 2 * rnd(i + 17), tz = 4.2 + 3 * rnd(i + 19);
        if (inner.animate) {
          var opt = function (d, at) { return { duration: d * 1000, delay: -d * at * 1000, iterations: Infinity, direction: "alternate", easing: "ease-in-out" }; };
          anims.push(inner.animate([{ translate: (-ax).toFixed(1) + "px 0" }, { translate: ax.toFixed(1) + "px 0" }], opt(tx, rnd(i + 23))));
          anims.push(inner.animate([{ transform: "translateY(" + (-ay).toFixed(1) + "px)" }, { transform: "translateY(" + ay.toFixed(1) + "px)" }], opt(ty, rnd(i + 29))));
          if (az) anims.push(inner.animate([{ scale: (1 - az).toFixed(3) }, { scale: (1 + az).toFixed(3) }], opt(tz, rnd(i + 31))));
        }
        if (inFront[it.name]) el.className = "front";
        el.style.visibility = "hidden";
        inn.append(el);
        /* room for the whole trajectory, and for the growth of a lit name of the front, so no two names ever touch */
        return { it: it, el: el, fs: fs, w: el.offsetWidth, h: el.offsetHeight, ax: ax, ay: ay, az: az,
                 grow: inFront[it.name] && !reduce ? .11 : 0 };
      });
      var C = 4, GW = Math.ceil(W / C), GH = Math.ceil(H / C), cand = [];
      for (var gy = 0; gy < GH; gy++) for (var gx = 0; gx < GW; gx++) {
        var ux = Math.abs(gx * C + C / 2 - W / 2) / W, uy = Math.abs(gy * C + C / 2 - H / 2) / H;
        cand.push([gx * C + C / 2, gy * C + C / 2, Math.max(ux, uy) + .25 * Math.sqrt(ux * ux + uy * uy)]);
      }
      cand.sort(function (a, b) { return a[2] - b[2]; });
      function place(s) {
        var occ = new Uint8Array(GW * GH), out = [];
        var cells = function (x0, y0, x1, y1, mark) {
          var a = Math.max(0, Math.floor(x0 / C)), b = Math.min(GW - 1, Math.ceil(x1 / C) - 1);
          var c = Math.max(0, Math.floor(y0 / C)), d = Math.min(GH - 1, Math.ceil(y1 / C) - 1);
          for (var yy = c; yy <= d; yy++) for (var xx = a; xx <= b; xx++) {
            if (mark) occ[yy * GW + xx] = 1; else if (occ[yy * GW + xx]) return false;
          }
          return true;
        };
        names.forEach(function (m) {
          var w = m.w * s, h = m.h * s, g = 1 + 2 * m.grow;
          var px = m.ax * g + w * (m.az / 2 + m.grow) + 1.5, py = m.ay * g + h * (m.az / 2 + m.grow) + 1;
          for (var k = 0; k < cand.length; k++) {
            var x = cand[k][0] - w / 2, y = cand[k][1] - h / 2;
            if (x - px < 0 || y - py < 0 || x + w + px > W || y + h + py > H) continue;
            if (!cells(x - px, y - py, x + w + px, y + h + py, false)) continue;
            cells(x - px, y - py, x + w + px, y + h + py, true);
            out.push({ m: m, x: x, y: y, w: w, h: h, px: px, py: py });
            return;
          }
        });
        return out;
      }
      var need = Math.ceil(names.length * .98);
      var fits = function (o) {
        return o.length >= need && front.every(function (f) { return o.some(function (p) { return p.m.it.name === f.name; }); });
      };
      /* first guess from the area, then step up while it fits or down until it fits */
      var area = 0;
      names.forEach(function (m) { area += (m.w + 2 * m.ax) * (m.h + 2 * m.ay); });
      var s = Math.min(1.9, Math.max(.5, Math.sqrt(.55 * W * H / area))), o = place(s);
      if (fits(o)) {
        for (var u = 0; u < 6 && s < 1.9; u++) { var o2 = place(s * 1.06); if (!fits(o2)) break; s *= 1.06; o = o2; }
      } else {
        for (var dn = 0; dn < 14 && !fits(o) && s > .45; dn++) { s *= .94; o = place(s); }
      }
      /* spread the centres until the outermost names touch the edges */
      var sx = 4, sy = 4;
      o.forEach(function (p) {
        var mx = p.x + p.w / 2 - W / 2, my = p.y + p.h / 2 - H / 2;
        if (Math.abs(mx) > .5) sx = Math.min(sx, (W / 2 - p.w / 2 - p.px) / Math.abs(mx));
        if (Math.abs(my) > .5) sy = Math.min(sy, (H / 2 - p.h / 2 - p.py) / Math.abs(my));
      });
      sx = Math.max(1, sx); sy = Math.max(1, sy);
      var kept = {};
      o.forEach(function (p) {
        var m = p.m, el = m.el, it = m.it;
        kept[it.name] = 1;
        el.style.setProperty("--fs", (m.fs * s).toFixed(1) + "px");
        el.style.left = (W / 2 + (p.x + p.w / 2 - W / 2) * sx - p.w / 2).toFixed(1) + "px";
        el.style.top = (H / 2 + (p.y + p.h / 2 - H / 2) * sy - p.h / 2).toFixed(1) + "px";
        el.style.visibility = "";
        el.addEventListener("click", function () { DBIS.sel(it.key); location.href = "benchmarks.html#leaderboard"; });
        el.addEventListener("mouseenter", function () { light(it); });
        spans.push({ el: el, it: it });
      });
      names.forEach(function (m) { if (!kept[m.it.name]) m.el.remove(); });
      cur = null;
      /* the highlight walks only over the names of the front that fit in the box */
      shown = front.filter(function (f) { return spans.some(function (q) { return q.it.name === f.name; }); });
    }
    var shown = [];
    /* the highlight hands over: the lit name and the caption fade out, then the next name lights up and its caption fades in */
    var cur = null, pendOn = null;
    function light(it) {
      if (cur === it.name) return;
      cur = it.name;
      clearTimeout(pendOn);
      var d = !box.classList.contains("hl") ? 0 : 500;
      spans.forEach(function (s) { s.el.classList.remove("on"); });
      box.classList.add("hl");
      if (d) cap.classList.add("out");
      pendOn = setTimeout(function () {
        spans.forEach(function (s) { if (s.it.name === it.name) s.el.classList.add("on"); });
        cap.replaceChildren(DBIS.h("b", {}, it.name), (inFront[it.name] ? " is on the GoPro Pareto front: " : ": ")
          + it.psnr.toFixed(2) + " dB at " + ms(it.ms) + " per 720p frame" + (inFront[it.name] ? "" : ", not on the front"));
        cap.classList.remove("out");
      }, d);
    }
    var idx = 0, hover = false, reduce = window.matchMedia && matchMedia("(prefers-reduced-motion: reduce)").matches;
    box.addEventListener("mouseenter", function () { hover = true; });
    box.addEventListener("mouseleave", function () { hover = false; });
    function tick() {
      if (!hover && shown.length && !document.hidden) { light(shown[idx % shown.length]); idx++; }
    }
    /* the drift is a CSS animation (smooth on the compositor); it pauses while the cloud is off screen */
    if ("IntersectionObserver" in window) new IntersectionObserver(function (es) {
      var off = !es[0].isIntersecting;
      box.classList.toggle("off", off);
      anims.forEach(function (a) { if (off) a.pause(); else a.play(); });
    }).observe(box);
    layout();
    tick();
    if (document.fonts && document.fonts.ready) document.fonts.ready.then(function () { layout(); idx = Math.max(0, idx - 1); tick(); });
    setInterval(tick, reduce ? 6000 : 2400);
    /* a new layout when the box changes size (its height follows the text beside it) */
    var pend = null;
    var relayout = function () {
      clearTimeout(pend);
      pend = setTimeout(function () { if (Math.abs(inn.clientWidth - lastW) > 8 || Math.abs(inn.clientHeight - lastH) > 8) { layout(); idx = Math.max(0, idx - 1); tick(); } }, 200);
    };
    if ("ResizeObserver" in window) new ResizeObserver(relayout).observe(inn); else window.addEventListener("resize", relayout);
  })();
  /* GitHub stars: the number at build time, refreshed here when the API answers */
  (function () {
    var els = document.querySelectorAll("[data-stars]");
    if (!els.length || !window.fetch) return;
    fetch("https://api.github.com/repos/illaitar/deblurring-is-solved").then(function (r) { return r.ok ? r.json() : null; }).then(function (j) {
      if (j && typeof j.stargazers_count === "number") els.forEach(function (e) { e.textContent = String(j.stargazers_count).replace(/\B(?=(\d{3})+$)/g, ","); });
    }).catch(function () { /* offline or rate-limited: keep the number of the build */ });
  })();

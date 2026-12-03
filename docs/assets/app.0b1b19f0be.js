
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

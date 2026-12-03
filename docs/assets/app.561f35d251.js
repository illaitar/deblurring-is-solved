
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

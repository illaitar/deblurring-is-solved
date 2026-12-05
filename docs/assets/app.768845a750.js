
  /* the Try it page: a photo -> tiles -> NAFNet-64 (ONNX Runtime Web, WebGPU or WebAssembly) -> blended result.
     Model files are fetched once and kept in Cache Storage; the photo never leaves the page. */
  (function () {
    var app = document.getElementById("demo-app");
    if (!app) return;
    var CFG = JSON.parse(document.getElementById("demo-cfg").textContent);
    var $ = function (id) { return document.getElementById(id); };
    var LOCAL = /^(localhost|127\.0\.0\.1|\[::1\])$/.test(location.hostname);
    var st = { name: "photo", src: null, busy: false, stop: false, sess: {}, ep: null, ortP: null, res: {}, gen: 0 };
    var A = $("dm-a"), B = $("dm-b"), cmp = $("dm-cmp"), drop = $("dm-drop"), run = $("dm-run"), prog = $("dm-prog");

    function say(html, err) { var s = $("dm-st"); s.innerHTML = html; s.classList.toggle("err", !!err); }
    function model() { var r = app.querySelector('input[name="dm-model"]:checked'); var id = r ? r.value : CFG.models[0].id;
      return CFG.models.filter(function (m) { return m.id === id; })[0] || CFG.models[0]; }
    function mb(n) { return (n / 1e6).toFixed(n < 1e7 ? 1 : 0) + " MB"; }
    function secs(ms) { return ms < 1000 ? Math.round(ms) + " ms" : (ms / 1000).toFixed(ms < 10000 ? 1 : 0) + " s"; }

    /* ---------------------------------------------------------------------------------------------- the photo */
    function showResult(on) {
      [B, $("dm-line"), $("dm-tl"), $("dm-tr"), $("dm-split")].forEach(function (e) { e.hidden = !on; });
      $("dm-save").hidden = !on;
    }
    function draw() {
      if (!st.src) return;
      var max = +$("dm-size").value, w0 = st.src.width, h0 = st.src.height;
      var s = max ? Math.min(1, max / Math.max(w0, h0)) : 1;
      var w = Math.max(32, Math.round(w0 * s)), h = Math.max(32, Math.round(h0 * s));
      A.width = w; A.height = h;
      var c = A.getContext("2d");
      c.imageSmoothingEnabled = true; c.imageSmoothingQuality = "high";
      c.drawImage(st.src, 0, 0, w, h);
      st.res = {}; st.gen++;
      showResult(false);
      drop.hidden = true; cmp.hidden = false; $("dm-new").hidden = false;
      run.disabled = false;
      say("<b>" + w + "&times;" + h + "</b> pixels. Press Deblur.");
    }
    function take(blob, name) {
      if (!blob || !/^image\//.test(blob.type || "image/")) { say("That file is not an image.", true); return; }
      st.name = (name || "photo").replace(/\.[^.]+$/, "");
      createImageBitmap(blob, { imageOrientation: "from-image" }).then(function (bmp) { st.src = bmp; draw(); },
        function () { say("This browser cannot open that image. Try a JPEG or PNG.", true); });
    }
    $("dm-file").addEventListener("change", function (e) { var f = e.target.files[0]; if (f) take(f, f.name); e.target.value = ""; });
    app.querySelectorAll(".dm-smp").forEach(function (b) {
      b.addEventListener("click", function () {
        var u = b.getAttribute("data-src");
        fetch(u).then(function (r) { return r.blob(); }).then(function (bl) { take(bl, u.split("/").pop()); });
      });
    });
    var stage = $("dm-stage");
    stage.addEventListener("dragover", function (e) { e.preventDefault(); stage.classList.add("over"); });
    stage.addEventListener("dragleave", function () { stage.classList.remove("over"); });
    stage.addEventListener("drop", function (e) {
      e.preventDefault(); stage.classList.remove("over");
      var f = e.dataTransfer.files && e.dataTransfer.files[0]; if (f) take(f, f.name);
    });
    document.addEventListener("paste", function (e) {
      var it = Array.prototype.filter.call((e.clipboardData || {}).items || [], function (i) { return /^image\//.test(i.type); })[0];
      if (it) take(it.getAsFile(), "pasted");
    });
    $("dm-size").addEventListener("change", draw);
    $("dm-new").addEventListener("click", function () {
      if (st.busy) return;
      st.src = null; cmp.hidden = true; drop.hidden = false; $("dm-new").hidden = true; run.disabled = true; showResult(false);
      say("Choose another photo.");
    });
    app.querySelectorAll('input[name="dm-model"]').forEach(function (r) {
      r.addEventListener("change", function () {
        var m = model(), res = st.res[m.id];
        if (res) { paint(res); say(res.msg); } else { showResult(false); if (st.src) say("Press Deblur to run " + m.label + "."); }
      });
    });
    $("dm-split").addEventListener("input", function (e) { cmp.style.setProperty("--x", e.target.value + "%"); });

    /* ---------------------------------------------------------------------------------------------- the network */
    function ort() {
      if (!st.ortP) st.ortP = import(CFG.ort + "ort.webgpu.bundle.min.mjs").then(function (o) {
        o.env.wasm.wasmPaths = CFG.ort;
        o.env.logLevel = "error";            /* ORT warns that shape ops run on the processor, which is by design */
        o.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(8, navigator.hardwareConcurrency || 4) : 1;
        return o;
      });
      return st.ortP;
    }
    function hasGPU() {
      if (!navigator.gpu) return Promise.resolve(false);
      return navigator.gpu.requestAdapter().then(function (a) { return !!a; }, function () { return false; });
    }
    function fetchModel(m) {
      var url = LOCAL ? "demo/models/" + m.path.split("/").pop() : CFG.base + m.path;
      var key = CFG.base + m.path + "?sha256=" + m.sha256;            /* a new file has a new key */
      var cacheP = self.caches ? caches.open("dbis-demo").catch(function () { return null; }) : Promise.resolve(null);
      return cacheP.then(function (cache) {
        return (cache ? cache.match(key) : Promise.resolve(null)).then(function (hit) {
          if (hit) return hit.arrayBuffer();
          return fetch(url).then(function (r) {
            if (!r.ok) throw new Error("the model file answered " + r.status);
            var total = +r.headers.get("content-length") || m.bytes, got = 0, parts = [], rd = r.body.getReader();
            prog.hidden = false;
            function pump() {
              return rd.read().then(function (x) {
                if (x.done) return;
                parts.push(x.value); got += x.value.length;
                prog.value = got / total;
                say("Downloading the model: <b>" + mb(got) + "</b> of " + mb(total) + ". Only the first time.");
                return pump();
              });
            }
            return pump().then(function () {
              var buf = new Uint8Array(got), o = 0;
              parts.forEach(function (p) { buf.set(p, o); o += p.length; });
              if (cache) cache.put(key, new Response(buf)).catch(function () {});
              return buf.buffer;
            });
          });
        });
      });
    }
    function session(m) {
      if (st.sess[m.id]) return st.sess[m.id];
      st.sess[m.id] = Promise.all([ort(), fetchModel(m), st.ep ? st.ep : (st.ep = hasGPU())]).then(function (x) {
        var o = x[0], buf = new Uint8Array(x[1]), gpu = x[2];
        say("Preparing the network" + (gpu ? " on your graphics card" : "") + "&hellip;");
        var make = function (ep) { return o.InferenceSession.create(buf, { executionProviders: [ep], graphOptimizationLevel: "all" })
          .then(function (s) { return { s: s, o: o, ep: ep }; }); };
        return gpu ? make("webgpu").catch(function () { return make("wasm"); }) : make("wasm");
      });
      st.sess[m.id].catch(function () { delete st.sess[m.id]; });
      return st.sess[m.id];
    }
    function starts(L, T, O) {
      if (L <= T) return [0];
      var s = [];
      for (var p = 0; p < L - T; p += T - O) s.push(p);
      s.push(L - T);
      return s;
    }
    function ramp(n, lo, hi, O) {      /* blending weights along one side of a tile */
      var w = new Float32Array(n).fill(1);
      for (var i = 0; i < O && i < n; i++) {
        if (lo) w[i] = Math.min(w[i], (i + 1) / (O + 1));
        if (hi) w[n - 1 - i] = Math.min(w[n - 1 - i], (i + 1) / (O + 1));
      }
      return w;
    }
    function paint(res) {
      B.width = res.img.width; B.height = res.img.height;
      B.getContext("2d").putImageData(res.img, 0, 0);
      showResult(true);
      var a = $("dm-save");
      if (a.href) URL.revokeObjectURL(a.href);
      B.toBlob(function (bl) { a.href = URL.createObjectURL(bl); a.download = st.name + "_deblurred.png"; }, "image/png");
    }
    function restore() {
      if (st.busy) { st.stop = true; return; }
      var m = model(), gen = st.gen, W = A.width, H = A.height;
      st.busy = true; st.stop = false; run.textContent = "Stop"; $("dm-new").disabled = true;
      session(m).then(function (S) {
        var px = A.getContext("2d").getImageData(0, 0, W, H).data;
        var T = CFG.tile, O = CFG.overlap, ys = starts(H, T, O), xs = starts(W, T, O), n = ys.length * xs.length, k = 0;
        var acc = new Float32Array(W * H * 3), wsum = new Float32Array(W * H), t0 = performance.now();
        var jobs = [];
        ys.forEach(function (y0) { xs.forEach(function (x0) { jobs.push([y0, x0]); }); });
        prog.hidden = false; prog.value = 0;
        function next() {
          if (st.stop || gen !== st.gen) throw new Error("stopped");
          if (k === n) return;
          var y0 = jobs[k][0], x0 = jobs[k][1], th = Math.min(T, H), tw = Math.min(T, W);
          var ph = Math.ceil(th / 16) * 16, pw = Math.ceil(tw / 16) * 16, plane = ph * pw;
          var inp = new Float32Array(3 * plane);
          for (var y = 0; y < th; y++) {
            var src = ((y0 + y) * W + x0) * 4, dst = y * pw;
            for (var x = 0; x < tw; x++, src += 4, dst++) {
              inp[dst] = px[src] / 255; inp[plane + dst] = px[src + 1] / 255; inp[2 * plane + dst] = px[src + 2] / 255;
            }
          }
          var feeds = { x: new S.o.Tensor("float32", inp, [1, 3, ph, pw]) };
          return S.s.run(feeds).then(function (r) {
            var out = r.y.data, wy = ramp(th, y0 > 0, y0 + th < H, O), wx = ramp(tw, x0 > 0, x0 + tw < W, O);
            for (var y = 0; y < th; y++) {
              var o = (y0 + y) * W + x0, s = y * pw;
              for (var x = 0; x < tw; x++, o++, s++) {
                var w = wy[y] * wx[x];
                acc[3 * o] += out[s] * w; acc[3 * o + 1] += out[plane + s] * w; acc[3 * o + 2] += out[2 * plane + s] * w;
                wsum[o] += w;
              }
            }
            if (r.y.dispose) r.y.dispose();
            k++;
            prog.value = k / n;
            say("Restoring" + (S.ep === "webgpu" ? " on your graphics card" : " on the processor") + ": tile <b>" + k + "</b> of " + n
              + ", " + secs(performance.now() - t0) + ".");
            return next();
          });
        }
        say("Restoring&hellip;");
        return next().then(function () {
          var img = new ImageData(W, H), d = img.data;      /* the clamped array rounds to the nearest value itself */
          for (var i = 0, j = 0; i < W * H; i++, j += 4) {
            var w = wsum[i];
            d[j] = acc[3 * i] / w * 255; d[j + 1] = acc[3 * i + 1] / w * 255; d[j + 2] = acc[3 * i + 2] / w * 255; d[j + 3] = 255;
          }
          var ms = performance.now() - t0;
          var msg = "<b>" + m.label + "</b>: " + W + "&times;" + H + " in " + secs(ms) + (S.ep === "webgpu" ? " with WebGPU" : " on the processor")
            + " (" + n + " tile" + (n > 1 ? "s" : "") + "). Drag across the photo to compare.";
          st.res[m.id] = { img: img, msg: msg };
          paint(st.res[m.id]);
          say(msg);
        });
      }).catch(function (e) {
        if (/stopped/.test(e && e.message)) say("Stopped.");
        else say("The network could not run here: " + (e && e.message || e) + ". A recent Chrome, Edge or Safari works best.", true);
      }).then(function () {
        st.busy = false; run.textContent = "Deblur"; $("dm-new").disabled = false; prog.hidden = true;
      });
    }
    run.addEventListener("click", restore);
  })();

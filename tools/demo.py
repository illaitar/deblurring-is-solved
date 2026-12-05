"""demo.py: the Try it page (demo.html, 05.12): NAFNet-64 restores the reader's own photo inside the browser.

    import demo
    html = demo.section(facts)        # the <section id="demo"> that tools/pages.py puts on demo.html only
    demo.copy_assets(docs)            # site/demo/*.jpg -> docs/demo/

The network runs in the browser with ONNX Runtime Web (WebGPU, or WebAssembly on the processor when WebGPU is
missing), loaded from jsDelivr only when the reader starts it. The model files (ONNX, 8-bit weights per output channel)
are in the weight repository on Hugging Face (site/demo/models.json: path, size, sha256), fetched once and kept in the
browser's Cache Storage. A photo is scaled to at most 1280 px on the long side by default, cut into tiles of 384 px that
overlap by 48 and are blended with linear ramps: on GoPro test frames the tiles of the plain network score as the
authors' TLC test setting does (models.json, "check"). Nothing leaves the reader's computer. On localhost the page takes
the model files from docs/demo/models/ (for testing before they are on Hugging Face).
Every score on the page comes from results/master.json (the leaderboard rows) and the blurry input's PSNR of the site.
"""
import html
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "site" / "demo"
E = lambda s: html.escape(str(s or ""), quote=True)
# the rows of the "Which model" table: (results/master.json key, label); the input row comes first
SCORE_ROWS = [("NAFNet64_plain", "NAFNet-64 trained on GoPro"),
              ("NAFNet64_plain@UniMotionDeblur", "NAFNet-64 trained on six datasets")]
SCORE_SETS = [("gopro", "GoPro"), ("reds_val", "REDS"), ("bsd2", "BSD"), ("realblur_j", "RealBlur-J")]
SAMPLES = [("gopro-1.jpg", "A crowded street, blurred by camera shake"), ("gopro-2.jpg", "A stone fence filmed while walking"),
           ("gopro-3.jpg", "An arcade with strong light and shadow")]


def load():
    f = SRC / "models.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def copy_assets(docs):
    if SRC.is_dir():
        (Path(docs) / "demo").mkdir(parents=True, exist_ok=True)
        for p in SRC.iterdir():
            if p.is_file() and p.suffix in (".jpg", ".webp", ".png"):
                shutil.copyfile(p, Path(docs) / "demo" / p.name)


def _scores(facts):
    rows = {r["key"]: r for r in json.loads((ROOT / "results" / "master.json").read_text(encoding="utf-8"))}
    inp = (facts or {}).get("input_psnr") or {}
    head = "".join(f'<th class="n">{E(lbl)}</th>' for _, lbl in SCORE_SETS)
    body = ['<tr><td>Blurry input</td>' + "".join(
        f'<td class="n">{inp[k]:.2f}</td>' if inp.get(k) is not None else '<td class="n">&ndash;</td>' for k, _ in SCORE_SETS) + "</tr>"]
    for key, label in SCORE_ROWS:
        r = rows.get(key)
        if not r:
            continue
        cells = []
        for k, _ in SCORE_SETS:
            v, i = r.get(f"{k}_psnr"), inp.get(k)
            if v is None:
                cells.append('<td class="n">&ndash;</td>')
            else:
                cls = "n dm-lo" if i is not None and v < i else "n"
                cells.append(f'<td class="{cls}">{v:.2f}</td>')
        body.append(f"<tr><td>{E(label)}</td>{''.join(cells)}</tr>")
    return (f'<div class="dm-tw"><table class="plain dm-tab"><thead><tr><th>PSNR, dB</th>{head}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>')


def section(facts=None):
    D = load()
    if not D:
        return ""
    ms = D["models"]
    cfg = {k: D[k] for k in ("base", "ort", "tile", "overlap")}
    cfg["models"] = [{k: m[k] for k in ("id", "label", "path", "bytes", "sha256")} for m in ms]
    mb = max(m["bytes"] for m in ms) / 1e6
    radios = "".join(
        f'<label class="dm-m"><input type="radio" name="dm-model" value="{E(m["id"])}"{" checked" if i == 0 else ""}>'
        f'<span><b>{E(m["label"])}</b><small>{E(m["note"])}, {m["bytes"] / 1e6:.0f} MB</small></span></label>'
        for i, m in enumerate(ms))
    samples = "".join(
        f'<button type="button" class="dm-smp" data-src="demo/{E(f)}" title="{E(alt)}">'
        f'<img src="demo/{E(f.replace(".jpg", "-t.jpg"))}" alt="{E(alt)}" width="128" height="72" loading="lazy" decoding="async"></button>'
        for f, alt in SAMPLES if (SRC / f).exists())
    chk = ms[0].get("check") or D.get("check") or {}      # the default model's own measurement
    return f"""
  <section class="wrap sec" id="demo" aria-label="Try it">
    <script type="application/json" id="demo-cfg">{json.dumps(cfg)}</script>
    <div class="dm-app" id="demo-app">
      <div class="dm-stage" id="dm-stage">
        <div class="dm-drop" id="dm-drop">
          <p class="dm-drop-t">Drop a blurry photo here</p>
          <p class="dm-drop-s">or <label class="btn solid dm-pick">Choose a photo<input type="file" id="dm-file" accept="image/*" hidden></label>
            or paste one with Ctrl+V</p>
          <p class="dm-drop-s">or try a blurry frame of the GoPro test set</p>
          <div class="dm-smps">{samples}</div>
        </div>
        <div class="dm-cmp" id="dm-cmp" hidden>
          <canvas id="dm-a" aria-label="The blurry photo"></canvas>
          <canvas id="dm-b" aria-label="The restored photo" hidden></canvas>
          <div class="dm-line" id="dm-line" hidden></div>
          <span class="dm-tag l" id="dm-tl" hidden>Blurry</span><span class="dm-tag r" id="dm-tr" hidden>Restored</span>
          <input type="range" class="dm-split" id="dm-split" min="0" max="100" step="0.1" value="50" hidden
            aria-label="Divider between the blurry photo (left) and the restored one (right)">
        </div>
      </div>
      <div class="dm-side">
        <fieldset class="dm-models"><legend>Model</legend>{radios}</fieldset>
        <label class="dm-size">Size
          <select id="dm-size">
            <option value="1280" selected>Up to 1280 px on the long side</option>
            <option value="2048">Up to 2048 px</option>
            <option value="0">Full size</option>
          </select></label>
        <div class="dm-acts">
          <button type="button" class="btn solid" id="dm-run" disabled>Deblur</button>
          <button type="button" class="btn" id="dm-new" hidden>Another photo</button>
          <a class="btn" id="dm-save" hidden>Save PNG</a>
        </div>
        <progress id="dm-prog" max="1" value="0" hidden></progress>
        <p class="dm-st" id="dm-st" aria-live="polite">The first run downloads the model, {mb:.0f} MB, once. The photo stays on your computer.</p>
      </div>
    </div>
    <noscript><p>The demo needs JavaScript.</p></noscript>

    <div class="dm-text">
      <h2 id="demo-models">Which model</h2>
      <p>Both checkpoints are the same network, NAFNet-64 (Chen, Chu, Zhang and Sun, ECCV 2022), trained on different
        data. The checkpoint of the paper learned on GoPro, whose blur is made by averaging the frames of a fast video.
        On BSD, real blur filmed through a beam splitter, it scores below the blurry input itself (in red). The release
        of UniMotionDeblur trained the same network on six datasets, GoPro, HIDE, REDS, RSBlur, RealBlur and LOLBlur, and
        it gains on every test set. Mean PSNR over every frame of each test set, whole frames, from the
        <a href="benchmarks.html#leaderboard">leaderboard</a>.</p>
      {_scores(facts)}
      <p>All 105 methods of the benchmark, with their scores on 8 test sets, are on the <a href="benchmarks.html">Benchmarks</a>
        page, and NAFNet has <a href="methods/nafnet.html">its own page</a>.</p>

      <h2 id="demo-how">How it works</h2>
      <ul>
        <li>The page loads ONNX Runtime Web and a copy of the network with 8-bit weights, then keeps both in your browser
          for the next visit. Nothing is uploaded, the network runs on your own graphics card through WebGPU.</li>
        <li>The photo is scaled to at most 1280 pixels on the long side, the size of the frames the network learned on.
          Full size is slower, and the blur there is longer in pixels than the network has seen.</li>
        <li>The network restores the photo in tiles of {D["tile"]} by {D["tile"]} pixels that overlap by {D["overlap"]} and are
          blended. On {E(chk.get("frames", "GoPro test frames"))} the default model scores {chk.get("tile384", 0):.2f}&nbsp;dB
          this way, against {chk.get("tlc_authors", 0):.2f}&nbsp;dB with the test setting of the NAFNet authors (TLC) and
          {chk.get("whole", 0):.2f}&nbsp;dB on the whole frame at once. The 8-bit weights cost
          {chk.get("int8_loss", 0):.2f}&nbsp;dB there.</li>
        <li>Without WebGPU the network runs on the processor, which takes minutes per photo.</li>
      </ul>

      <h2 id="demo-limits">What it can fix</h2>
      <p>Motion blur, from a shaking hand or a moving subject, is what the network learned. Out-of-focus blur, heavy noise
        and strong compression are different problems, and blur longer than a few dozen pixels stays partly blurred.</p>
      <p class="dm-cr">NAFNet code: MIT license. Weights of the paper: <a href="https://github.com/megvii-research/NAFNet"
        target="_blank" rel="noopener">megvii-research/NAFNet</a>, MIT. Six-dataset weights:
        <a href="https://huggingface.co/XintianMao1997/UniMotionDeblur" target="_blank" rel="noopener">UniMotionDeblur</a>,
        Apache 2.0. Sample frames: GoPro test set (Nah, Kim and Lee, CVPR 2017), CC BY 4.0. Runtime:
        <a href="https://onnxruntime.ai" target="_blank" rel="noopener">ONNX Runtime Web</a>, MIT.</p>
    </div>
  </section>
"""


CSS = r"""
#demo { gap: 2.5rem; }
.dm-app { display: grid; grid-template-columns: minmax(0, 1fr) 19rem; gap: 1.25rem; align-items: start; }
@media (max-width: 60rem) { .dm-app { grid-template-columns: minmax(0, 1fr); } }
.dm-stage { position: relative; border-radius: 18px; background: var(--paper-2); overflow: hidden; }   /* as tall as the photo */
.dm-stage.over { box-shadow: inset 0 0 0 2px var(--fast); }
.dm-drop { display: grid; place-content: center; justify-items: center; gap: .6rem; min-height: 22rem; padding: 2rem 1rem; text-align: center; }
.dm-drop-t { margin: 0; font: 600 var(--t-h2)/1.15 var(--display); letter-spacing: -.02em; }
.dm-drop-s { margin: 0; color: var(--ink-72); font-size: var(--t-s); }
.dm-pick { cursor: pointer; margin-inline: .3rem; }
.dm-smps { display: flex; flex-wrap: wrap; justify-content: center; gap: .6rem; margin-top: .4rem; }
.dm-smp { padding: 0; border: 0; border-radius: 10px; overflow: hidden; cursor: pointer; background: none; line-height: 0;
  box-shadow: 0 0 0 1px var(--ink-16); transition: box-shadow .2s var(--ease), translate .2s var(--ease); }
.dm-smp:hover { box-shadow: 0 0 0 2px var(--ink-56); translate: 0 -2px; }
.dm-smp img { width: 128px; height: 72px; object-fit: cover; display: block; }
.dm-cmp { position: relative; line-height: 0; --x: 50%; touch-action: pan-y; }
.dm-cmp canvas { display: block; width: 100%; height: auto; }
#dm-b { position: absolute; inset: 0; clip-path: inset(0 0 0 var(--x)); }
.dm-line { position: absolute; top: 0; bottom: 0; left: var(--x); width: 2px; margin-left: -1px; background: #fff;
  box-shadow: 0 0 0 1px rgba(0, 0, 0, .25); pointer-events: none; }
.dm-line::after { content: ""; position: absolute; top: 50%; left: 50%; width: 2.2rem; height: 2.2rem; margin: -1.1rem 0 0 -1.1rem;
  border-radius: 50%; background: #fff; box-shadow: 0 1px 6px rgba(0, 0, 0, .35); }
.dm-tag { position: absolute; top: .7rem; padding: .3rem .6rem; border-radius: 999px; background: rgba(13, 14, 17, .62); color: #fff;
  font: 500 .78rem/1 var(--sans); pointer-events: none; }
.dm-tag.l { left: .7rem; } .dm-tag.r { right: .7rem; }
.dm-split { position: absolute; inset: 0; width: 100%; height: 100%; margin: 0; opacity: 0; cursor: ew-resize; }
.dm-split:focus-visible + .dm-line, .dm-cmp:has(.dm-split:focus-visible) .dm-line { box-shadow: 0 0 0 3px var(--focus); }
.dm-side { display: grid; gap: 1rem; }
.dm-models { border: 0; margin: 0; padding: 0; display: grid; gap: .5rem; }
.dm-models legend, .dm-size { font: 500 var(--t-xs, .8rem)/1.2 var(--sans); color: var(--ink-56); margin-bottom: .35rem; }
.dm-m { display: flex; gap: .6rem; align-items: flex-start; padding: .65rem .75rem; border-radius: 12px; background: var(--paper-2);
  cursor: pointer; }
.dm-m:has(input:checked) { box-shadow: inset 0 0 0 1.5px var(--ink); }
.dm-m input { margin-top: .2rem; accent-color: var(--ink); }
.dm-m span { display: grid; gap: .15rem; }
.dm-m b { font-weight: 600; font-size: var(--t-s); color: var(--ink); }
.dm-m small { color: var(--ink-56); font-size: .8rem; }
.dm-size { display: grid; gap: .35rem; }
.dm-size select { font: 400 var(--t-s)/1.2 var(--sans); padding: .5rem .6rem; border-radius: 10px; border: 1px solid var(--ink-16);
  background: var(--paper); color: var(--ink); }
.dm-acts { display: flex; flex-wrap: wrap; gap: .5rem; }
.dm-acts .btn[disabled] { opacity: .45; cursor: default; }
#dm-prog { width: 100%; height: .4rem; accent-color: var(--fast); }
.dm-st { margin: 0; font-size: var(--t-s); line-height: 1.5; color: var(--ink-72); }
.dm-st b { color: var(--ink); font-weight: 600; }
.dm-st.err { color: var(--fast); }
.dm-text { display: grid; gap: .9rem; max-width: 46rem; }
.dm-text h2 { margin: 1rem 0 0; font: 600 var(--t-h2)/1.15 var(--display); letter-spacing: -.02em; }
.dm-text p, .dm-text li { line-height: 1.6; color: var(--ink); }
.dm-text ul { margin: 0; padding-left: 1.2rem; display: grid; gap: .45rem; }
.dm-tw { overflow-x: auto; }
.dm-tab { min-width: 30rem; }
.dm-tab td.dm-lo { color: var(--fast); font-weight: 600; }
.dm-cr { font-size: var(--t-s); color: var(--ink-56) !important; }
"""

JS = r"""
<script>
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
</script>
"""

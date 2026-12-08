
/* 03.12 (speed): the pages define dbisShown from their own list of sections (tools/pages.py); the one-page build asks the layout */
window.dbisShown = window.dbisShown || function (e) { e = typeof e === "string" ? document.getElementById(e) : e; return !!(e && e.getClientRects().length); };
(function () {
  "use strict";
  var D = window.__DBIS_PAYLOAD || JSON.parse(document.getElementById("payload").textContent);  /* 03.12: assets/payload.*.js */
  var SETS = D.sets, LBL = D.setLabel, IN = D.input, ROWS = D.rows;
  var NS = "http://www.w3.org/2000/svg";
  var METRIC = {
    psnr: { label: "PSNR", nd: 2, up: true }, ssim: { label: "SSIM", nd: 3, up: true }, lpips: { label: "LPIPS", nd: 3, up: false },
    ms_ssim: { label: "MS-SSIM", nd: 4, up: true }, lpips_vgg: { label: "LPIPS-VGG", nd: 3, up: false }, dists: { label: "DISTS", nd: 3, up: false },
    paq2piq: { label: "PaQ-2-PiQ", nd: 2, up: true, nr: true }, musiq: { label: "MUSIQ", nd: 2, up: true, nr: true },
    clipiqa: { label: "CLIP-IQA+", nd: 3, up: true, nr: true }, maniqa: { label: "MANIQA", nd: 3, up: true, nr: true },
    based4: { label: "BASED-4", nd: 2, up: true, nr: true }
  };
  var EXTRA = D.extra || [], REF = D.ref || {};
  var GROUPS = [["fid", "Fidelity", ["psnr", "ssim", "lpips"]], ["per", "Perceptual", ["ms_ssim", "lpips_vgg", "dists"]],
    ["nr", "No sharp reference", ["paq2piq", "musiq", "clipiqa", "maniqa", "based4"]]].map(function (g) {
      return [g[0], g[1], g[0] === "fid" ? g[2] : g[2].filter(function (m) { return EXTRA.indexOf(m) >= 0; })];
    }).filter(function (g) { return g[2].length; });
  function gm() { return GROUPS.find(function (g) { return g[0] === ST.mg; })[2]; }
  // value of a reference row ("input" or "gt") for metric m on the current set; PSNR of the input is in D.input
  function refVal(kind, m) {
    if (kind === "input" && m === "psnr") return IN[ST.ds];
    var r = REF[ST.ds] && REF[ST.ds][kind]; return r && r[m] != null ? r[m] : null;
  }
  var SIZE = { year: { label: "Year", nd: 0 }, params: { label: "Params, M", nd: 1 }, gmac: { label: "GMAC", nd: 0 }, ms: { label: "ms", nd: 1 } };
  var SETINFO = { gopro: "1,111 frames · 1280×720", reds_val: "3,000 frames · 1280×720", bsd2: "3,000 frames · 640×480", dvd: "1,000 frames · 1280×720",
    realblur_j: "980 images · image methods", realblur_r: "980 images · image methods",
    gsblur: "1,000 images · image methods", miore: "300 images · image methods" };

  var ST = { ds: "gopro", sort: "psnr", asc: false, types: { image: true, video: true }, fam: "", tr: "gopro", partial: false, q: "", open: {}, limit: 25, all: true, px: "ms", pm: "psnr", mg: "fid" };

  function h(tag, attrs) {
    var e = document.createElement(tag), kids = Array.prototype.slice.call(arguments, 2);
    for (var k in attrs || {}) {
      var v = attrs[k];
      if (v == null || v === false) continue;
      if (k === "class") e.className = v;
      else if (k.slice(0, 2) === "on") e.addEventListener(k.slice(2), v);
      else e.setAttribute(k, v === true ? "" : v);
    }
    kids.flat(3).forEach(function (c) { if (c != null) e.append(c); });
    return e;
  }
  function s(tag, attrs) {
    var e = document.createElementNS(NS, tag), kids = Array.prototype.slice.call(arguments, 2);
    for (var k in attrs || {}) if (attrs[k] != null) e.setAttribute(k, attrs[k]);
    kids.flat(3).forEach(function (c) { if (c != null) e.append(typeof c === "string" ? document.createTextNode(c) : c); });
    return e;
  }
  function esc(t) { return String(t).replace(/[&<>"]/g, function (c) { return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]; }); }
  function minus(t) { return String(t).replace("-", "−"); }
  function fx(x, nd) { return x == null ? "–" : minus(x.toFixed(nd)); }
  function sgn(x, nd) { return x == null ? "–" : (x > 0 ? "+" : "") + minus(x.toFixed(nd)); }
  function cell(r) { var c = r.s[ST.ds]; return c && (c.ok || ST.partial) ? c : null; }
  function variantText(r) { return r.variant.split(",").join(", "); }
  function metaText(r) { var y = r.year ? " " + r.year : ""; return variantText(r) + (r.venue ? " · " + r.venue + y : (y ? " ·" + y : "")); }
  function shape(type, x, y, rad, cls) {
    if (type === "image") return s("circle", { cx: x, cy: y, r: rad, class: cls });
    return s("rect", { x: x - rad * .9, y: y - rad * .9, width: rad * 1.8, height: rad * 1.8, rx: 1, class: cls });
  }

  /* ---------- filtering shared by table and chart ---------- */
  function trainOk(r) {
    if (ST.tr === "gopro") return r.gopro_trained;
    if (ST.tr === "any") return true;
    if (ST.tr === "dom") return r.dom === ST.ds;
    return "g:" + r.tg === ST.tr;
  }
  function visible() {
    var q = ST.q.trim().toLowerCase();
    return ROWS.filter(function (r) {
      if (!ST.types[r.task]) return false;
      if (ST.fam && r.family !== ST.fam) return false;
      if (!trainOk(r)) return false;
      if (!cell(r)) return false;
      if (q && (r.name + " " + r.family + " " + r.venue + " " + r.variant + " " + (r.year || "")).toLowerCase().indexOf(q) < 0) return false;
      return true;
    });
  }

  /* ---------- tooltip ---------- */
  var tip = document.getElementById("tip");
  function place(ev) {
    var pad = 14, w = tip.offsetWidth, hh = tip.offsetHeight, x = ev.clientX + pad, y = ev.clientY + pad;
    if (x + w > innerWidth - 8) x = ev.clientX - w - pad;
    if (y + hh > innerHeight - 8) y = ev.clientY - hh - pad;
    tip.style.left = Math.max(8, x) + "px"; tip.style.top = Math.max(8, y) + "px";
  }
  function bindTip(el, html) {
    el.addEventListener("pointerenter", function (ev) { tip.innerHTML = typeof html === "function" ? html() : html; tip.hidden = false; place(ev); });
    el.addEventListener("pointermove", place);
    el.addEventListener("pointerleave", function () { tip.hidden = true; });
  }
  window.addEventListener("scroll", function () { tip.hidden = true; }, { passive: true });
  function rowTip(r) {
    var c = r.s[ST.ds];
    var t = "<b>" + esc(r.name) + "</b><br><span class='k'>" + esc(metaText(r)) + "</span><table><tr>";
    gm().forEach(function (m) { t += "<td class='k'>" + METRIC[m].label + "</td><td>" + fx(c[m], METRIC[m].nd) + "</td>"; });
    t += "</tr></table>";
    var sz = [];
    if (r.params) sz.push(fx(r.params, 1) + " M params");
    if (r.gmac) sz.push(Math.round(r.gmac) + " GMAC");
    if (r.ms) sz.push(fx(r.ms, 1) + " ms");
    return t + (sz.length ? "<span class='k'>" + sz.join(" · ") + "</span>" : "");
  }

  /* ---------- tabs ---------- */
  var tabs = document.getElementById("tabs");
  SETS.forEach(function (d) {
    var b = h("button", { type: "button", role: "tab", id: "tab-" + d, "aria-controls": "lb-panel", "aria-selected": d === ST.ds ? "true" : "false", tabindex: d === ST.ds ? "0" : "-1" },
      h("span", { class: "tl" }, h("i", { class: "dsw", "aria-hidden": "true", style: "background: var(--ds-" + d + ")" }), LBL[d]), h("span", { class: "ts" }, SETINFO[d]));
    b.addEventListener("click", function () { pickSet(d); });
    tabs.append(b);
  });
  tabs.addEventListener("keydown", function (ev) {
    var i = SETS.indexOf(ST.ds);
    if (ev.key === "ArrowRight") i = (i + 1) % SETS.length; else if (ev.key === "ArrowLeft") i = (i + SETS.length - 1) % SETS.length; else return;
    ev.preventDefault(); pickSet(SETS[i]); document.getElementById("tab-" + SETS[i]).focus();
  });
  function pickSet(d) {
    ST.ds = d; ST.open = {};
    tabs.querySelectorAll("button").forEach(function (b) { var on = b.id === "tab-" + d; b.setAttribute("aria-selected", on ? "true" : "false"); b.tabIndex = on ? 0 : -1; });
    document.getElementById("lb-panel").setAttribute("aria-labelledby", "tab-" + d);
    drawPareto(); renderTable(); renderCard();
    document.dispatchEvent(new CustomEvent("dbis:set", { detail: d }));
  }

  /* data cards (section 01) open their set in the analysis */
  document.querySelectorAll("[data-pick]").forEach(function (bt) {
    bt.addEventListener("click", function () {
      var d = bt.getAttribute("data-pick");
      if (SETS.indexOf(d) < 0) return;
      pickSet(d);
      var a = document.getElementById("analysis"); if (a) a.scrollIntoView();
    });
  });
  /* 01.12: a set's leaderboard from another page: benchmarks.html#set-<id> */
  (function () {
    var m = location.hash.match(/^#set-([a-z0-9_]+)$/);
    if (m && SETS.indexOf(m[1]) >= 0) setTimeout(function () {   /* after the table and the chart are set up */
      pickSet(m[1]);
      var lb = document.getElementById("leaderboard");
      if (lb) lb.scrollIntoView({ behavior: "instant", block: "start" });   /* a landing, not a glide */
    }, 0);
  })();
  /* 01.12: the datasets summary: per set the blurry input, the best GoPro-trained checkpoint and the best of any checkpoint
     (complete scores only), on one PSNR scale; groups as the cards below */
  (function () {
    var box = document.getElementById("dsum");
    if (!box || !dbisShown(box)) return;   /* 03.12: only where the Datasets section shows */
    var GROUPS = [["Averaged from high-speed video", ["gopro", "reds_val", "dvd", "miore"]],
                  ["Captured with a beam splitter", ["bsd2", "realblur_j", "realblur_r"]], ["Rendered from 3D scenes", ["gsblur"]]];
    var stat = {};
    SETS.forEach(function (ds) {
      var go = null, any = null;
      ROWS.forEach(function (r) {
        var c = r.s[ds];
        if (!c || !c.ok || c.psnr == null) return;
        if (r.gopro_trained && (!go || c.psnr > go.psnr)) go = { psnr: c.psnr, r: r };
        if (!any || c.psnr > any.psnr) any = { psnr: c.psnr, r: r };
      });
      stat[ds] = { inp: IN[ds], go: go, any: any };
    });
    var vals = [];
    SETS.forEach(function (ds) { var t = stat[ds]; [t.inp, t.go && t.go.psnr, t.any && t.any.psnr].forEach(function (v) { if (v != null) vals.push(v); }); });
    if (!vals.length) return;
    var lo = Math.floor(Math.min.apply(null, vals) - .5), hi = Math.ceil(Math.max.apply(null, vals) + .5);
    var X = function (v) { return (100 * (v - lo) / (hi - lo)).toFixed(2) + "%"; };
    var nm = function (r) { return r.name + (r.variant && r.variant !== "whole" ? " (" + r.variant + ")" : "") + ", trained on " + r.train; };
    GROUPS.forEach(function (g) {
      var sets = g[1].filter(function (ds) { return SETS.indexOf(ds) >= 0; });
      if (!sets.length) return;
      box.append(h("div", { class: "dsr-g" }, g[0]));
      sets.forEach(function (ds) {
        var t = stat[ds], tr = h("div", { class: "dsr-t" });
        var c = t.go && t.go.r.task === "video" ? "var(--vid)" : "var(--img)";
        tr.style.setProperty("--c", c);
        if (t.inp != null && t.go) {
          var a = Math.min(t.inp, t.go.psnr), b = Math.max(t.inp, t.go.psnr);
          tr.append(h("span", { class: "dsr-seg", style: "left:" + X(a) + ";width:calc(" + X(b) + " - " + X(a) + ")" }));
        }
        if (t.inp != null) tr.append(h("span", { class: "dsr-dot in", style: "left:" + X(t.inp), title: "Blurry input: " + fx(t.inp, 2) + " dB" }));
        if (t.any && (!t.go || t.any.r !== t.go.r))
          tr.append(h("span", { class: "dsr-dot any", style: "left:" + X(t.any.psnr), title: nm(t.any.r) + ": " + fx(t.any.psnr, 2) + " dB" }));
        if (t.go) tr.append(h("span", { class: "dsr-dot go", style: "left:" + X(t.go.psnr), title: nm(t.go.r) + ": " + fx(t.go.psnr, 2) + " dB" }));
        var v = h("span", { class: "dsr-v" });
        if (t.inp != null && t.go) v.append(fx(t.inp, 1) + " \u2192 ", h("b", null, fx(t.go.psnr, 1)), " (+" + fx(t.go.psnr - t.inp, 1) + ")");
        else if (t.go) v.append(h("b", null, fx(t.go.psnr, 1)));
        box.append(h("div", { class: "dsr" }, h("a", { class: "dsr-n", href: "#set-card-" + ds }, LBL[ds]), tr, v));
      });
    });
    var ticks = h("div", { class: "dsr-ticks" });
    var stp = box.clientWidth < 520 ? 4 : 2;   /* fewer labels on a phone */
    for (var v = Math.ceil(lo / stp) * stp; v <= hi; v += stp) ticks.append(h("span", { style: "left:" + X(v) }, String(v)));
    box.append(h("div", { class: "dsr-axis" }, h("span"), ticks, h("span")));
  })();
  /* 01.12: copy a set's BibTeX from its card */
  document.querySelectorAll("[data-bib]").forEach(function (bt) {
    bt.addEventListener("click", function () {
      var t = ((D.datasets || {})[bt.getAttribute("data-bib")] || {}).bibtex || "";
      var done = function () { bt.textContent = "Copied"; setTimeout(function () { bt.textContent = "Copy BibTeX"; }, 1500); };
      var fail = function () { bt.textContent = "Copy failed"; setTimeout(function () { bt.textContent = "Copy BibTeX"; }, 1500); };
      try { navigator.clipboard.writeText(t).then(done, fail); } catch (e) { fail(); }
    });
  });
  /* our versions of a method: "dbis available" in its row, the dbis latency in orange, the download popup */
  var DL_ICON = '<svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true"><path d="M12 4v11m-5-5 5 5 5-5M5 20h14" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>';
  function dbisOf(r) { return (D.dbis || {})[r.key] || null; }
  var DAV = null;   /* 03.12 (speed): parsed once, cloned per row */
  function dtags(r) {
    if (!dbisOf(r)) return null;
    if (!DAV) {
      DAV = h("span", { class: "dav", title: "Our version of this method is available: the download button of this row" });
      DAV.innerHTML = D.tags.dbis + "<span>available</span>";
    }
    return DAV.cloneNode(true);
  }
  function fastMs(r) {
    var v = dbisOf(r), b = null;
    if (v) v.models.forEach(function (m) { if (m.ms != null && (!b || m.ms < b.ms)) b = m; });
    return b;
  }
  function getBtn(r) {
    var has = !!dbisOf(r);
    var b = h("button", { type: "button", class: "getbtn" + (has ? " has" : ""), "aria-label": "Download " + r.name,
      title: has ? "Download: our version or the authors' code" : "Download: the authors' code" });
    b.innerHTML = DL_ICON;
    b.addEventListener("click", function (ev) { ev.stopPropagation(); openGet(r); });
    return b;
  }
  var dlg = document.getElementById("getdlg");
  document.getElementById("getdlg-x").addEventListener("click", function () { dlg.close(); });
  dlg.addEventListener("click", function (ev) { if (ev.target === dlg) dlg.close(); });
  function copyBox(text, filename, saveText) {
    var pre = h("pre", { class: "code" + (filename ? " two" : "") }, text), b = h("button", { type: "button", class: "gd-copy" }, "Copy");
    var select = function () { var rg = document.createRange(); rg.selectNodeContents(pre); var s = getSelection(); s.removeAllRanges(); s.addRange(rg); };
    b.addEventListener("click", function () {
      var done = function () { b.textContent = "Copied"; setTimeout(function () { b.textContent = "Copy"; }, 1500); };
      try { navigator.clipboard.writeText(text).then(done, select); } catch (err) { select(); }
    });
    var box = h("div", { class: "gd-code" }, pre, b);
    if (filename) {        // 27.11: the same text as a file
      var d = h("button", { type: "button", class: "gd-copy gd-save", title: "Save as " + filename }, "Save as file");
      d.addEventListener("click", function () {
        var url = URL.createObjectURL(new Blob([(saveText || text) + "\n"], { type: "text/plain" })), a = h("a", { href: url, download: filename });
        document.body.append(a); a.click(); a.remove();
        setTimeout(function () { URL.revokeObjectURL(url); }, 2000);
      });
      box.append(d);
    }
    return box;
  }
  function fmtT(ms) { return ms < 1000 ? fx(ms, 1) + " ms" : fx(ms / 1000, 1) + " s"; }
  /* 27.11: "Run it": a script put together from a few choices, to copy or download. pip installs the dbis package
     (v.dist, from v.where); dbis.load fetches the weight file from Hugging Face on first use. Restore: dbis.run or a Python
     script. Train: dbis.train --plan once (batch, precision, checkpointing, reader and workers for this machine), then
     the training with the authors' recipe */
  var RUN = { task: "run", ver: "dbisf", input: null, as: "cli", init: "released", gpus: "all" };
  var RUN_IO = { image: ["blurry.png", "sharp.png"], frames: ["blurry_frames/", "sharp_frames/"], video: ["blurry.mp4", "sharp.mp4"] };
  var RUN_PY = {
    image: function (n) {
      return ["import numpy as np, torch, dbis", "from PIL import Image", "",
        "net = dbis.load(\"" + n + "\")   # the weight file comes from Hugging Face on first use",
        "x = torch.from_numpy(np.array(Image.open(\"blurry.png\").convert(\"RGB\"))).permute(2, 0, 1)   # [3, H, W] uint8",
        "y = net.restore(x, out=\"uint8\")",
        "Image.fromarray(y.permute(1, 2, 0).numpy()).save(\"sharp.png\")"].join("\n");
    },
    frames: function (n) {
      return ["import glob, os, numpy as np, torch, dbis", "from PIL import Image", "",
        "files = sorted(glob.glob(\"blurry_frames/*.png\"))",
        "clip = torch.stack([torch.from_numpy(np.array(Image.open(f).convert(\"RGB\"))).permute(2, 0, 1) for f in files])",
        "out = dbis.load(\"" + n + "\").restore(clip, out=\"uint8\")   # [T, 3, H, W] uint8",
        "os.makedirs(\"sharp_frames\", exist_ok=True)",
        "for f, y in zip(files, out):",
        "    Image.fromarray(y.permute(1, 2, 0).numpy()).save(os.path.join(\"sharp_frames\", os.path.basename(f)))"].join("\n");
    },
    video: function (n) {
      return ["import torch, dbis", "from dbis.run import read_video, write_video   # ffmpeg and ffprobe on PATH", "",
        "frames, rate = read_video(\"blurry.mp4\")   # [T, H, W, 3] uint8",
        "out = dbis.load(\"" + n + "\").restore(torch.from_numpy(frames).permute(0, 3, 1, 2), out=\"uint8\")",
        "write_video(\"sharp.mp4\", out.permute(0, 2, 3, 1).numpy(), rate, crf=12)"].join("\n");
    }
  };
  function runScript(r, v, m, pip) {
    var io = RUN_IO[RUN.input];
    if (RUN.task === "run" && RUN.as === "py")
      return { file: "restore_" + m.name + ".py", text: "# " + pip + "\n" + RUN_PY[RUN.input](m.name) };
    if (RUN.task === "run")
      return { file: "restore_" + m.name + ".sh", text: ["#!/usr/bin/env bash",
        "# " + r.name + " with " + m.name + " (deblurring is solved, https://deblurring.io/)",
        "# usage: bash restore_" + m.name + ".sh [INPUT] [OUTPUT]   (an image, a folder of frames or a video file)",
        "set -e", pip, "python -m dbis.run " + m.name + " \"${1:-" + io[0] + "}\" \"${2:-" + io[1] + "}\""].join("\n") };
    var init = RUN.init === "scratch" ? " --init scratch" : "", one = RUN.gpus === "one";
    var launch = one ? "python -m dbis.train" : "torchrun --standalone --nproc-per-node \"$(python -c 'import torch; print(torch.cuda.device_count())')\" -m dbis.train";
    return { file: "train_" + m.name + ".sh", text: ["#!/usr/bin/env bash",
      "# Train " + m.name + " (" + r.name + ") with the authors' recipe" + (init ? ", from scratch" : ", fine-tuning the released weights") + ".",
      "# usage: bash train_" + m.name + ".sh DATA [OUT]",
      "#   DATA: blurry and sharp frames as downloaded (GoPro, REDS, BSD, DVD, RealBlur, GS-Blur, MIORe; see python -m dbis.data find DATA)",
      "set -e", "DATA=${1:?give the folder of the training pairs}", "OUT=${2:-runs/" + m.name + "}"]
      .concat(one ? ["export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}"] : [])
      .concat([pip,
        "# once per machine: the largest batch that fits, precision, checkpointing, the fastest frame reader and the data",
        "# workers, measured here and written to $OUT/plan.json (a frame cache in $OUT/cache only if decoding is too slow)",
        "[ -f \"$OUT/plan.json\" ] || python -m dbis.train " + m.name + init + " --plan --data \"$DATA\" --out \"$OUT\" --cache \"$OUT/cache\"",
        "# the training: the recipe's global batch by gradient accumulation; a stopped run resumes from $OUT/last.pt",
        launch + " " + m.name + init + " --data \"$DATA\" --out \"$OUT\"",
        "echo \"weights: $OUT (python: dbis.load('" + m.name + "', weights_dir='$OUT'))\""]).join("\n") };
  }
  /* 01.12: the download window. One row per file (ours first: dbisf, the one to take, then dbis; the authors' code last),
     then one code block for the chosen version and task, then a line of links. dbis.load fetches the weight file from
     Hugging Face (Illaitar/dbis for dbis, Illaitar/dbisf for dbisf, a folder per model) on first use */
  var GD_ICON = '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M8 2.5v8M4.5 7 8 10.5 11.5 7M3 13.5h10"/></svg>';
  var HF_DBIS = "https://huggingface.co/Illaitar/dbis", HF_DBISF = "https://huggingface.co/Illaitar/dbisf";
  function gdSeg(label, opts, val, set) {
    var g = h("div", { class: "gd-seg", role: "radiogroup", "aria-label": label });
    opts.forEach(function (o) {
      var b = h("button", { type: "button", role: "radio", "aria-checked": String(val === o[0]) }, o[1]);
      b.addEventListener("click", function () { set(o[0]); });
      g.append(b);
    });
    return g;
  }
  function gdFile(nameEl, kind, fast, meta, btn, about) {
    var row = h("div", { class: "gd-file" }, h("div", { class: "gd-fn" }, nameEl, kind ? h("span", { class: "k" + (fast ? " f" : "") }, kind) : ""), meta, btn);
    if (about) row.title = about;
    return row;
  }
  function gdUse(r, v) {
    var box = h("div", { class: "gd-use" });
    RUN.input = r.task === "video" ? "video" : "image";
    function draw() {
      var m = v.models.filter(function (x) { return x.kind === RUN.ver; })[0] || v.models[v.models.length - 1];
      var pip = "pip install \"" + v.dist + (v.extra ? "[" + v.extra + "]" : "") + v.from + "\"", io = RUN_IO[RUN.input];
      var text = RUN.task === "run"
        ? [pip, "python -m dbis.run " + m.name + " " + io[0] + " " + io[1]].join("\n")
        : [pip, "python -m dbis.train " + m.name + " --plan --data DATA --out runs/" + m.name + "   # once per machine",
           "torchrun --standalone --nproc-per-node $(nvidia-smi -L | wc -l) -m dbis.train " + m.name + " --data DATA --out runs/" + m.name].join("\n");
      var sc = runScript(r, v, m, pip);
      var note = RUN.task === "run"
        ? "dbis.load fetches " + m.file + " (" + m.mb + " MB) from Hugging Face on first use and checks its sha256." +
          (RUN.input === "video" ? " Video files need ffmpeg on PATH." : " Also a folder of frames or a video.")
        : "The plan step measures the batch, precision and frame reader for this machine; the training keeps the authors' recipe.";
      var head = h("div", { class: "gd-useh" }, h("b", null, "Install the package"), h("div", { class: "gd-sw" },
        gdSeg("Task", [["run", "Restore"], ["train", "Train"]], RUN.task, function (x) { RUN.task = x; draw(); }),
        gdSeg("Version", v.models.slice().reverse().map(function (x) { return [x.kind, x.kind]; }), m.kind, function (x) { RUN.ver = x; draw(); })));
      box.replaceChildren(head, copyBox(text, sc.file, sc.text), h("p", { class: "gd-note" }, note));
    }
    draw();
    return box;
  }
  function openGet(r) {
    var v = dbisOf(r), repo = (D.repo || {})[r.key] || (D.repo || {})[r.base];
    document.getElementById("getdlg-t").textContent = r.name;
    document.getElementById("getdlg-s").textContent = metaText(r) + " · trained on " + r.train;
    var files = h("div", { class: "gd-files" }), orig = h("div", { class: "gd-files" }), parts = [];
    if (v) v.models.slice().reverse().forEach(function (m) {    /* dbisf first */
      var f = m.kind === "dbisf", meta = h("div", { class: "gd-fm" }, m.mb + " MB" + (m.ms ? " · " + fmtT(m.ms) + " per 720p frame" : ""));
      var gains = [m.d_mb, m.d_ms].filter(function (d) { return d && d[1]; }).map(function (d) { return d[0]; });
      if (gains.length) meta.append(" · ", h("b", null, gains.join(", ")));
      var q = f ? (m.d_psnr ? "GoPro PSNR " + m.d_psnr[0] : m.psnr != null ? "GoPro PSNR " + fx(m.psnr, 2) : "")
        : m.status === "close" ? "close to the authors' outputs" + (m.d_psnr ? " (" + m.d_psnr[0] + ")" : "") : "the authors' outputs";
      if (q) meta.append(" · " + q);
      var btn;
      if (m.url) {
        var dl = h("a", { class: "gd-btn" + (f ? " pri" : ""), href: m.url, download: m.file }); dl.innerHTML = GD_ICON; dl.append("Download " + m.ext);
        var hf = h("a", { class: "gd-btn gd-hf", href: m.url.replace("/resolve/main/", "/tree/main/").replace(/\/[^\/]+$/, ""), target: "_blank",
          rel: "noopener", title: "The folder of " + m.name + " on Hugging Face", "aria-label": "The folder of " + m.name + " on Hugging Face" }, "\ud83e\udd17");
        btn = h("span", { class: "gd-bs" }, dl, hf);
      }
      else btn = h("span", { class: "gd-btn", "aria-disabled": "true", title: "The weight file is not hosted yet" }, "soon");
      files.append(gdFile(h("code", null, m.name), f ? "fast and light" : m.status === "close" ? "close" : "exact", f, meta, btn, m.about));
    });
    var a = v && v.authors, ometa = h("div", { class: "gd-fm" }, ((a && (a.mb || a.ms))
      ? [a.mb ? a.mb + " MB" : "", a.ms ? fmtT(a.ms) + " per 720p frame" : "", a.psnr != null ? "GoPro PSNR " + fx(a.psnr, 2) : ""]
      : [r.params ? fx(r.params, 1) + " M parameters" : "", r.ms ? fmtT(r.ms) + " per 720p frame" : ""]).filter(Boolean).join(" · "));
    var host = repo ? (/github\.com/.test(repo) ? "GitHub" : repo.replace(/^https?:\/\//, "").split("/")[0]) : "";
    orig.append(gdFile(h("span", { class: "nm" }, "Authors' code"), "as scored in the leaderboard", false, ometa,
      repo ? h("a", { class: "gd-btn", href: repo, target: "_blank", rel: "noopener" }, host + " ↗") : h("span", { class: "gd-btn", "aria-disabled": "true" }, "no public code")));
    if (v) {
      var hosted = v.models.some(function (m) { return m.url; });
      if (hosted && v.wheel) parts.push(gdUse(r, v));
      else parts.push(h("div", { class: "gd-use" }, h("div", { class: "gd-useh" }, h("b", null, "Make the weights")),
        copyBox("pip install " + v.pip + "\npython -m dbis.convert " + v.source + " " + v.checkpoint + "\npython -c \"import dbis; net = dbis.load('" + v.models[v.models.length - 1].name + "')\""),
        h("p", { class: "gd-note" }, "Until the files are hosted, the converter makes them from the authors' checkpoint (" + v.checkpoint + ").")));
      parts.push(h("div", { class: "gd-sech" }, h("b", null, "Raw weights"), h("span", null, "the files the package fetches, to download by hand")), files,
        h("div", { class: "gd-sech" }, h("b", null, "Original")), orig);
      if (v.extra_note) parts.push(h("p", { class: "gd-note" }, v.extra_note));
      var foot = h("div", { class: "gd-foot" });
      if (hosted) {
        var fastM = v.models.filter(function (x) { return String(x.name).indexOf("dbisf-") === 0; }), slowM = v.models.filter(function (x) { return String(x.name).indexOf("dbisf-") !== 0; });
        if (slowM.length) foot.append(h("a", { href: HF_DBIS + "/tree/main/" + slowM[0].name, target: "_blank", rel: "noopener" }, "\ud83e\udd17 dbis ↗"));
        if (fastM.length) foot.append(h("a", { href: HF_DBISF + "/tree/main/" + fastM[0].name, target: "_blank", rel: "noopener" }, "\ud83e\udd17 dbisf ↗"));
      }
      foot.append(h("a", { href: "https://github.com/illaitar/deblurring-is-solved/blob/main/DBIS.md", target: "_blank", rel: "noopener" }, "What changed ↗"));
      parts.push(foot);
    } else {
      var done = [];   /* the methods that have our version, from the data, in leaderboard order */
      ROWS.forEach(function (x) { if (dbisOf(x) && done.indexOf(x.name) < 0) done.push(x.name); });
      var list = done.length > 1 ? done.slice(0, -1).join(", ") + " and " + done[done.length - 1] : done.join("");
      var more = h("a", { href: "download.html#dbis" }, "What dbis is");
      more.addEventListener("click", function () { dlg.close(); });
      parts.push(orig, h("p", { class: "gd-none" }, "Our version of this method is not ready yet. Ported so far: " + list + ". "), h("div", { class: "gd-foot" }, more));
    }
    document.getElementById("getdlg-c").replaceChildren.apply(document.getElementById("getdlg-c"), parts);
    dlg.showModal();
  }

  /* 01.12: the Download buttons of the catalog (download.html) open the window of their checkpoint */
  document.querySelectorAll(".dbc-dl, .dbc-use").forEach(function (b) {
    b.addEventListener("click", function () {
      var k = b.getAttribute("data-k"), r = ROWS.filter(function (x) { return x.key === k; })[0], v = (D.dbis || {})[k];
      if (!r && v) r = { key: k, name: v._name || v.source, train: v._train || "", variant: "whole", venue: "", year: "", task: "image", params: null, ms: null };
      if (r) openGet(r);
    });
  });

  /* ---------- filters ---------- */
  var types = document.getElementById("types");
  [["image", "Image"], ["video", "Video"]].forEach(function (t) {
    var b = h("button", { type: "button", class: "toggle", "aria-pressed": "true" }, h("i", { class: "sw " + t[0] }), t[1] + " methods");
    b.addEventListener("click", function () { ST.types[t[0]] = !ST.types[t[0]]; b.setAttribute("aria-pressed", ST.types[t[0]] ? "true" : "false"); drawPareto(); renderTable(); });
    types.append(b, " ");
  });
  var fam = document.getElementById("fam");
  Array.from(new Set(ROWS.map(function (r) { return r.family; }))).sort().forEach(function (f) { fam.append(h("option", { value: f }, f)); });
  fam.addEventListener("change", function () { ST.fam = fam.value; drawPareto(); renderTable(); });
  var trSel = document.getElementById("tr");
  /* single datasets only: a checkpoint trained on a mix of sets shows under "any set or mix", with its exact label in the row */
  var domOpt = trSel.querySelector('option[value="dom"]');
  (D.trainGroups || []).forEach(function (g) { trSel.insertBefore(h("option", { value: "g:" + g }, g), domOpt); });
  trSel.addEventListener("change", function () { ST.tr = trSel.value; ST.open = {}; drawPareto(); renderTable(); });
  [["realblur_j", "in-rbj"], ["realblur_r", "in-rbr"], ["gsblur", "in-gsb"], ["miore", "in-mio"]].forEach(function (p) { var e = document.getElementById(p[1]); if (e && IN[p[0]] != null) e.textContent = IN[p[0]].toFixed(2); });
  document.getElementById("partial").addEventListener("change", function (e) { ST.partial = e.target.checked; drawPareto(); renderTable(); });
  document.getElementById("q").addEventListener("input", function (e) { ST.q = e.target.value; drawPareto(); renderTable(); });

  /* ---------- leaderboard ---------- */
  var thead = document.querySelector("#lb thead"), tbody = document.querySelector("#lb tbody");
  var SIZECOLS = [["year", "Year"], ["params", "Params, M"], ["gmac", "GMAC"], ["ms", "Latency, ms"]], COLS = [];
  function setCols() { COLS = SIZECOLS.concat(gm().map(function (m) { return [m, METRIC[m].label]; })); }
  function sortKey(r, k) { return METRIC[k] ? cell(r)[k] : r[k]; }
  /* metric groups: one control for the table columns and the Pareto metric */
  var mg = document.getElementById("mg");
  if (GROUPS.length > 1) {
    mg.hidden = false;
    GROUPS.forEach(function (g) { mg.append(h("button", { type: "button", "data-v": g[0], "aria-pressed": g[0] === ST.mg ? "true" : "false", title: g[2].map(function (m) { return METRIC[m].label; }).join(", ") }, g[1])); });
  }
  function pfButtons() {
    var el = document.getElementById("pf-m"), ms = gm();
    if (ms.indexOf(ST.pm) < 0) ST.pm = ms[0];
    el.replaceChildren.apply(el, ms.map(function (m) { return h("button", { type: "button", "data-v": m, "aria-pressed": m === ST.pm ? "true" : "false" }, METRIC[m].label); }));
  }
  function pickGroup(v) {
    ST.mg = v;
    var ms = gm(); if (METRIC[ST.sort] && ms.indexOf(ST.sort) < 0) { ST.sort = ms[0]; ST.asc = !METRIC[ms[0]].up; }
    ST.pm = ms[0]; setCols(); head(); pfButtons(); drawPareto(); renderTable();
  }
  function head() {
    var tr = h("tr", null, h("th", { class: "c-rank", scope: "col" }, "#"), h("th", { class: "c-name", scope: "col" }, "Method"), h("th", { scope: "col" }, "Type"));
    COLS.forEach(function (c) {
      tr.append(h("th", { class: "n", scope: "col", "data-k": c[0] }, h("button", { type: "button", onclick: function () {
        if (ST.sort === c[0]) ST.asc = !ST.asc; else { ST.sort = c[0]; ST.asc = METRIC[c[0]] ? !METRIC[c[0]].up : true; }
        renderTable();
      } }, c[1] + (METRIC[c[0]] ? (METRIC[c[0]].up ? " ↑" : " ↓") : ""))));
    });
    thead.replaceChildren(tr);
  }
  function markHead() {
    thead.querySelectorAll("th[data-k]").forEach(function (th) {
      var on = th.getAttribute("data-k") === ST.sort;
      th.classList.toggle("on", on); th.classList.toggle("asc", on && ST.asc);
      th.setAttribute("aria-sort", on ? (ST.asc ? "ascending" : "descending") : "none");
    });
  }
  /* 02.12: Export CSV: the rows of the current tab as shown (filters and order), every metric of the set */
  var LAST = null;
  document.getElementById("lb-csv").addEventListener("click", function () {
    if (!LAST) return;
    var mets = ["psnr", "ssim", "lpips"].concat(EXTRA);
    var q = function (x) { x = x == null ? "" : String(x); return /[",\n]/.test(x) ? '"' + x.replace(/"/g, '""') + '"' : x; };
    var head = ["rank", "method", "variant", "venue", "year", "type", "trained_on", "params_M", "gmac_720p", "ms_720p", "frames"]
      .concat(mets.map(function (m) { return (METRIC[m] || { label: m }).label; }));
    var lines = [head.map(q).join(",")];
    LAST.forEach(function (r, i) {
      var c = r.s[ST.ds] || {};
      lines.push([i + 1, r.name, r.variant, r.venue, r.year, r.task, r.train, r.params, r.gmac, r.ms, c.n]
        .concat(mets.map(function (m) { return c[m]; })).map(q).join(","));
    });
    var url = URL.createObjectURL(new Blob([lines.join("\n") + "\n"], { type: "text/csv" }));
    var a = h("a", { href: url, download: "leaderboard_" + ST.ds + ".csv" });
    document.body.append(a); a.click(); a.remove();
    setTimeout(function () { URL.revokeObjectURL(url); }, 2000);
  });
  function renderTable() { if (!dbisShown("sets")) return;   /* 03.12: not on this page */
    markHead();
    document.getElementById("lb-title").textContent = "Leaderboard on " + LBL[ST.ds];
    var rs = visible();
    rs.sort(function (a, b) {
      var x = sortKey(a, ST.sort), y = sortKey(b, ST.sort);
      if (x == null && y == null) return cell(b).psnr - cell(a).psnr;
      if (x == null) return 1; if (y == null) return -1;
      return ST.asc ? x - y : y - x;
    });
    var range = {}, best = {}, ms = gm();
    LAST = rs.slice();   /* 02.12: what Export CSV writes */
    ms.forEach(function (m) {
      var v = rs.map(function (r) { return cell(r)[m]; }).filter(function (x) { return x != null; });
      range[m] = v.length ? [Math.min.apply(null, v), Math.max.apply(null, v)] : [0, 1];
      best[m] = v.length ? (METRIC[m].up ? range[m][1] : range[m][0]) : null;
    });
    var total = rs.length, q = ST.q.trim(), cut = !ST.all && !q && total > ST.limit;
    var more = document.getElementById("more");
    more.hidden = total <= ST.limit || !!q;
    more.textContent = ST.all ? "Show the top " + ST.limit : "Show all " + total + " rows";
    var frag = document.createDocumentFragment(), rank = 0;
    // reference rows (blurry input, and the sharp frames for no-reference metrics) sit where their score would rank
    var refs = [["input", "Blurry input", "the untouched input frames"], ["gt", "Sharp frames", "the ground truth, scored like a method"]].filter(function (k) {
      return METRIC[ST.sort] && refVal(k[0], ST.sort) != null;
    }).map(function (k) { return { kind: k[0], name: k[1], sub: k[2], v: refVal(k[0], ST.sort), done: false }; });
    var refRow = function (rf) {
      var tr = h("tr", { class: "ref" }, h("td", { class: "c-rank n" }, ""), h("td", { class: "c-name" }, h("span", { class: "nm" }, rf.name), h("br"), h("span", { class: "sub" }, rf.sub)),
        h("td", null, ""), SIZECOLS.map(function () { return h("td", { class: "n" }, ""); }));
      ms.forEach(function (m) { var v = refVal(rf.kind, m); tr.append(h("td", { class: "n" + (v != null ? " sc" : "") }, v != null ? h("span", { class: "v" }, fx(v, METRIC[m].nd)) : h("span", { class: "na" }, "–"))); });
      rf.done = true; return tr;
    };
    var placeRefs = function (val) {
      refs.forEach(function (rf) { if (!rf.done && (val == null || (ST.asc ? val > rf.v : val < rf.v))) frag.append(refRow(rf)); });
    };
    rs.forEach(function (r, idx) {
      rank++;
      if (cut && idx >= ST.limit) return;
      var c = cell(r);
      placeRefs(c[ST.sort]);
      var open = !!ST.open[r.key];
      var btn = h("button", { type: "button", class: "rowbtn", "aria-expanded": open ? "true" : "false" },
        h("span", { class: "nm" }, r.name),
        h("span", { class: "sub" }, metaText(r), dtags(r), r.gopro_trained ? null : h("span", { class: "chip" }, "trained on " + r.train),
          (r.s[ST.ds] || {}).seen ? h("span", { class: "chip", title: "The training data of this checkpoint includes these test clips" }, "test clips seen in training") : null));
      btn.addEventListener("click", function () { ST.open[r.key] = !ST.open[r.key]; renderTable(); });
      var tr = h("tr", { class: open ? "open" : null, "data-k": r.key },
        h("td", { class: "c-rank n" }, String(rank)),
        h("td", { class: "c-name" }, h("div", { class: "cn" }, btn, getBtn(r))),
        h("td", null, h("span", { class: "ty" }, h("i", { class: "sw " + r.task }), r.task)));
      var fm = fastMs(r);
      COLS.slice(0, SIZECOLS.length).forEach(function (k) {
        var v = r[k[0]];
        var td = h("td", { class: "n" }, v ? (k[0] === "year" ? String(v) : fx(v, v < 10 && k[0] !== "gmac" ? 2 : SIZE[k[0]].nd)) : h("span", { class: "na" }, "–"));
        if (k[0] === "ms" && fm) td.append(h("span", { class: "fastv", title: fm.name + ": " + fx(fm.ms, 1) + " ms per frame, same harness and GPU" }, fx(fm.ms, 1)));
        tr.append(td);
      });
      ms.forEach(function (m) {
        var v = c[m], td = h("td", { class: "n sc" + (m === ST.sort ? " on" : "") + (c.ok ? "" : " part") });
        if (v == null) { td.append(h("span", { class: "na" }, "–")); tr.append(td); return; }
        if (best[m] != null && Math.abs(v - best[m]) < 1e-9) td.classList.add("best");
        var lo = range[m][0], hi = range[m][1], w = hi > lo ? (v - lo) / (hi - lo) : 1;
        if (!METRIC[m].up) w = 1 - w;
        var bar = h("i"); bar.style.setProperty("--w", Math.max(.02, Math.min(1, w)).toFixed(3));
        td.append(h("span", { class: "v" }, fx(v, METRIC[m].nd)), h("span", { class: "bar" }, bar));
        td.title = c.n + " of " + D.full[ST.ds] + " frames scored";
        tr.append(td);
      });
      frag.append(tr);
      if (open) frag.append(detailRow(r));
    });
    if (!cut) placeRefs(null);
    tbody.replaceChildren(frag);
    tbody.querySelectorAll("[data-strip]").forEach(function (b) { drawStrip(b, ROWS.find(function (r) { return r.key === b.getAttribute("data-strip"); })); });
    document.getElementById("count").textContent = (cut ? ST.limit + " of " + total : String(total)) + " rows on " + LBL[ST.ds];
  }
  document.getElementById("more").addEventListener("click", function () {
    ST.all = !ST.all; renderTable();
    if (!ST.all) document.getElementById("leaderboard").scrollIntoView();
  });
  function detailRow(r) {
    var c = r.s[ST.ds], dl = h("dl");
    var add = function (k, v) { if (v != null && v !== "") dl.append(h("dt", null, k), h("dd", null, v)); };
    add("Family", r.family); add("Venue", ((r.venue ? r.venue + " " : "") + (r.year || "")).trim()); add("Variant", variantText(r)); add("Trained on", r.train);
    add("Parameters", r.params ? fx(r.params, 2) + " M" : null);
    add("Compute", r.gmac ? Math.round(r.gmac) + " GMAC per frame" : null);
    add("Latency", r.ms ? fx(r.ms, 1) + " ms per frame" : null);
    add("Frames scored", c.n + " of " + D.full[ST.ds]);
    var right = h("div", { style: "min-width:0" },
      h("div", { class: "fig-title" }, "PSNR per test sequence on " + LBL[ST.ds] + ", against the blurry input"),
      c.seq ? h("div", { class: "chart", "data-strip": r.key }) : h("p", { class: "fig-note" }, "Scores per sequence were not kept for this run."));
    return h("tr", { class: "detail" }, h("td", { colspan: 3 + COLS.length }, h("div", { class: "det" }, dl, right)));
  }
  function drawStrip(box, r) {
    var c = r.s[ST.ds], names = D.seq[ST.ds], inp = D.seqInput[ST.ds];
    var pts = [];
    c.seq.forEach(function (v, i) { if (v != null) pts.push({ i: i, v: v, inp: inp[i] }); });
    var W = Math.max(280, box.clientWidth || 480), rowH = 15, m = { l: 8, r: 12, t: 8, b: 26 };
    var H = m.t + m.b + rowH * 2 + 10;
    var vals = pts.map(function (p) { return p.v; }).concat(pts.map(function (p) { return p.inp; }).filter(function (x) { return x != null; }));
    var lo = Math.floor(Math.min.apply(null, vals) - .3), hi = Math.ceil(Math.max.apply(null, vals) + .3);
    var x = function (v) { return m.l + 70 + (v - lo) / (hi - lo) * (W - m.l - m.r - 70); };
    var root = s("svg", { viewBox: "0 0 " + W + " " + H, width: W, height: H }), ax = s("g", { class: "ax" });
    var nt = W < 420 ? 4 : 7, st0 = (hi - lo) / nt, p10 = Math.pow(10, Math.floor(Math.log10(st0))), mm = st0 / p10, st = (mm < 1.5 ? 1 : mm < 3 ? 2 : mm < 7 ? 5 : 10) * p10;
    for (var t = Math.ceil(lo / st) * st; t <= hi + 1e-9; t += st) {
      ax.append(s("line", { x1: x(t), x2: x(t), y1: m.t, y2: H - m.b + 4, class: "grid" }));
      ax.append(s("text", { x: x(t), y: H - 8, "text-anchor": "middle" }, minus(+t.toFixed(2))));
    }
    var y1 = m.t + rowH / 2 + 2, y2 = m.t + rowH * 1.5 + 8;
    ax.append(s("text", { x: m.l, y: y1 + 4 }, "Input"), s("text", { x: m.l, y: y2 + 4 }, "Method"));
    root.append(ax);
    pts.forEach(function (p) {
      if (p.inp != null) root.append(s("line", { x1: x(p.inp), x2: x(p.v), y1: y1, y2: y2, stroke: "currentColor", "stroke-opacity": .15 }));
    });
    pts.forEach(function (p) {
      if (p.inp != null) root.append(s("circle", { cx: x(p.inp), cy: y1, r: 3, style: "fill: var(--ink-40)" }));
      var mk = shape(r.task, x(p.v), y2, 3.8, "mk m-" + r.task); root.append(mk);
      var hit = s("circle", { cx: x(p.v), cy: (y1 + y2) / 2, r: 10, class: "hit" });
      bindTip(hit, "<b>" + esc(names[p.i]) + "</b><table><tr><td class='k'>method</td><td>" + fx(p.v, 2) + " dB</td></tr><tr><td class='k'>input</td><td>" + fx(p.inp, 2) + " dB</td></tr><tr><td class='k'>gain</td><td>" + sgn(p.inp == null ? null : p.v - p.inp, 2) + " dB</td></tr></table>");
      root.append(hit);
    });
    box.replaceChildren(root);
  }

  /* ---------- Pareto front ---------- */
  var XLAB = { params: "Parameters, M (log scale)", gmac: "GMAC per output frame at 1280×720 (log scale)", ms: "Latency per output frame at 1280×720 on one A100, ms (log scale)" };
  function seg(id, onPick) {
    var el = document.getElementById(id);
    el.addEventListener("click", function (ev) {
      var b = ev.target.closest("button"); if (!b) return;
      el.querySelectorAll("button").forEach(function (q) { q.setAttribute("aria-pressed", q === b ? "true" : "false"); });
      onPick(b.getAttribute("data-v"));
    });
  }
  seg("pf-x", function (v) { ST.px = v; drawPareto(); });
  seg("pf-m", function (v) { ST.pm = v; drawPareto(); });
  function drawPareto() { if (!dbisShown("sets")) return;   /* 03.12: not on this page */
    var box = document.getElementById("pf"), W = Math.max(300, box.clientWidth), H = W < 520 ? 360 : 480;
    var m = { l: 50, r: 18, t: 30, b: 36 }, mt = ST.pm, up = METRIC[mt].up;
    document.getElementById("pf-title").textContent = "Pareto front on " + LBL[ST.ds];
    var rs = visible().filter(function (r) { return r[ST.px] && cell(r)[mt] != null; });
    var pts = rs.map(function (r) { return { r: r, x: r[ST.px], y: cell(r)[mt] }; });
    // 26.11: dbisf, our fast version of a visible row: latency axis only (it keeps the parameter count; its compute is
    // not measured), PSNR only. dbis is not drawn: it is the authors' outputs.
    // 02.12: on GoPro every dbisf with a measured PSNR is drawn when that PSNR is within 0.05 dB of its row's (the same
    // tiles or windows as the row); on the other sets only the dbisf scored there.
    var vers = [];
    if (ST.px === "ms" && mt === "psnr") rs.forEach(function (r) {
      var v = dbisOf(r); if (!v) return;
      v.models.forEach(function (md) {
        var y = null;
        if (md.kind === "dbisf") {
          if (md.sets && md.sets[ST.ds] != null) y = md.sets[ST.ds];
          else if (ST.ds === "gopro" && md.psnr != null && Math.abs(md.psnr - cell(r).psnr) <= 0.05) y = md.psnr;
        }
        if (md.ms != null && y != null) vers.push({ r: r, md: md, x: md.ms, y: y });
      });
    });
    document.getElementById("pf-okey").hidden = !vers.length;
    document.getElementById("pf-ofkey").hidden = !vers.length;
    var xv0 = vers.map(function (p) { return p.x; }), yv0 = vers.map(function (p) { return p.y; });
    var root = s("svg", { viewBox: "0 0 " + W + " " + H, width: W, height: H });
    if (pts.length < 2) { root.append(s("text", { x: 0, y: 20, class: "inputlab" }, "Not enough rows with this measurement for the current filters.")); box.replaceChildren(root); document.getElementById("pf-note").textContent = ""; return; }
    var xv = pts.map(function (p) { return p.x; }).concat(xv0), yv = pts.map(function (p) { return p.y; }).concat(yv0);
    var inV = refVal("input", mt), gtV = refVal("gt", mt), showIn = inV != null;
    if (showIn) yv.push(inV);
    if (gtV != null) yv.push(gtV);
    var xlo = Math.min.apply(null, xv) / 1.35, xhi = Math.max.apply(null, xv) * 1.35;
    var span = Math.max.apply(null, yv) - Math.min.apply(null, yv), pad = span * .06 || .1;
    var ylo = Math.min.apply(null, yv) - pad, yhi = Math.max.apply(null, yv) + pad;
    var X = function (v) { return m.l + (Math.log(v) - Math.log(xlo)) / (Math.log(xhi) - Math.log(xlo)) * (W - m.l - m.r); };
    var Y = function (v) { return H - m.b - (v - ylo) / (yhi - ylo) * (H - m.t - m.b); };
    var ax = s("g", { class: "ax" });
    for (var e = Math.floor(Math.log10(xlo)); e <= Math.ceil(Math.log10(xhi)); e++) [1, 2, 5].forEach(function (k) {
      var v = k * Math.pow(10, e); if (v < xlo || v > xhi) return;
      ax.append(s("line", { x1: X(v), x2: X(v), y1: m.t, y2: H - m.b, class: "grid" }));
      ax.append(s("text", { x: X(v), y: H - m.b + 16, "text-anchor": "middle" }, v >= 1000 ? (v / 1000) + "k" : String(+v.toPrecision(3))));
    });
    var nt = W < 520 ? 5 : 7, st0 = (yhi - ylo) / nt, p10 = Math.pow(10, Math.floor(Math.log10(st0))), mm = st0 / p10, st = (mm < 1.5 ? 1 : mm < 3 ? 2 : mm < 7 ? 5 : 10) * p10;
    var dec = Math.max(0, -Math.floor(Math.log10(st) + 1e-9));
    for (var t = Math.ceil(ylo / st) * st; t <= yhi + 1e-9; t += st) {
      ax.append(s("line", { x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t), class: "grid" }));
      ax.append(s("text", { x: m.l - 8, y: Y(t) + 4, "text-anchor": "end" }, minus(t.toFixed(dec))));
    }
    ax.append(s("line", { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, class: "dom" }));
    ax.append(s("text", { x: W - m.r, y: H - 6, "text-anchor": "end", class: "ttl" }, XLAB[ST.px]));
    ax.append(s("text", { x: m.l, y: m.t - 14, class: "ttl" }, METRIC[mt].label + " on " + LBL[ST.ds] + (up ? ", higher is better" : ", lower is better")));
    root.append(ax);
    document.getElementById("pf-inkey").hidden = !showIn;
    if (showIn) root.append(s("line", { x1: m.l, x2: W - m.r, y1: Y(inV), y2: Y(inV), class: "inputline" }));
    document.getElementById("pf-gtkey").hidden = gtV == null;
    if (gtV != null) root.append(s("line", { x1: m.l, x2: W - m.r, y1: Y(gtV), y2: Y(gtV), class: "gtline" }));
    // front: best score reached at or below each size
    function frontOf(list) {
      var sorted = list.slice().sort(function (a, b) { return a.x - b.x || (up ? b.y - a.y : a.y - b.y); }), f = [], best = up ? -Infinity : Infinity;
      sorted.forEach(function (p) { if (up ? p.y > best : p.y < best) { f.push(p); best = p.y; } });
      return f;
    }
    // 26.11: straight segments from point to point of the front (it was a staircase reaching the right edge)
    function linePath(f) {
      return f.map(function (p, i) { return (i ? "L" : "M") + X(p.x).toFixed(1) + " " + Y(p.y).toFixed(1); }).join("");
    }
    // two separate fronts: the methods' (ink) and dbisf's own (orange). 02.12: the orange front is made only of dbisf
    // points that lie above the methods' front as drawn (straight segments in log latency, flat after its last point),
    // so it shows where our versions move the front, never a line below it.
    var front = frontOf(pts);
    var frontAt = function (x) {
      if (!front.length || x < front[0].x) return up ? -Infinity : Infinity;
      for (var i = 1; i < front.length; i++) if (x <= front[i].x) {
        var a = front[i - 1], b = front[i], t = (Math.log(x) - Math.log(a.x)) / (Math.log(b.x) - Math.log(a.x) || 1);
        return a.y + t * (b.y - a.y);
      }
      return front[front.length - 1].y;
    };
    var above = vers.filter(function (p) { return up ? p.y > frontAt(p.x) : p.y < frontAt(p.x); });
    var ofront = frontOf(above);
    var onFront = new Set(front.map(function (p) { return p.r.key; }));
    var onOurs = new Set(ofront.map(function (p) { return p.md.name; }));
    root.append(s("path", { d: linePath(front), class: "front" }));
    if (ofront.length > 1) root.append(s("path", { d: linePath(ofront), class: "front ours" }));
    document.getElementById("pf-ofkey").hidden = ofront.length < 2;
    var g = s("g"), hits = s("g");
    pts.forEach(function (p) {
      g.append(shape(p.r.task, X(p.x), Y(p.y), onFront.has(p.r.key) ? 5 : 4, "mk m-" + p.r.task + (onFront.has(p.r.key) ? "" : " off")));
      var hit = s("circle", { cx: X(p.x), cy: Y(p.y), r: 9, class: "hit" });
      bindTip(hit, function () { return rowTip(p.r); });
      hit.addEventListener("click", function () {
        ST.open[p.r.key] = true; if (!ST.all) ST.all = true; renderTable();
        var tr = tbody.querySelector('tr[data-k="' + p.r.key + '"]'); if (tr) tr.scrollIntoView({ block: "center" });
      });
      hits.append(hit);
    });
    vers.forEach(function (p) {
      var px = X(p.x), py = Y(p.y), rad = onOurs.has(p.md.name) ? 6.2 : 5;
      g.append(s("path", { d: "M" + px + " " + (py - rad) + "L" + (px + rad) + " " + py + "L" + px + " " + (py + rad) + "L" + (px - rad) + " " + py + "Z",
        class: "mk m-ours" + (onOurs.has(p.md.name) ? "" : " off") }));
      var hit = s("circle", { cx: px, cy: py, r: 9, class: "hit" });
      bindTip(hit, function () {
        return "<b>" + esc(p.md.name) + "</b><br><span class='k'>our faster and lighter version of " + esc(p.r.name) +
          "</span><table><tr><td class='k'>" + METRIC[mt].label + "</td><td>" + fx(p.y, METRIC[mt].nd) + "</td><td class='k'>authors</td><td>" + fx(cell(p.r)[mt], METRIC[mt].nd) +
          "</td></tr></table><span class='k'>" + fmtT(p.x) + " per 720p frame · authors' code " + fmtT(p.r.ms) + "</span>";
      });
      hit.addEventListener("click", function () { openGet(p.r); });
      hits.append(hit);
    });
    root.append(g);
    if (W >= 420) {
      // label each front point at the first free spot next to it; skip the label when none is free (hover still works).
      // dbisf points on the orange front are labelled too, with their model names.
      var lab = front.map(function (p) { return { p: p, t: p.r.name }; })
        .concat(ofront.map(function (p) { return { p: p, t: p.md.name }; }));
      var boxes = lab.map(function (q) { return { x0: X(q.p.x) - 6, x1: X(q.p.x) + 6, y0: Y(q.p.y) - 6, y1: Y(q.p.y) + 6 }; });
      var hitsBox = function (b) { return boxes.some(function (q) { return b.x0 < q.x1 && b.x1 > q.x0 && b.y0 < q.y1 && b.y1 > q.y0; }); };
      lab.forEach(function (q) {
        var p = q.p, px = X(p.x), py = Y(p.y), w = q.t.length * 6.3 + 4;
        var spots = [[8, -7, "start"], [8, 15, "start"], [-8, -7, "end"], [-8, 15, "end"]];
        for (var k = 0; k < spots.length; k++) {
          var sp = spots[k], lx = px + sp[0], ly = py + sp[1];
          var b = sp[2] === "start" ? { x0: lx, x1: lx + w, y0: ly - 10, y1: ly + 2 } : { x0: lx - w, x1: lx, y0: ly - 10, y1: ly + 2 };
          if (b.x0 < m.l || b.x1 > W - m.r || b.y0 < m.t || b.y1 > H - m.b || hitsBox(b)) continue;
          boxes.push(b);
          root.append(s("text", { x: lx, y: ly, class: "dlab", "text-anchor": sp[2] }, q.t));
          break;
        }
      });
    }
    root.append(hits);
    box.replaceChildren(root);
    var missing = visible().filter(function (r) { return !r[ST.px]; }).length;
    document.getElementById("pf-note").textContent = front.length + " methods on the front, " + pts.length + " drawn. Hover a point for its scores, click it to open its row." +
      (missing ? " " + missing + (missing === 1 ? " row has no " : " rows have no ") + (ST.px === "params" ? "parameter count" : ST.px === "gmac" ? "compute measurement" : "latency measurement") + (missing === 1 ? " yet and is not drawn." : " yet and are not drawn.") : "") +
      (vers.length ? " Orange: dbisf, our faster and lighter versions, " + vers.length + " drawn" +
        (above.length ? ", " + above.length + " of them above the methods' front" + (ofront.length > 1 ? ", the best of those joined in orange" : "") :
          ", none above the methods' front") + "; a click on one opens its download." +
        (ST.ds !== "gopro" ? " dbisf are scored on GoPro; on " + LBL[ST.ds] + " only these " + vers.length + " so far." : "") :
        (Object.keys(D.dbis || {}).length ? " dbisf, our faster versions, are drawn on the latency axis with PSNR: they keep the parameter count, and their compute and other metrics are not measured." : ""));
  }

  /* ---------- dataset card ---------- */
  var DSC = D.datasets || {};
  var CARD_TILES = [
    ["in", "Blurry input PSNR, dB", 2, "Mean over the test frames, as in the protocol"],
    ["grad_ratio", "Detail left after blur", 2, "Median ratio of the gradient of the blurry input to that of the sharp frame; lower means stronger blur"],
    ["motion", "Motion, px per frame", 1, "Median optical flow between consecutive sharp frames (MEMFOF)"],
    ["texture", "Texture", 1, "Median mean gradient magnitude of the sharp frames"],
    ["brightness", "Brightness, 0–255", 0, "Median mean luma of the sharp frames"],
    ["highlights", "Clipped highlights, %", 2, "Median share of input pixels with a channel at 250 or more"],
    ["noise", "Input noise σ", 2, "Median Immerkaer noise estimate of the blurry input"],
    ["psnr_med", "Median method PSNR, dB", 2, "Median over frames of the median PSNR of the GoPro-trained methods: how hard the set is"]
  ];
  function cardVal(ds, k) { if (k === "in") return IN[ds]; var m = (DSC[ds] || {}).measured || {}; return m[k] == null ? null : m[k]; }
  function strip(k) {
    var vals = SETS.map(function (d) { return [d, cardVal(d, k)]; }).filter(function (x) { return x[1] != null; });
    if (vals.length < 2) return null;
    var lo = Math.min.apply(null, vals.map(function (x) { return x[1]; })), hi = Math.max.apply(null, vals.map(function (x) { return x[1]; }));
    var X = function (v) { return 4 + (hi > lo ? (v - lo) / (hi - lo) : 0.5) * 92; };
    var svg = s("svg", { viewBox: "0 0 100 14", preserveAspectRatio: "none", "aria-hidden": "true" });
    svg.append(s("line", { x1: 4, x2: 96, y1: 7, y2: 7, class: "strip-base" }));
    vals.forEach(function (x) { if (x[0] !== ST.ds) svg.append(s("circle", { cx: X(x[1]), cy: 7, r: 2.4, class: "strip-o" }, s("title", {}, LBL[x[0]] + ": " + x[1]))); });
    vals.forEach(function (x) { if (x[0] === ST.ds) svg.append(s("circle", { cx: X(x[1]), cy: 7, r: 4, class: "strip-me" })); });
    return svg;
  }
  function renderCard() { if (!dbisShown("sets")) return;   /* 03.12: not on this page */
    var box = document.getElementById("dcard"), c = DSC[ST.ds] || {}, kids = [];
    var main = h("div", { class: "dc-main" });
    main.append(h("p", { class: "dc-head" }, h("b", {}, c.name || LBL[ST.ds]), [c.authors_short, c.venue && c.year ? c.venue + " " + c.year : c.year].filter(Boolean).join(" · ")));
    if (c.description) main.append(h("p", { class: "dc-desc" }, c.description));
    var facts = [["How the blur was made", c.blur_source], ["Capture", c.capture], ["Frame rate and exposure", c.timing],
      ["Frames", c.resolution], ["Used here", c.used_here], ["Whole dataset", c.splits], ["Terms of use", c.licence]].filter(function (f) { return f[1]; });
    if (facts.length) main.append(h("dl", { class: "dc-facts" }, facts.map(function (f) { return [h("dt", {}, f[0]), h("dd", {}, f[1])]; })));
    var links = h("p", { class: "dc-links" });
    if (c.url) links.append(h("a", { class: "btn small", href: c.url, target: "_blank", rel: "noopener" }, "Dataset page"));
    if (c.bibtex) {
      var bib = h("pre", { class: "dc-bib", hidden: true }, c.bibtex), show = h("button", { type: "button", class: "btn small", "aria-expanded": "false" }, "Cite");
      var copy = h("button", { type: "button", class: "btn small", hidden: true }, "Copy BibTeX");
      show.addEventListener("click", function () { var on = bib.hidden; bib.hidden = !on; copy.hidden = !on; show.setAttribute("aria-expanded", on ? "true" : "false"); });
      copy.addEventListener("click", function () {
        var done = function () { copy.textContent = "Copied"; setTimeout(function () { copy.textContent = "Copy BibTeX"; }, 1600); };
        var fallback = function () { var r = document.createRange(); r.selectNodeContents(bib); var sel = getSelection(); sel.removeAllRanges(); sel.addRange(r); copy.textContent = "Selected, press Ctrl+C"; };
        try { navigator.clipboard.writeText(c.bibtex).then(done, fallback); } catch (e) { fallback(); }
      });
      links.append(show, copy);
      main.append(links, bib);
    } else if (c.url) main.append(links);
    kids.push(main);
    var meas = h("div", { class: "dc-meas", "aria-label": "Measured characteristics, the same for every set" });
    CARD_TILES.forEach(function (t) {
      var v = cardVal(ST.ds, t[0]), tile = h("div", { class: "dc-tile", title: t[3] });
      tile.append(h("span", { class: "l" }, t[1]));
      if (v == null) { tile.append(h("span", { class: "na" }, t[0] === "motion" ? "single images, no motion" : "not measured")); }
      else { tile.append(h("span", { class: "v" }, minus(v.toFixed(t[2]))), strip(t[0])); }
      meas.append(tile);
    });
    meas.append(h("p", { class: "dc-src" }, "Measured the same way on every set; the strip places " + LBL[ST.ds] + " (dark dot) among the other test sets."));
    var side = h("div", { class: "dc-side" }), g = c.collage, gsrc = g ? (window.DBIS_ROOT || "") + g.src : "";   /* 03.12: language pages are one folder down */
    if (g) {
      var img = h("img", { src: gsrc, width: g.w, height: g.h, decoding: "async", loading: "lazy",
        alt: "Eight blurry test frames of " + (c.name || LBL[ST.ds]) + ", from the strongest to the weakest blur" });
      side.append(h("figure", { class: "dc-shot" },
        h("a", { href: gsrc, target: "_blank", rel: "noopener", title: "Open the collage in full size" }, img),
        h("figcaption", {}, "Eight blurry test inputs, from the strongest blur (top left, " + fx(g.lo, 1) + " dB against the sharp frame) to the weakest (bottom right, " +
          fx(g.hi, 1) + " dB). The same rule for every set: evenly spaced quantiles of the input PSNR, one frame per " + g.unit + ".")));
    }
    side.append(meas);
    kids.push(side);
    box.replaceChildren.apply(box, kids);
  }

  /* ---------- start ---------- */
  /* 02.12: Metrics section: every score of the leaderboard with how it is computed here and its BibTeX, one copy box
     each, and all of them as one .bib file */
  (function () {
    var box = document.getElementById("mcite");
    if (!box) return;
    var B = {
      psnr: "@article{huynhthu2008psnr,\n  title   = {Scope of validity of {PSNR} in image/video quality assessment},\n  author  = {Huynh-Thu, Quan and Ghanbari, Mohammed},\n  journal = {Electronics Letters},\n  volume  = {44},\n  number  = {13},\n  pages   = {800--801},\n  year    = {2008}\n}",
      ssim: "@article{wang2004ssim,\n  title   = {Image quality assessment: from error visibility to structural similarity},\n  author  = {Wang, Zhou and Bovik, Alan C. and Sheikh, Hamid R. and Simoncelli, Eero P.},\n  journal = {IEEE Transactions on Image Processing},\n  volume  = {13},\n  number  = {4},\n  pages   = {600--612},\n  year    = {2004}\n}",
      lpips: "@inproceedings{zhang2018lpips,\n  title     = {The Unreasonable Effectiveness of Deep Features as a Perceptual Metric},\n  author    = {Zhang, Richard and Isola, Phillip and Efros, Alexei A. and Shechtman, Eli and Wang, Oliver},\n  booktitle = {IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},\n  pages     = {586--595},\n  year      = {2018}\n}",
      msssim: "@inproceedings{wang2003msssim,\n  title     = {Multiscale structural similarity for image quality assessment},\n  author    = {Wang, Zhou and Simoncelli, Eero P. and Bovik, Alan C.},\n  booktitle = {The Thirty-Seventh Asilomar Conference on Signals, Systems \\& Computers},\n  volume    = {2},\n  pages     = {1398--1402},\n  year      = {2003}\n}",
      dists: "@article{ding2022dists,\n  title   = {Image Quality Assessment: Unifying Structure and Texture Similarity},\n  author  = {Ding, Keyan and Ma, Kede and Wang, Shiqi and Simoncelli, Eero P.},\n  journal = {IEEE Transactions on Pattern Analysis and Machine Intelligence},\n  volume  = {44},\n  number  = {5},\n  pages   = {2567--2581},\n  year    = {2022}\n}",
      paq2piq: "@inproceedings{ying2020paq2piq,\n  title     = {From Patches to Pictures ({PaQ-2-PiQ}): Mapping the Perceptual Space of Picture Quality},\n  author    = {Ying, Zhenqiang and Niu, Haoran and Gupta, Praful and Mahajan, Dhruv and Ghadiyaram, Deepti and Bovik, Alan},\n  booktitle = {IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},\n  pages     = {3575--3585},\n  year      = {2020}\n}",
      musiq: "@inproceedings{ke2021musiq,\n  title     = {{MUSIQ}: Multi-scale Image Quality Transformer},\n  author    = {Ke, Junjie and Wang, Qifei and Wang, Yilin and Milanfar, Peyman and Yang, Feng},\n  booktitle = {IEEE/CVF International Conference on Computer Vision (ICCV)},\n  pages     = {5148--5157},\n  year      = {2021}\n}",
      clipiqa: "@inproceedings{wang2023clipiqa,\n  title     = {Exploring {CLIP} for Assessing the Look and Feel of Images},\n  author    = {Wang, Jianyi and Chan, Kelvin C. K. and Loy, Chen Change},\n  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},\n  volume    = {37},\n  number    = {2},\n  pages     = {2555--2563},\n  year      = {2023}\n}",
      based: "@inproceedings{alutis2023based,\n  title     = {{BASED}: Benchmarking, Analysis, and Structural Estimation of Deblurring},\n  author    = {Alutis, Nikita and Chistov, Egor and Dremin, Mikhail and Vatolin, Dmitriy},\n  booktitle = {IEEE International Conference on Visual Communications and Image Processing (VCIP)},\n  year      = {2023}\n}",
      pyiqa: "@misc{pyiqa,\n  title        = {{IQA-PyTorch}: PyTorch Toolbox for Image Quality Assessment},\n  author       = {Chen, Chaofeng and Mo, Jiadi},\n  year         = {2022},\n  howpublished = {https://github.com/chaofengc/IQA-PyTorch}\n}",
      ecc: "@article{evangelidis2008ecc,\n  title   = {Parametric Image Alignment Using Enhanced Correlation Coefficient Maximization},\n  author  = {Evangelidis, Georgios D. and Psarakis, Emmanouil Z.},\n  journal = {IEEE Transactions on Pattern Analysis and Machine Intelligence},\n  volume  = {30},\n  number  = {10},\n  pages   = {1858--1865},\n  year    = {2008}\n}"
    };
    var G = [
      ["Fidelity, against the sharp frame", [
        ["PSNR", "higher is better", "Per frame on 8-bit RGB outputs, averaged over every frame of the set. On RealBlur after the official ECC alignment.", "psnr"],
        ["SSIM", "higher is better", "Per frame on 8-bit RGB outputs, averaged over the set. On RealBlur after the official ECC alignment.", "ssim"],
        ["LPIPS", "lower is better", "AlexNet backbone, on the unaligned output.", "lpips"]]],
      ["Perceptual, against the sharp frame", [
        ["MS-SSIM", "higher is better", "pyiqa " + "defaults, fp32, on the stored lossless outputs.", "msssim"],
        ["LPIPS-VGG", "lower is better", "VGG backbone, pyiqa defaults, fp32. The same paper as LPIPS.", "lpips"],
        ["DISTS", "lower is better", "pyiqa defaults, fp32, on the stored lossless outputs.", "dists"]]],
      ["No sharp reference", [
        ["PaQ-2-PiQ", "higher is better", "pyiqa defaults, fp32, on the stored lossless outputs.", "paq2piq"],
        ["MUSIQ", "higher is better", "pyiqa defaults, fp32, on the stored lossless outputs.", "musiq"],
        ["CLIP-IQA+", "higher is better", "The trained CLIP-IQA+ of pyiqa, fp32, on the stored lossless outputs.", "clipiqa"],
        ["BASED-4", "higher is better", "The restored frame against its own blurry input: four convolutional features and a linear head fitted to a subjective study of deblurring.", "based"]]],
      ["What the scores rely on", [
        ["pyiqa", "toolbox", "The implementation of MS-SSIM, LPIPS-VGG, DISTS and the no-reference scores.", "pyiqa"],
        ["ECC alignment", "RealBlur", "The homography alignment of RealBlur's official evaluation, before PSNR and SSIM.", "ecc"]]]
    ];
    G.forEach(function (g) {
      var grid = h("div", { class: "mc-grid" });
      g[1].forEach(function (m) {
        grid.append(h("article", { class: "mc", id: "metric-" + m[0].toLowerCase().replace(/[^a-z0-9]+/g, "-") },
          h("div", { class: "mc-t" }, h("b", null, m[0]), h("span", null, m[1])), h("p", null, m[2]), copyBox(B[m[3]])));
      });
      box.append(h("div", { class: "mc-g" }, h("h3", null, g[0]), grid));
    });
    var all = Object.keys(B).map(function (k) { return B[k]; }).join("\n\n");
    box.append(h("div", { class: "mc-g mc-all" }, h("h3", null, "All of them"), copyBox(all, "deblurring-metrics.bib")));
  })();
  /* 02.12: datasets: a compact card per set opens its full card in a window; the profile of every set (radar) and the
     distribution of one frame characteristic over the sets (violins) */
  (function () {
    var dlg = document.getElementById("dsdlg"), src = document.getElementById("dset-full");
    if (dlg && src) {
      document.getElementById("dsdlg-x").addEventListener("click", function () { dlg.close(); });
      dlg.addEventListener("click", function (ev) { if (ev.target === dlg) dlg.close(); });
      document.querySelectorAll(".dcc").forEach(function (b) {
        b.addEventListener("click", function () {
          var card = document.getElementById("set-card-" + b.getAttribute("data-set"));
          if (!card) return;
          document.getElementById("dsdlg-t").textContent = card.getAttribute("data-name");
          document.getElementById("dsdlg-s").textContent = card.getAttribute("data-sub");
          var c = card.cloneNode(true); c.removeAttribute("id");
          document.getElementById("dsdlg-c").replaceChildren(c);
          c.querySelectorAll("[data-bib]").forEach(function (bt) {
            bt.addEventListener("click", function () {
              var t = ((D.datasets || {})[bt.getAttribute("data-bib")] || {}).bibtex || "";
              var done = function () { bt.textContent = "Copied"; setTimeout(function () { bt.textContent = "Copy BibTeX"; }, 1500); };
              try { navigator.clipboard.writeText(t).then(done, function () {}); } catch (e) { /* no clipboard */ }
            });
          });
          dlg.showModal();
        });
      });
    }
    var DD = D.dsDist || { chars: [], sets: {} }, CH = DD.chars, SS = SETS.filter(function (d) { return DD.sets[d]; });
    var radar = document.getElementById("ds-radar"), vio = document.getElementById("ds-violin");
    if (!CH.length || !SS.length || !radar || !dbisShown(radar)) return;   /* 03.12: hidden here */
    /* profiles: per characteristic the median of each set, scaled from the lowest set (centre) to the highest (edge);
       blur and detail are turned round so that further out always means harder */
    if (radar) {
      /* 02.12: one chart, an outline per set in the colour of the set; the line style tells how its blur is made */
      var lo = {}, hi = {}, GR = DD.group || {}, GN = (DD.groupNames || []).length ? DD.groupNames : [""], DASH = ["", "7 4", "1.5 4"];
      CH.forEach(function (c) {
        var v = SS.map(function (d) { var x = DD.sets[d][c.k]; return x ? x.q[2] : null; }).filter(function (x) { return x != null; });
        lo[c.k] = Math.min.apply(null, v); hi[c.k] = Math.max.apply(null, v);
      });
      var SHORT = { psnr_in: "Blur", grad_ratio: "Detail lost", nonuniform: "Non-uniform", highlights: "Highlights" };
      var axis = function (c) { return SHORT[c.k] || c.label; };
      var W = 560, H = 440, cx = W / 2, cy = H / 2, R = 158, n = CH.length;
      var ang = function (i) { return -Math.PI / 2 + 2 * Math.PI * i / n; };
      var rsvg = s("svg", { viewBox: "0 0 " + W + " " + H, class: "ds-rad", role: "img", "aria-label": "Profiles of the test sets, an outline per set" });
      [.25, .5, .75, 1].forEach(function (f) {
        rsvg.append(s("polygon", { class: "rd-grid", points: CH.map(function (c, i) {
          return (cx + R * f * Math.cos(ang(i))).toFixed(1) + "," + (cy + R * f * Math.sin(ang(i))).toFixed(1); }).join(" ") }));
      });
      CH.forEach(function (c, i) {
        var a = ang(i), ca = Math.cos(a);
        rsvg.append(s("line", { class: "rd-ax", x1: cx, y1: cy, x2: (cx + R * ca).toFixed(1), y2: (cy + R * Math.sin(a)).toFixed(1) }));
        var t = s("text", { class: "rd-l", x: (cx + (R + 14) * ca).toFixed(1), y: (cy + (R + 14) * Math.sin(a) + 4).toFixed(1),
          "text-anchor": Math.abs(ca) < .3 ? "middle" : ca > 0 ? "start" : "end" });
        t.textContent = axis(c); rsvg.append(t);
      });
      var layer = {}, shown = {}, leg = h("div", { class: "rd-leg" });
      var hlSet = function (d) {
        rsvg.classList.toggle("hl", !!d);
        SS.forEach(function (x) { layer[x].classList.toggle("on", x === d); });
        if (d) rsvg.append(layer[d]);   /* the set under the pointer comes to the front */
      };
      SS.forEach(function (d) {
        var g = s("g", { class: "rd-set", "data-set": d, style: "--c: var(--ds-" + d + ")" }), pts = [];
        CH.forEach(function (c, i) {
          var x = DD.sets[d][c.k];
          if (!x) return;
          var f = hi[c.k] > lo[c.k] ? (x.q[2] - lo[c.k]) / (hi[c.k] - lo[c.k]) : .5;
          if (c.inv) f = 1 - f;
          f = .06 + .94 * f;
          pts.push([cx + R * f * Math.cos(ang(i)), cy + R * f * Math.sin(ang(i)), c, x.q[2]]);
        });
        g.append(s("polygon", { class: "rd-area", "stroke-dasharray": DASH[GR[d] || 0] || null,
          points: pts.map(function (p) { return p[0].toFixed(1) + "," + p[1].toFixed(1); }).join(" ") }));
        pts.forEach(function (p) {
          var dot = s("circle", { class: "rd-dot", cx: p[0].toFixed(1), cy: p[1].toFixed(1), r: 4 });
          var tt = s("title"); tt.textContent = LBL[d] + ", " + p[2].label + ": median " + fx(p[3], 2); dot.append(tt);
          g.append(dot);
        });
        g.addEventListener("mouseenter", function () { hlSet(d); });
        g.addEventListener("mouseleave", function () { hlSet(null); });
        layer[d] = g; shown[d] = true; rsvg.append(g);
      });
      GN.forEach(function (gname, gi) {
        var ds = SS.filter(function (d) { return (GR[d] || 0) === gi; });
        if (!ds.length) return;
        var box = h("div", { class: "rd-lg" }, gname ? h("div", { class: "rd-lgh" }, gname) : null);
        ds.forEach(function (d) {
          var key = s("svg", { viewBox: "0 0 26 10", class: "rd-key", "aria-hidden": "true", style: "--c: var(--ds-" + d + ")" },
            s("line", { x1: 1, y1: 5, x2: 25, y2: 5, "stroke-dasharray": DASH[gi] || null }), s("circle", { cx: 13, cy: 5, r: 3.4 }));
          var b = h("button", { type: "button", class: "rd-li", "aria-pressed": "true", title: "Show or hide " + LBL[d] }, key, h("span", null, LBL[d]));
          b.addEventListener("mouseenter", function () { if (shown[d]) hlSet(d); });
          b.addEventListener("mouseleave", function () { hlSet(null); });
          b.addEventListener("focus", function () { if (shown[d]) hlSet(d); });
          b.addEventListener("blur", function () { hlSet(null); });
          b.addEventListener("click", function () {
            shown[d] = !shown[d]; b.setAttribute("aria-pressed", String(shown[d]));
            layer[d].style.display = shown[d] ? "" : "none";
            hlSet(shown[d] ? d : null);
          });
          box.append(b);
        });
        leg.append(box);
      });
      radar.append(rsvg, leg);
    }
    /* violins: one characteristic, a row per set: the histogram mirrored, the middle half as a bar, the median as a tick */
    if (vio) {
      var cur = "psnr_in", seg = document.getElementById("ds-vx");
      CH.forEach(function (c) {
        var b = h("button", { type: "button", "data-v": c.k, "aria-pressed": String(c.k === cur) }, c.label);
        b.addEventListener("click", function () { cur = c.k; seg.querySelectorAll("button").forEach(function (x) { x.setAttribute("aria-pressed", String(x === b)); }); draw(); });
        seg.append(b);
      });
      var draw = function () {
        var c = CH.filter(function (x) { return x.k === cur; })[0], rows = SS.filter(function (d) { return DD.sets[d][cur]; })
          .sort(function (x, y) { return ((DD.group || {})[x] || 0) - ((DD.group || {})[y] || 0); });   /* in the order of the radar legend */
        var W = 760, L = 96, Rm = 16, T = 8, RH = 34, B = 30, H = T + RH * rows.length + B;
        var X = function (v) { return L + (Math.max(c.lo, Math.min(c.hi, v)) - c.lo) / (c.hi - c.lo) * (W - L - Rm); };
        var svg = s("svg", { viewBox: "0 0 " + W + " " + H, class: "ds-vio", role: "img", "aria-label": "Distribution of " + c.label + " over the test sets" });
        rows.forEach(function (d, i) {
          var x = DD.sets[d][cur], cy = T + RH * i + RH / 2, half = RH * .42, nb = x.h.length, up = [], dn = [];
          x.h.forEach(function (v, j) {
            var px = (L + (j + .5) / nb * (W - L - Rm)).toFixed(1);
            up.push(px + "," + (cy - v * half).toFixed(1)); dn.unshift(px + "," + (cy + v * half).toFixed(1));
          });
          var t = s("text", { x: L - 10, y: cy + 4, "text-anchor": "end", class: "vi-l" }); t.textContent = LBL[d]; svg.append(t);
          svg.append(s("polygon", { points: up.concat(dn).join(" "), class: "vi-body", style: "--c: var(--ds-" + d + ")" }));
          svg.append(s("line", { x1: X(x.q[0]).toFixed(1), x2: X(x.q[4]).toFixed(1), y1: cy, y2: cy, class: "vi-whisk" }));
          svg.append(s("rect", { x: X(x.q[1]).toFixed(1), y: cy - 3, width: Math.max(1, X(x.q[3]) - X(x.q[1])).toFixed(1), height: 6, rx: 2, class: "vi-iqr" }));
          var m = s("circle", { cx: X(x.q[2]).toFixed(1), cy: cy, r: 3.6, class: "vi-med" });
          var tt = s("title"); tt.textContent = LBL[d] + ": median " + fx(x.q[2], 2) + ", middle half " + fx(x.q[1], 2) + " to " + fx(x.q[3], 2) + " (" + x.n + " frames)";
          m.append(tt); svg.append(m);
        });
        var ax = T + RH * rows.length + 6;
        svg.append(s("line", { x1: L, x2: W - Rm, y1: ax, y2: ax, class: "vi-axis" }));
        for (var k = 0; k <= 4; k++) {
          var v = c.lo + (c.hi - c.lo) * k / 4, px = X(v);
          var tk = s("text", { x: px.toFixed(1), y: ax + 16, "text-anchor": "middle", class: "vi-tick" }); tk.textContent = fx(v, Math.abs(c.hi - c.lo) < 5 ? 2 : 0); svg.append(tk);
        }
        vio.replaceChildren(svg);
        document.getElementById("ds-vn").textContent = c.label + ": " + c.about + ". Each row is one set: the shape is how its frames spread, the bar the middle half, the dot the median; the range runs from the 1st to the 99th percentile of all frames. Sets of single images have no motion.";
      };
      draw();
    }
  })();
  /* 02.12: every chart has a download button at its bottom right: a PNG of the figure (title, chart and legend), made in
     the browser by html-to-image, which loads on the first click */
  (function () {
    var LIB = "https://cdn.jsdelivr.net/npm/html-to-image@1.11.11/dist/html-to-image.js", libP = null;
    var lib = function () {
      if (window.htmlToImage) return Promise.resolve(window.htmlToImage);
      if (!libP) libP = new Promise(function (ok, bad) { var sc = document.createElement("script"); sc.src = LIB; sc.onload = function () { ok(window.htmlToImage); }; sc.onerror = bad; document.head.append(sc); });
      return libP;
    };
    var ICON = '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M8 2.5v8M4.5 7 8 10.5 11.5 7M3 13.5h10" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/></svg>';
    var figs = [];
    document.querySelectorAll("figure.fig, figure.dsum, figure.dfig, #anatomy .an-scroll, #an-strips").forEach(function (f) { if (figs.indexOf(f) < 0) figs.push(f); });
    figs.forEach(function (f, i) {
      if (f.querySelector(":scope > .dl-chart")) return;
      var name = (f.getAttribute("data-dl") || (f.querySelector("[id]") || {}).id || "chart-" + i).replace(/[^a-z0-9_-]+/gi, "-");
      var b = h("button", { type: "button", class: "dl-chart", title: "Download this chart as PNG", "aria-label": "Download this chart as PNG" });
      b.innerHTML = ICON;
      b.addEventListener("click", function () {
        b.disabled = true;
        lib().then(function (L) {
          var bg = getComputedStyle(document.body).backgroundColor;
          return L.toPng(f, { pixelRatio: 2, backgroundColor: bg, filter: function (n) { return !(n.classList && n.classList.contains("dl-chart")); } });
        }).then(function (url) {
          var a = h("a", { href: url, download: name + "_" + (window.DBIS ? DBIS.ds() : "") + ".png" });
          document.body.append(a); a.click(); a.remove();
        }).catch(function () { b.title = "The PNG could not be made in this browser"; }).then(function () { b.disabled = false; });
      });
      f.classList.add("dl-host");
      f.append(b);
    });
  })();
  /* 02.12: the frame viewer chooses its test set itself (the tabs live on the Benchmarks page) */
  (function () {
    var box = document.getElementById("fv-sets");
    if (!box) return;
    SETS.forEach(function (d) {
      var b = h("button", { type: "button", "data-v": d, "aria-pressed": String(d === ST.ds) }, h("i", { class: "dsw", "aria-hidden": "true", style: "background: var(--ds-" + d + ")" }), LBL[d]);
      b.addEventListener("click", function () { pickSet(d); });
      box.append(b);
    });
    document.addEventListener("dbis:set", function (e) {
      box.querySelectorAll("button").forEach(function (b) { b.setAttribute("aria-pressed", String(b.getAttribute("data-v") === e.detail)); });
    });
  })();
  window.DBIS = { pick: function (d) { if (SETS.indexOf(d) >= 0) pickSet(d); }, imgBase: D.imgBase || "", ds: function () { return ST.ds; }, rows: ROWS, metric: METRIC, label: LBL, h: h, s: s, bindTip: bindTip, esc: esc, fx: fx, minus: minus, sel: function (k) { ST.tr = "any"; var t = document.getElementById("tr"); if (t) t.value = "any"; ST.open[k] = true; ST.all = true; renderTable(); } };
  if (GROUPS.length > 1) seg("mg", pickGroup);
  /* 03.12 (speed): the chart first, then the table: the chart reads its width while the page has no table yet, and the
     table's ~8,000 boxes are laid out once, with the frame (same order in every handler below) */
  setCols(); head(); pfButtons(); drawPareto(); renderTable(); renderCard();
  var lastW = -1, pending = 0;   /* the width is first read in the observer's own first call, after layout */
  new ResizeObserver(function () {
    var w = document.documentElement.clientWidth;
    if (lastW < 0) { lastW = w; return; }
    if (Math.abs(w - lastW) < 8) return;
    lastW = w; cancelAnimationFrame(pending);
    pending = requestAnimationFrame(function () { drawPareto(); tbody.querySelectorAll("[data-strip]").forEach(function (b) { drawStrip(b, ROWS.find(function (r) { return r.key === b.getAttribute("data-strip"); })); }); });
  }).observe(document.body);
})();

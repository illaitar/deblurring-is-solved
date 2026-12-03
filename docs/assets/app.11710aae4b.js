
  /* theme button: flips light and dark and remembers the choice; without a choice the page follows the system */
  (function () {
    var b = document.getElementById("theme"), root = document.documentElement;
    var label = function () { var d = root.getAttribute("data-theme") === "dark"; b.setAttribute("aria-label", d ? "Switch to the light theme" : "Switch to the dark theme"); };
    label();
    b.addEventListener("click", function () {
      var t = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
      root.setAttribute("data-theme", t);
      try { localStorage.setItem("dbis-theme", t); } catch (e) { /* private mode: the choice lasts for this page */ }
      label();
    });
    if (window.matchMedia) {
      var mq = matchMedia("(prefers-color-scheme: dark)");
      var follow = function (e) {
        var stored = null;
        try { stored = localStorage.getItem("dbis-theme"); } catch (x) { stored = null; }
        if (stored !== "light" && stored !== "dark") { root.setAttribute("data-theme", e.matches ? "dark" : "light"); label(); }
      };
      /* 02.12: light by default, the system theme is no longer followed */
    }
  })();
  /* 03.12: language menu. Each language is the same page in its folder (English at the root); the choice is kept, so
     the English pages send this visitor on to it next time (head script) */
  (function () {
    var b = document.getElementById("lang-b"), m = document.getElementById("lang-m"), c = document.getElementById("lang-c");
    if (!b || !m) return;
    var NAMES = { en: "English", ru: "Русский", zh: "中文", es: "Español", pt: "Português", fr: "Français", de: "Deutsch", ja: "日本語", ko: "한국어" };
    var cur = window.DBIS_LANG || "en", have = window.DBIS_LANGS_BUILT || ["en"];
    if (have.length < 2) { document.getElementById("lang").hidden = true; return; }
    c.textContent = cur;
    var file = location.pathname.split("/").pop() || "index.html";
    have.forEach(function (l) {
      var a = document.createElement("a");
      a.href = (l === "en" ? "/" : "/" + l + "/") + file + location.hash;
      a.setAttribute("hreflang", l); a.setAttribute("lang", l); a.setAttribute("translate", "no");
      if (l === cur) a.setAttribute("aria-current", "true");
      a.append(NAMES[l] || l);
      var code = document.createElement("span"); code.textContent = l; a.append(code);
      a.addEventListener("click", function (e) {
        try { localStorage.setItem("dbis-lang", l); } catch (x) { /* private mode: the link still works */ }
        if (l === cur) { e.preventDefault(); close(); return; }
        a.href = (l === "en" ? "/" : "/" + l + "/") + file + location.hash;   /* the section the reader is at now */
      });
      var li = document.createElement("li"); li.append(a); m.append(li);
    });
    function open() { m.hidden = false; b.setAttribute("aria-expanded", "true"); var a = m.querySelector('[aria-current="true"]') || m.querySelector("a"); if (a) a.focus(); }
    function close() { m.hidden = true; b.setAttribute("aria-expanded", "false"); }
    b.addEventListener("click", function () { if (m.hidden) open(); else close(); });
    document.addEventListener("click", function (e) { if (!m.hidden && !e.target.closest("#lang")) close(); });
    document.addEventListener("keydown", function (e) {
      if (m.hidden) return;
      if (e.key === "Escape") { close(); b.focus(); }
      if (e.key === "ArrowDown" || e.key === "ArrowUp") {
        var as = Array.prototype.slice.call(m.querySelectorAll("a")), i = as.indexOf(document.activeElement);
        as[(i + (e.key === "ArrowDown" ? 1 : as.length - 1)) % as.length].focus(); e.preventDefault();
      }
    });
  })();

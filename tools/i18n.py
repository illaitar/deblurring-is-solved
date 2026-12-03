"""i18n.py: the site in other languages (03.12).

    python tools/i18n.py extract [--dom DOM.json]   # English pages in docs/ -> site/i18n/source.json (what to translate)
    python tools/i18n.py build                     # site/i18n/<lang>.json -> docs/<lang>/*.html + docs/assets/i18n.<lang>.*.js
    python tools/i18n.py check LANG                # what of source.json the language still lacks

English stays at the root. Every other language is the same set of pages one folder down (docs/ru/index.html, ...):
the text written into the HTML is translated here, so search engines and readers without JavaScript get it; the text
the page's scripts write later (tables, windows, captions) is translated in the browser by a small observer with the
same dictionary (docs/assets/i18n.<lang>.<hash>.js). Data, images and scripts stay at the root; the language pages
reach them through "../" (static links rewritten here, DBIS_ROOT for the scripts).

Keys are the English text with whitespace collapsed, every number and every method or test-set name replaced by {0},
{1}, ... in order (so a key survives new results), and the inline tags of a sentence by <t0>...</t0> (a tag with text
inside) or <t0/> (code, icons, line breaks: kept as they are). A translation must use the same tags; {n} may move.
A missing or malformed translation leaves the English text. Runs after tools/seo_pages.py (make_public calls it).
"""
import hashlib
import html
import json
import re
import sys
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
I18N = ROOT / "site" / "i18n"
SITE = "https://deblurring.io/"
LANGS = ["en", "ru", "zh", "es", "pt", "fr", "de", "ja", "ko"]
LOCALE = {"en": "en_US", "ru": "ru_RU", "zh": "zh_CN", "es": "es_ES", "pt": "pt_BR", "fr": "fr_FR", "de": "de_DE", "ja": "ja_JP", "ko": "ko_KR"}
HTML_LANG = {"zh": "zh-Hans", "pt": "pt-BR"}
PAGES = ["index.html", "benchmarks.html", "visualizations.html", "download.html", "history.html"]

VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}
RAW = {"script", "style"}
SKIP = {"script", "style", "pre", "textarea", "svg", "math", "template", "code"}     # never translated inside
ATOMIC = {"code", "kbd", "samp", "var", "svg", "img", "br", "wbr", "input", "math", "select", "textarea"}
PAIRED = {"a", "abbr", "b", "bdi", "cite", "dfn", "em", "i", "mark", "q", "s", "small", "span", "strong", "sub", "sup", "time", "u", "label"}
TATTR = {"alt", "title", "aria-label", "placeholder", "data-l", "data-sub", "data-tip"}
META = {("name", "description"), ("property", "og:title"), ("property", "og:description"),
        ("name", "twitter:title"), ("name", "twitter:description")}
LETTERS = re.compile(r"[A-Za-z]{2}")


# ------------------------------------------------------------------------------------------- numbers and names -> {n}
def names_from_payload():
    """Method names (row names) and test-set names: kept as they are, so one key serves every method and set."""
    pj = sorted(DOCS.glob("assets/payload.*.js"))
    names = set()
    if pj:
        s = pj[0].read_text(encoding="utf-8")
        P = json.loads(s[s.index("=") + 1:s.rindex(";")])
        names |= {r[k] for r in P.get("rows", []) for k in ("name", "key", "base") if r.get(k)}
        for v in (P.get("dbis") or {}).values():
            if isinstance(v, dict):
                names |= {m.get("name") for m in v.get("models", []) if isinstance(m, dict) and m.get("name")}
        names |= set((P.get("setLabel") or {}).values())
        names |= {d.get("name") for d in (P.get("datasets") or {}).values() if isinstance(d, dict) and d.get("name")}
    names |= {"GoPro", "REDS", "REDS val", "BSD", "DVD", "RealBlur-J", "RealBlur-R", "GS-Blur", "MIORe", "BSD 2ms/16ms"}
    # a name that is also an everyday word would swallow prose: only names with a capital, a digit or a sign
    return sorted({n for n in names if n and len(n) >= 2 and re.search(r"[A-Z0-9+]", n)}, key=lambda n: (-len(n), n))


NUM = r"[+\-−]?\d+(?:[.,]\d+)*"
# identifiers kept as they are too: model ids (dbis-..., dbisf-...), names with an underscore (files, sequences), and
# hyphenated names whose later parts carry a capital or a digit (MLWNet-BTLC-RealBlurR; not GoPro-trained)
IDENT = (r"dbisf?-[A-Za-z0-9+\-]+(?:\.[A-Za-z0-9]+)*|[A-Za-z0-9]+(?:_[A-Za-z0-9\-]+)+(?:\.[A-Za-z0-9]+)*"
         r"|[A-Z][A-Za-z0-9]*(?:[-+][A-Za-z0-9]*[A-Z0-9][A-Za-z0-9]*)+")


def make_re(names):
    alt = "|".join(re.escape(n) for n in names)
    return re.compile(r"(?<![A-Za-z0-9_+\-])(?:" + alt + r"|" + IDENT + r")(?![A-Za-z0-9_+])|(?<![A-Za-z0-9_.])" + NUM + r"(?![A-Za-z0-9_])")


def worth(key):
    """A key worth translating: some words left once names and numbers are out, and no legal text or code."""
    bare = re.sub(r"</?t\d+/?>|\{\d+\}", " ", key)
    if not LETTERS.search(bare):
        return False
    if re.search(r"Copyright|\(c\)|©|^#!|^(import|from|python|pip|git|net|out) |[{;]$|[^0-9]\}$|\$\w|=>|\w\(\)", key):   # a {n} at the end is fine
        return False
    return True


def norm(s, R):
    vals = []

    def sub(m):
        vals.append(m.group(0))
        return "{" + str(len(vals) - 1) + "}"
    # tag markers <t0>, </t0>, <t0/> carry digits after a letter, so the number pattern never takes them
    return R.sub(sub, s), vals


def squash(s):
    return re.sub(r"\s+", " ", s).strip()


# ------------------------------------------------------------------------------------------- a tree with offsets
class Node:
    __slots__ = ("tag", "attrs", "s", "se", "es", "e", "kids", "parent", "raw_start")

    def __init__(self, tag, attrs, s, se, parent):
        self.tag, self.attrs, self.s, self.se, self.es, self.e = tag, attrs, s, se, None, None
        self.kids, self.parent, self.raw_start = [], parent, None


class Text:
    __slots__ = ("s", "e", "parent")

    def __init__(self, s, e, parent):
        self.s, self.e, self.parent = s, e, parent


class Tree(HTMLParser):
    def __init__(self, src):
        super().__init__(convert_charrefs=False)
        self.src = src
        self.lines = [0]
        for m in re.finditer("\n", src):
            self.lines.append(m.end())
        self.root = Node("#root", [], 0, 0, None)
        self.cur = self.root
        self.text_at = None
        self.feed(src)
        self.close()
        self._flush(len(src))
        while self.cur is not self.root:
            self.cur.es = self.cur.e = len(src)
            self.cur = self.cur.parent

    def off(self):
        ln, col = self.getpos()
        return self.lines[ln - 1] + col

    def _flush(self, upto):
        if self.text_at is not None and upto > self.text_at:
            self.cur.kids.append(Text(self.text_at, upto, self.cur))
        self.text_at = None

    def handle_starttag(self, tag, attrs):
        o = self.off()
        self._flush(o)
        raw = self.get_starttag_text()
        n = Node(tag, attrs, o, o + len(raw), self.cur)
        n.raw_start = raw
        self.cur.kids.append(n)
        if tag in VOID:
            n.es = n.e = n.se
        else:
            self.cur = n

    def handle_startendtag(self, tag, attrs):
        o = self.off()
        self._flush(o)
        raw = self.get_starttag_text()
        n = Node(tag, attrs, o, o + len(raw), self.cur)
        n.raw_start = raw
        n.es = n.e = n.se
        self.cur.kids.append(n)

    def handle_endtag(self, tag):
        o = self.off()
        self._flush(o)
        e = self.src.index(">", o) + 1
        c = self.cur
        while c is not self.root and c.tag != tag:
            c = c.parent
        if c is self.root:
            return                                           # a stray end tag: ignore
        while self.cur is not c:                             # elements left open inside it end here
            self.cur.es = self.cur.e = o
            self.cur = self.cur.parent
        c.es, c.e = o, e
        self.cur = c.parent

    def _data(self):
        if self.text_at is None:
            self.text_at = self.off()

    def handle_data(self, d):
        self._data()

    def handle_entityref(self, name):
        self._data()

    def handle_charref(self, name):
        self._data()

    def handle_comment(self, d):
        self._flush(self.off())

    def handle_decl(self, d):
        self._flush(self.off())


def attr(n, k):
    for a, v in n.attrs:
        if a == k:
            return v
    return None


def skipped(n):
    if n.tag in SKIP:
        return True
    if attr(n, "translate") == "no":
        return True
    return "notranslate" in (attr(n, "class") or "").split()


def inline_only(n):
    """Every descendant is inline (a tag with text inside, or an atomic one)."""
    for k in n.kids:
        if isinstance(k, Text):
            continue
        if k.tag in ATOMIC or skipped(k):
            continue
        if k.tag in PAIRED and inline_only(k):
            continue
        return False
    return True


def direct_text(n, src):
    return any(isinstance(k, Text) and LETTERS.search(html.unescape(src[k.s:k.e])) for k in n.kids)


def has_letters(n, src):
    for k in n.kids:
        if isinstance(k, Text) and LETTERS.search(html.unescape(src[k.s:k.e])):
            return True
        if isinstance(k, Node) and k.tag in PAIRED and not skipped(k) and has_letters(k, src):
            return True
    return False


def segment_template(n, src):
    """(template with <tN> markers, the raw pieces for each marker)."""
    parts, marks = [], []

    def walk(m):
        for k in m.kids:
            if isinstance(k, Text):
                parts.append(html.unescape(src[k.s:k.e]))
            elif k.tag in ATOMIC or skipped(k) or k.tag not in PAIRED:
                i = len(marks)
                marks.append(("atom", src[k.s:k.e]))
                parts.append(f"<t{i}/>")
            else:
                i = len(marks)
                marks.append(("pair", src[k.s:k.se], src[k.es:k.e]))
                parts.append(f"<t{i}>")
                walk(k)
                parts.append(f"</t{i}>")
    walk(n)
    return squash("".join(parts)), marks


def collect(src, R):
    """Every piece of text of the page: (kind, start, end, key, values, extra)."""
    t = Tree(src)
    out = []

    def visit(n):
        if n.tag != "#root":
            # attributes
            for k, v in n.attrs:
                if v and k in TATTR and LETTERS.search(v):
                    key, vals = norm(squash(v), R)
                    out.append(("attr", n, k, key, vals, v))
            if n.tag == "meta":
                for kk in ("name", "property"):
                    if (kk, attr(n, kk)) in META and attr(n, "content"):
                        key, vals = norm(squash(attr(n, "content")), R)
                        out.append(("attr", n, "content", key, vals, attr(n, "content")))
            if skipped(n) or n.tag in RAW:
                return
            if n.tag != "head" and n.tag != "html" and n.tag != "body" and direct_text(n, src) and inline_only(n):
                tpl, marks = segment_template(n, src)
                key, vals = norm(tpl, R)
                if LETTERS.search(re.sub(r"</?t\d+/?>|\{\d+\}", "", key)):
                    out.append(("seg", n, None, key, vals, marks))
                for k in n.kids:                     # a select kept whole inside the sentence: its options too
                    if isinstance(k, Node) and k.tag == "select":
                        visit(k)
                return
        for k in n.kids:
            if isinstance(k, Text):
                raw = html.unescape(src[k.s:k.e])
                if LETTERS.search(raw) and n.tag not in RAW and not (n.tag != "#root" and skipped(n)):
                    key, vals = norm(squash(raw), R)
                    if LETTERS.search(re.sub(r"\{\d+\}", "", key)):
                        out.append(("text", k, None, key, vals, raw))
            else:
                visit(k)
    visit(t.root)
    return out


# ------------------------------------------------------------------------------------------- applying a translation
TOK = re.compile(r"</t(\d+)>|<t(\d+)/>|<t(\d+)>|\{(\d+)\}")


def render(tr, vals, marks):
    """Translated template -> HTML, or None when its tags or values do not match the English."""
    out, used, pos, stack = [], [], 0, []
    for m in TOK.finditer(tr):
        out.append(html.escape(tr[pos:m.start()], quote=False))
        pos = m.end()
        if m.group(4) is not None:
            i = int(m.group(4))
            if i >= len(vals):
                return None
            out.append(html.escape(vals[i], quote=False))
            continue
        i = int(m.group(1) or m.group(2) or m.group(3))
        if marks is None or i >= len(marks):
            return None
        mk = marks[i]
        if m.group(2) is not None:                       # <tN/>
            if mk[0] != "atom":
                return None
            out.append(mk[1])
            used.append(i)
        elif m.group(3) is not None:                     # <tN>
            if mk[0] != "pair":
                return None
            out.append(mk[1])
            stack.append(i)
            used.append(i)
        else:                                            # </tN>
            if not stack or stack[-1] != i:
                return None
            stack.pop()
            out.append(mk[2])
    out.append(html.escape(tr[pos:], quote=False))
    if stack or sorted(used) != list(range(len(marks or []))):
        return None
    return "".join(out)


def fill(tr, vals):
    if any(int(i) >= len(vals) for i in re.findall(r"\{(\d+)\}", tr)):
        return None
    return re.sub(r"\{(\d+)\}", lambda m: vals[int(m.group(1))], tr)


def rel(url):
    """A link of a page one folder down: other pages of the same set stay, everything else goes up one folder."""
    if not url or re.match(r"^(#|/|[a-zA-Z][a-zA-Z0-9+.\-]*:|\.\./)", url):
        return url
    path = re.split(r"[?#]", url, 1)[0]
    return url if path in PAGES else "../" + url


def apply(src, edits):
    """Non-overlapping edits (start, end, text), outermost first; the rest wait for the next pass."""
    edits.sort(key=lambda e: (e[0], -e[1]))
    keep, end = [], -1
    for e in edits:
        if e[0] >= end:
            keep.append(e)
            end = e[1]
    s = src
    for a, b, txt in reversed(keep):
        s = s[:a] + txt + s[b:]
    return s, len(keep)


def text_pass(src, R, D):
    edits, seen = [], 0
    for kind, n, a, key, vals, extra in collect(src, R):
        if kind == "attr":
            continue
        tr = D.get(key)
        seen += 1
        if tr is None:
            continue
        if kind == "seg":
            new = render(tr, vals, extra)
            if new is None:
                continue
            inner = src[n.se:n.es]                  # keep the whitespace around the text as it was
            new = inner[:len(inner) - len(inner.lstrip())] + new + inner[len(inner.rstrip()):]
            if new != inner:
                edits.append((n.se, n.es, new))
        else:
            new = fill(tr, vals)
            if new is None:
                continue
            raw = src[n.s:n.e]
            new = raw[:len(raw) - len(raw.lstrip())] + html.escape(new, quote=False) + raw[len(raw.rstrip()):]
            if new != raw:
                edits.append((n.s, n.e, new))
    s, k = apply(src, edits)
    return s, k, seen


def tag_pass(src, R, D):
    """Attributes worth translating, and the links of a page one folder down, in one rewrite of each start tag."""
    edits = []
    t = Tree(src)

    def every(n):
        for k in n.kids:
            if isinstance(k, Node):
                yield k
                yield from every(k)
    for n in every(t.root):
        if n.raw_start is None:
            continue
        changes = {}
        for k, v in n.attrs:
            if k in ("src", "href", "poster", "action") and v and rel(v) != v:
                changes[k] = rel(v)
            meta = n.tag == "meta" and k == "content" and any((kk, attr(n, kk)) in META for kk in ("name", "property"))
            if v and (k in TATTR or meta) and LETTERS.search(v):
                key, vals = norm(squash(v), R)
                tr = D.get(key)
                new = fill(tr, vals) if tr is not None else None
                if new is not None and new != v:
                    changes[k] = new
        if not changes:
            continue
        raw = n.raw_start
        for k, v in changes.items():
            pat = re.compile(r'(\s' + re.escape(k) + r'\s*=\s*)("[^"]*"|\'[^\']*\'|[^\s>]+)')
            raw = pat.sub(lambda m: m.group(1) + '"' + html.escape(v, quote=True) + '"', raw, count=1)
        edits.append((n.s, n.se, raw))
    return apply(src, edits)[0]


def translate_page(src, R, D, lang):
    """English page -> the page in LANG (static text, attributes, links; the head tags are done by the caller).
    Text in passes: a sentence is replaced whole, then what sits inside a kept part of it (a select's options)."""
    s, total, seen0 = src, 0, None
    for _ in range(4):
        s, k, seen = text_pass(s, R, D)
        seen0 = seen if seen0 is None else seen0
        total += k
        if not k:
            break
    return tag_pass(s, R, D), [total, seen0]


# ------------------------------------------------------------------------------------------- the browser half
RUNTIME = r"""
/* the text the page's scripts write, translated as it appears (tools/i18n.py); keys as in the static pages */
(function () {
  var I = window.__I18N; if (!I) return;
  var T = I.t, esc = function (s) { return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"); };
  var NUM = "[+\\-−]?\\d+(?:[.,]\\d+)*", RE, FR = null;
  try {
    RE = new RegExp("(?<![A-Za-z0-9_+\\-])(?:" + I.n.map(esc).join("|") + "|" + I.x + ")(?![A-Za-z0-9_+])|(?<![A-Za-z0-9_.])" + NUM + "(?![A-Za-z0-9_])", "g");
  } catch (e) { RE = new RegExp(NUM, "g"); }
  if (I.f && I.f.length) {
    var FM = {}; I.f.forEach(function (p) { FM[p[0]] = p[1]; });
    try { FR = new RegExp("(?<![A-Za-z])(?:" + I.f.map(function (p) { return esc(p[0]); }).join("|") + ")(?![A-Za-z])", "g"); } catch (e) { FR = null; }
  }
  var LET = /[A-Za-z]{2}/, SKIP = "script,style,pre,code,textarea,svg title,[translate=no],.notranslate";
  function norm(s) { var v = []; var k = s.replace(RE, function (m) { v.push(m); return "{" + (v.length - 1) + "}"; }); return [k, v]; }
  function tr(s) {
    var core = s.replace(/\s+/g, " ").trim();
    if (!LET.test(core)) return null;
    var n = norm(core), t = T[n[0]];
    if (t != null) {
      var out = t.replace(/\{(\d+)\}/g, function (m, i) { return n[1][+i] != null ? n[1][+i] : m; });
      return s.match(/^\s*/)[0] + out + s.match(/\s*$/)[0];
    }
    if (FR) {
      var hit = false, o = s.replace(FR, function (m) { hit = true; return FM[m]; });
      if (hit) return o;
    }
    return null;
  }
  var done = new WeakMap();
  function text(nd) {
    var d = nd.data;
    if (done.get(nd) === d) return;
    if (!LET.test(d)) { done.set(nd, d); return; }   /* 03.12 (speed): the cheap test first: no Latin word, nothing to do */
    var p = nd.parentElement; if (!p || p.closest(SKIP)) return;
    var t = tr(d);
    if (t != null && t !== nd.data) nd.data = t;
    done.set(nd, nd.data);
  }
  var AT = ["title", "aria-label", "placeholder", "alt"];
  function attrs(el) {
    if (!el.getAttribute) return;
    for (var i = 0, any = false; i < AT.length && !any; i++) { var a = el.getAttribute(AT[i]); any = !!(a && LET.test(a)); }
    if (!any || (el.closest && el.closest("[translate=no],.notranslate"))) return;   /* 03.12 (speed): the cheap test first */
    for (i = 0; i < AT.length; i++) {
      var v = el.getAttribute && el.getAttribute(AT[i]);
      if (v && LET.test(v)) { var t = tr(v); if (t != null && t !== v) el.setAttribute(AT[i], t); }
    }
  }
  function walk(root) {
    if (root.nodeType === 3) { text(root); return; }
    if (root.nodeType !== 1) return;
    if (root.matches && root.matches("script,style")) return;
    attrs(root);
    var w = document.createTreeWalker(root, NodeFilter.SHOW_TEXT | NodeFilter.SHOW_ELEMENT), n;
    while ((n = w.nextNode())) { if (n.nodeType === 3) text(n); else attrs(n); }
  }
  var busy = false;
  new MutationObserver(function (ms) {
    if (busy) return; busy = true;
    try {
      ms.forEach(function (m) {
        if (m.type === "characterData") text(m.target);
        else if (m.type === "attributes") attrs(m.target);
        else m.addedNodes.forEach(walk);
      });
    } finally { busy = false; }
  }).observe(document.documentElement, { childList: true, subtree: true, characterData: true, attributes: true, attributeFilter: AT });
  /* 03.12 (speed): no walk over the whole page: its static text is translated at build time, and this file loads before
     the scripts that write text (tools/i18n.py check: the walk changed nothing on any page) */
})();
"""


def js_fragments(R):
    """Pieces of text in the page scripts (shared assets): the fallback for text built from several parts."""
    seen = {}
    for p in sorted(DOCS.glob("assets/app.*.js")):
        code = p.read_text(encoding="utf-8")
        for m in re.finditer(r'"((?:\\.|[^"\\\n])*)"|\'((?:\\.|[^\'\\\n])*)\'', code):
            lit = m.group(1) if m.group(1) is not None else m.group(2)
            try:
                lit = json.loads('"' + lit.replace("\\'", "'").replace('"', '\\"').replace('\\\\"', '\\"') + '"')
            except ValueError:
                pass
            for piece in re.split(r"<[^>]+>", lit):
                s = squash(piece).strip(" ,.;:(")
                if len(s) < 4 or not re.search(r"[A-Za-z]{3,}", s):
                    continue
                if re.search(r"[{}();=<>#$_\\/]|\.[a-z]|\b(var|function|return|const|dbis\.)\b", s):   # code, selectors, paths
                    continue
                words = s.split()
                if len(words) < 3 and not (s[0].isupper() and len(words) == 2):   # a short lowercase piece: a class name
                    continue
                key, _ = norm(s, R)
                seen.setdefault(key, s)
    return seen


def cmd_extract(dom_file=None):
    names = names_from_payload()
    R = make_re(names)
    src = {}

    def add(key, kind, ex, where):
        if not worth(key):
            return
        e = src.setdefault(key, {"k": key, "kind": kind, "ex": ex if isinstance(ex, str) else "", "where": []})
        if where not in e["where"] and len(e["where"]) < 4:
            e["where"].append(where)
    for page in PAGES:
        p = DOCS / page
        if not p.exists():
            continue
        s = p.read_text(encoding="utf-8")
        for kind, n, a, key, vals, extra in collect(s, R):
            if kind == "seg":
                add(key, "html", s[n.se:n.es].strip()[:300], page)
            elif kind == "text":
                add(key, "text", squash(extra)[:300], page)
            else:
                add(key, "attr:" + a, squash(extra)[:300], page)
    if dom_file:
        for item in json.loads(Path(dom_file).read_text(encoding="utf-8")):
            raw = squash(item["t"])
            if not LETTERS.search(raw):
                continue
            key, _ = norm(raw, R)
            add(key, "dom" if item.get("a") is None else "dom:" + item["a"], raw[:300], item.get("p", "dom"))
    frags = js_fragments(R)
    nf = 0
    for key, ex in frags.items():
        if key not in src:
            add(key, "frag", ex, "js")
            nf += 1
    I18N.mkdir(parents=True, exist_ok=True)
    out = sorted(src.values(), key=lambda e: (e["kind"] == "frag", e["where"][0] if e["where"] else "", e["k"]))
    (I18N / "source.json").write_text(json.dumps({"names": names, "entries": out}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    words = sum(len(re.sub(r"</?t\d+/?>|\{\d+\}", " ", e["k"]).split()) for e in out)
    kinds = {}
    for e in out:
        kinds[e["kind"].split(":")[0]] = kinds.get(e["kind"].split(":")[0], 0) + 1
    print(f"i18n extract: {len(out)} keys ({kinds}), {words} words, {len(names)} names kept as they are")


def load(lang):
    f = I18N / f"{lang}.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text(encoding="utf-8"))
    return {k: v for k, v in d.items() if isinstance(v, str) and v.strip()}


def head_tags(page, lang, built):
    url = lambda lg: SITE + ("" if lg == "en" else lg + "/") + ("" if page == "index.html" else page)
    alts = "".join(f'<link rel="alternate" hreflang="{HTML_LANG.get(lg, lg)}" href="{url(lg)}">' for lg in built)
    alts += f'<link rel="alternate" hreflang="x-default" href="{url("en")}">'
    return alts, url(lang)


def cmd_build():
    names = names_from_payload()
    R = make_re(names)
    built = ["en"] + [lg for lg in LANGS[1:] if load(lg)]
    langs_js = json.dumps(built)
    assets = DOCS / "assets"
    for old in assets.glob("i18n.*.js"):
        old.unlink()
    report = []
    pages = [p for p in PAGES if (DOCS / p).exists()]
    src_entries = []
    if (I18N / "source.json").exists():
        src_entries = json.loads((I18N / "source.json").read_text(encoding="utf-8"))["entries"]
    for lang in built:
        D = load(lang) if lang != "en" else {}
        asset = None
        if lang != "en":
            frag = sorted(((e["k"], D[e["k"]]) for e in src_entries if e["kind"] == "frag" and e["k"] in D and "{" not in e["k"]),
                          key=lambda p: -len(p[0]))
            body = "window.__I18N=" + json.dumps({"t": D, "n": names, "x": IDENT, "f": frag}, ensure_ascii=False, separators=(",", ":")) + ";\n" + RUNTIME
            asset = f"i18n.{lang}.{hashlib.sha1(body.encode('utf-8')).hexdigest()[:10]}.js"
            (assets / asset).write_text(body, encoding="utf-8")
            (DOCS / lang).mkdir(exist_ok=True)
        for page in pages:
            en = (DOCS / page).read_text(encoding="utf-8")
            # the English page as built by seo_pages: drop what an earlier run of this script added
            en = re.sub(r"<!-- i18n -->.*?<!-- /i18n -->", "", en, flags=re.S)
            alts, own = head_tags(page, lang, built)
            if lang == "en":
                s = en
                st = [0, 0]
            else:
                s, st = translate_page(en, R, D, lang)
                s = re.sub(r'<html lang="en"', f'<html lang="{HTML_LANG.get(lang, lang)}"', s, count=1)
                s = re.sub(r'<link rel="canonical" href="[^"]*">', f'<link rel="canonical" href="{own}">', s, count=1)
                s = re.sub(r'<meta property="og:url" content="[^"]*">', f'<meta property="og:url" content="{own}">', s, count=1)
                s = s.replace('<meta property="og:type"', f'<meta property="og:locale" content="{LOCALE[lang]}"><meta property="og:type"', 1)
                # the dictionary for the text written later, loaded before the first script that writes any
                i = s.find('<script src="../assets/payload.')
                if i < 0:
                    i = s.find("<script src=")
                s = s[:i] + f'<!-- i18n --><script src="../assets/{asset}"></script><!-- /i18n -->\n' + s[i:]
            first = (f'<!-- i18n --><script>window.DBIS_LANGS_BUILT={langs_js};'
                     + (f'window.DBIS_LANG="{lang}";window.DBIS_ROOT="../";' if lang != "en" else "") + "</script>"
                     + alts + "<!-- /i18n -->")
            s = s.replace('<meta charset="utf-8">', '<meta charset="utf-8">' + first, 1)
            if lang == "en":
                (DOCS / page).write_text(s, encoding="utf-8")
            else:
                (DOCS / lang / page).write_text(s, encoding="utf-8")
                report.append((lang, page, st[0], st[1]))
    # the sitemap lists every language
    sm = DOCS / "sitemap.xml"
    if sm.exists() and len(built) > 1:
        x = sm.read_text(encoding="utf-8")
        x = re.sub(r"\n  <url><loc>" + re.escape(SITE) + r"(?:" + "|".join(LANGS[1:]) + r")/[^<]*</loc>.*?</url>", "", x)
        lastmod = re.search(r"<lastmod>([^<]+)</lastmod>", x)
        lm = f"<lastmod>{lastmod.group(1)}</lastmod>" if lastmod else ""
        add = "".join(f"\n  <url><loc>{SITE}{lg}/{'' if p == 'index.html' else p}</loc>{lm}</url>" for lg in built[1:] for p in pages)
        x = x.replace("\n</urlset>", add + "\n</urlset>")
        sm.write_text(x, encoding="utf-8")
    for lang in built[1:]:
        r = [x for x in report if x[0] == lang]
        print(f"i18n {lang}: " + ", ".join(f"{p} {a}/{b}" for _, p, a, b in r))
    print("i18n languages:", " ".join(built))


def cmd_check(lang):
    D = load(lang) or {}
    E = json.loads((I18N / "source.json").read_text(encoding="utf-8"))["entries"]
    miss = [e for e in E if e["k"] not in D]
    bad = []
    for e in E:
        t = D.get(e["k"])
        if t is None:
            continue
        a = sorted(re.findall(r"</?t\d+/?>", e["k"]))
        b = sorted(re.findall(r"</?t\d+/?>", t))
        va = sorted(set(re.findall(r"\{\d+\}", e["k"])))
        vb = sorted(set(re.findall(r"\{\d+\}", t)))
        if a != b or not set(vb) <= set(va):
            bad.append(e["k"])
    print(f"{lang}: {len(E) - len(miss)}/{len(E)} translated, {len(bad)} with wrong tags or values")
    for k in bad[:20]:
        print("  bad:", k[:120])
    return miss, bad


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "build"
    if cmd == "extract":
        cmd_extract(sys.argv[sys.argv.index("--dom") + 1] if "--dom" in sys.argv else None)
    elif cmd == "check":
        cmd_check(sys.argv[2])
    else:
        cmd_build()

"""Build the project site and the README tables from the result tables.

    python tools/build_site.py                 # docs/{index,benchmarks,visualizations,download}.html + docs/leaderboard.csv
                                               # (GitHub Pages, /docs folder; the pages come from tools/pages.py)
    python tools/build_site.py --fragment F    # also write the page without the <html>/<head>/<body> wrapper

Inputs (all under results/):
    master.json               one row per method and variant: per-set PSNR / SSIM / LPIPS, frames, status, size
    per_sequence.tsv          per-sequence scores of the same cells (key, set, sequence, frames, psnr, ssim, lpips)
    input_per_sequence.tsv    PSNR of the untouched blurry input per sequence (set, sequence, frames, psnr_in)

The page template is site/template.html. {{name}} placeholders are filled from FACTS, and the JSON payload replaces
/*__DATA__*/null. The README block between <!-- generated:start --> and <!-- generated:end --> is rewritten here too.
"""
import csv
import json
import re
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
SETS = ["gopro", "reds_val", "bsd2", "dvd", "realblur_j", "realblur_r", "gsblur", "miore"]
SET_LABEL = {"gopro": "GoPro", "reds_val": "REDS", "bsd2": "BSD", "dvd": "DVD", "realblur_j": "RealBlur-J",
             "realblur_r": "RealBlur-R", "gsblur": "GS-Blur", "miore": "MIORe"}
FULL = {"gopro": 1111, "reds_val": 3000, "bsd2": 3000, "dvd": 1000, "realblur_j": 980, "realblur_r": 980, "gsblur": 1000,
        "miore": 300}
VIDEO_SETS = SETS[:4]          # RealBlur, GS-Blur and MIORe hold single images: image methods only
# Mean PSNR of the blurry input over all protocol frames (frame-weighted, as the method scores are). RealBlur: the
# official evaluation (ECC alignment to the sharp image, as for the methods), filled from rb_cells.tsv when present.
INPUT_PSNR = {"gopro": 25.6401, "reds_val": 26.2657, "bsd2": 26.6321, "dvd": 27.2856}
TRAIN_LABEL = {"GoPro": "GoPro", "AiO-mix": "all-in-one mix", "GoPro+DVD+NFS": "GoPro + DVD + NFS",
               "DVD": "DVD", "REDS": "REDS", "BSD1": "BSD 1ms/8ms", "BSD2": "BSD 2ms/16ms", "BSD3": "BSD 3ms/24ms",
               "RealBlurJ": "RealBlur-J", "RealBlurR": "RealBlur-R", "RSBlur": "RSBlur", "HIDE": "HIDE", "NAH": "NAH",
               "REDS_ours": "REDS (retrained by us)", "GoPro_ours": "GoPro (retrained by us)",
               "RealBlur": "RealBlur (subset not stated)", "GoProRealBlurJ": "GoPro + RealBlur-J", "GoProREDS": "GoPro + REDS", "GoProBSDBRealBlurJ": "GoPro + BSD-B + RealBlur-J",
               "GoProBSDBRealBlurR": "GoPro + BSD-B + RealBlur-R", "GoProRealBlurR": "GoPro + RealBlur-R",
               "GoProRealBlur": "GoPro + RealBlur (inferred, not stated by the authors)",
               "REDSjpeg": "REDS with JPEG (NTIRE 2021)", "BSD": "BSD (exposure not stated)"}
# 01.12: the training sets of the 28.11 rows (mixes: no group, listed under "any set or mix")
TRAIN_LABEL.update({"UniMotionDeblur": "GoPro + HIDE + REDS + RSBlur + LOLBlur + RealBlur (UniMotionDeblur)",
                    "AIOBlur": "AIO-Blur: GoPro, RealBlur-J, ReLoBlur, LOLBlur, DPDD",
                    "OmniBlur": "OmniBlur: 3DGS scenes and high-frame-rate video (20 GoPro scenes among them)",
                    "HVD": "HVD: real handheld video, self-supervised", "PromptFixData": "PromptFix instruction data",
                    "DeblurDiffMix": "DeblurDiff synthetic and real blur mix"})
# The "Trained on" filter of the site offers single datasets only. Every exact training label belongs to at most one of
# them. A checkpoint trained on a mix of sets, or on a set that is not listed, has no group and shows under "any set".
TRAIN_GROUP = {"GoPro": "GoPro", "REDS": "REDS", "REDSjpeg": "REDS", "REDS_ours": "REDS", "BSD": "BSD", "BSD1": "BSD",
               "BSD2": "BSD", "BSD3": "BSD", "DVD": "DVD", "RealBlurJ": "RealBlur", "RealBlurR": "RealBlur", "RealBlur": "RealBlur"}
GROUP_ORDER = ["GoPro", "REDS", "BSD", "DVD", "RealBlur"]
# (row, test set) whose test clips were part of the checkpoint's training data: the REDS models of BasicSR (EDVR) and
# VRT 007 were trained on REDS train + val without REDS4, and our REDS test set is the official val split.
SEEN = {("EDVR-REDS", "reds_val"), ("VRT@REDS", "reds_val")}
# training label -> the test set it is in-domain for (the "trained on the test set" filter)
IN_DOMAIN = {"GoPro": "gopro", "REDS": "reds_val", "REDS_ours": "reds_val", "REDSjpeg": "reds_val", "BSD": "bsd2", "BSD1": "bsd2", "BSD2": "bsd2", "BSD3": "bsd2",
             "DVD": "dvd", "RealBlurJ": "realblur_j", "RealBlurR": "realblur_r", "GoPro_ours": "gopro"}
SITE_URL = "https://deblurring.io/"   # the GitHub Pages address (docs/ of the default branch)
AUTHORS = ["Nikita Alutis", "Egor Chistov"]
PYIQA = "0.1.16"  # envs/iqa/FREEZE.txt on the cluster

args = sys.argv[1:]
FRAGMENT = args[args.index("--fragment") + 1] if "--fragment" in args else None
# Viewer bundles (img/<set>/<n>.bin, about 230 MB) are hosted outside the repository when --img-base is given, e.g.
# https://huggingface.co/datasets/<owner>/<repo>/resolve/main/ ; the page then keeps only img/index.json.
IMG_BASE = args[args.index("--img-base") + 1] if "--img-base" in args else ""


def num(x, nd):
    return None if x is None or x == "" else round(float(x), nd)


# ---------------------------------------------------------------- rows
master = json.load(open(RES / "master.json", encoding="utf-8"))

seq_in = {}
for r in csv.DictReader((ln for ln in open(RES / "input_per_sequence.tsv", encoding="utf-8") if not ln.startswith("#")),
                        delimiter="\t"):
    seq_in.setdefault(r["sub"], {})[r["sequence"]] = float(r["psnr_in"])

seq_scores = {}
for r in csv.DictReader(open(RES / "per_sequence.tsv", encoding="utf-8"), delimiter="\t"):
    seq_scores.setdefault((r["key"], r["set"]), {})[r["sequence"]] = float(r["psnr"])

# Extra image-quality metrics (pyiqa, newbl/iqa on the cluster): iqa_cells.tsv per method and set, iqa_ref.tsv for the
# sharp frames (gt), the blurry input (input: no-reference metrics, input_fr: full-reference metrics against gt).
# A cell enters the page only when every stored frame of the run has been scored ("complete" = 1).
IQA = {"ms_ssim": "ms_ssim", "lpips-vgg": "lpips_vgg", "dists": "dists",
       "paq2piq": "paq2piq", "musiq": "musiq", "clipiqa+": "clipiqa", "maniqa": "maniqa", "based4": "based4"}
iqa_cell, iqa_ref, iqa_have = {}, {}, set()
# BASED-4 (based-metric package, restored frame against its blurry input) comes in the same two-table layout
for cells_f, ref_f in (("iqa_cells.tsv", "iqa_ref.tsv"), ("based_cells.tsv", "based_ref.tsv")):
    if (RES / cells_f).exists():
        for r in csv.DictReader(open(RES / cells_f, encoding="utf-8"), delimiter="\t"):
            if r["complete"] != "1":
                continue
            v = {js: round(float(r[k]), 4) for k, js in IQA.items() if r.get(k)}
            iqa_cell.setdefault((r["key"], r["set"]), {}).update(v)
            iqa_have |= set(v)
    if (RES / ref_f).exists():
        for r in csv.DictReader(open(RES / ref_f, encoding="utf-8"), delimiter="\t"):
            full_set = int(r["frames"]) == FULL[r["set"]]
            kind = "gt" if r["kind"] == "gt" else "input"
            if full_set:
                v = {js: round(float(r[k]), 4) for k, js in IQA.items() if r.get(k)}
                if r["kind"] == "input_fr" and r.get("lpips"):   # pyiqa lpips = the same AlexNet LPIPS as the runs
                    v["lpips"] = round(float(r["lpips"]), 4)
                iqa_ref.setdefault(r["set"], {}).setdefault(kind, {}).update(v)
# official RealBlur evaluation of the blurry input (rb_cells.tsv, dir _ref): PSNR and SSIM after ECC alignment
if (RES / "rb_cells.tsv").exists():
    for r in csv.DictReader(open(RES / "rb_cells.tsv", encoding="utf-8"), delimiter="\t"):
        if r["dir"] == "_ref" and int(r["images"]) == FULL[r["set"]]:
            INPUT_PSNR[r["set"]] = round(float(r["psnr"]), 4)
            iqa_ref.setdefault(r["set"], {}).setdefault("input", {})["ssim"] = round(float(r["ssim"]), 4)
# GS-Blur and MIORe (26.11): the mean over the test images of the blurry input's PSNR, from the frame table
# (results/frames/data/frames_<set>.json, column psnr_in, computed as eval/score.py does for the methods)
for ds in ("gsblur", "miore"):
    _ff = RES / "frames" / "data" / f"frames_{ds}.json"
    if _ff.exists():
        _fj = json.loads(_ff.read_text(encoding="utf-8"))
        _v = [x[_fj["cols"].index("psnr_in")] for x in _fj["frames"] if x[_fj["cols"].index("psnr_in")] is not None]
        if len(_v) == FULL[ds]:
            INPUT_PSNR[ds] = round(sum(_v) / len(_v), 4)

seq_names = {}
for ds in SETS:
    names = set(seq_in.get(ds, {}))
    for (k, d), v in seq_scores.items():
        if d == ds:
            names |= set(v)
    seq_names[ds] = sorted(names) if ds in VIDEO_SETS else []   # RealBlur: 980 single images, no per-sequence strip

rows = []
for r in master:
    row = {
        "key": r["key"], "base": r["base"], "name": r["name"], "variant": r["variant"], "task": r["task"],
        "family": r["cluster"], "year": int(r["year"]) if str(r["year"]).isdigit() else None,
        "venue": r["venue"] if r["venue"] not in ("-", "unknown") else "",
        "train": TRAIN_LABEL.get(r["train"], r["train"]), "tr": r["train"], "tg": TRAIN_GROUP.get(r["train"], ""),
        "gopro_trained": r["train"] == "GoPro",
        "dom": IN_DOMAIN.get(r["train"], ""),
        "params": num(r["params_M"], 3), "gmac": num(r["gmac"], 1), "ms": num(r["ms_720p"], 2), "s": {},
    }
    for ds in SETS:
        st = r.get(f"{ds}_status")
        if st not in ("ok", "partial") or r[f"{ds}_psnr"] is None:
            continue
        cell = {"psnr": num(r[f"{ds}_psnr"], 4), "ssim": num(r[f"{ds}_ssim"], 4), "lpips": num(r[f"{ds}_lpips"], 4),
                "n": r[f"{ds}_n"], "ok": st == "ok"}
        cell.update(iqa_cell.get((r["key"], ds), {}))
        if (r["key"], ds) in SEEN:
            cell["seen"] = 1
        sq = seq_scores.get((r["key"], ds))
        if sq:
            cell["seq"] = [round(sq[s], 3) if s in sq else None for s in seq_names[ds]]
        row["s"][ds] = cell
    rows.append(row)

def sets_of(r):
    return SETS if r["task"] == "image" else VIDEO_SETS


complete_all = [r for r in rows if all(ds in r["s"] and r["s"][ds]["ok"] for ds in sets_of(r))]
some = [r for r in rows if r["s"] and r not in complete_all]
none_yet = [r for r in rows if not r["s"]]
years = [int(r["year"]) for r in rows if str(r["year"]).isdigit()]
nr_names = [n for k, n in (("paq2piq", "PaQ-2-PiQ"), ("musiq", "MUSIQ"), ("clipiqa", "CLIP-IQA+"), ("maniqa", "MANIQA")) if k in iqa_have]
FACTS = {
    "n_rows": len(rows), "n_complete": len(complete_all), "n_some": len(some), "n_none": len(none_yet),
    # 02.12: the footer counts the unfinished variants only while there are some
    "complete_note": ("" if len(complete_all) == len(rows) else
                      f"<span>Numbers as of {date.today().isoformat()}. {len(complete_all)} of {len(rows)} variants scored on all their sets.</span>"),
    "n_methods": len({r["base"] for r in master}), "n_sets": len(SETS),
    "n_ckpt": len({(r["base"], r["train"]) for r in master}),
    "frames": f"{sum(FULL.values()):,}",
    "year0": min(years), "year1": max(years), "built": date.today().isoformat(),
    "authors": ", ".join(AUTHORS[:-1]) + " and " + AUTHORS[-1],
    "authors_html": "".join(f'<span class="au">{a}</span>' for a in AUTHORS),
    "iqa_note": ("<li>The perceptual and no-reference scores (MS-SSIM, LPIPS-VGG, DISTS, " + ", ".join(nr_names)
                 + ") are the defaults of pyiqa " + PYIQA
                 + ", computed in fp32 on the stored lossless outputs of each run. A row shows them once every frame of"
                 " the run is scored.</li>") if iqa_have - {"based4"} else "",
    "based_note": ("<li>BASED-4 (higher is better) scores the restored frame against its own blurry input, with no sharp"
                   " reference: four convolutional features and a linear head fitted to a subjective study of"
                   " deblurring results (BASED, VCIP 2023). It is computed on the stored lossless outputs.</li>")
                  if "based4" in iqa_have else "",
}

# ---------------------------------------------------------------- progress of the measurement program
# results/progress_cells.tsv: every possible (variant, test set, metric) cell and when it was done (tools/progress.py).
# Shown at the top of the site and of the README, as the numbers of the moment and their history.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import progress as PROG  # noqa: E402

PG = PROG.compute(RES / "progress_cells.tsv", {r["key"] for r in rows}, {r["key"]: r["base"] for r in master}) \
    if (RES / "progress_cells.tsv").exists() else None
# The best GoPro-trained row on GoPro (for the dashboard) and the GitHub stars at build time (the page refreshes them)
_bg = max((r for r in rows if r["gopro_trained"] and r["s"].get("gopro", {}).get("ok")), key=lambda r: r["s"]["gopro"]["psnr"], default=None)
BEST = (_bg["s"]["gopro"]["psnr"], _bg["name"], _bg["task"]) if _bg else (0.0, "", "")
REPO = "illaitar/deblurring-is-solved"
STARS = None
try:
    import urllib.request
    with urllib.request.urlopen(urllib.request.Request(f"https://api.github.com/repos/{REPO}",
                                                       headers={"User-Agent": "dbis-site-build"}), timeout=10) as _r:
        STARS = int(json.loads(_r.read().decode("utf-8")).get("stargazers_count"))
except Exception:
    STARS = None
if PG:
    _tiles = PROG.tiles(PG, BEST, len(SETS), "css")
    _tile = lambda v, l, s, sp: f'<div class="tile"><span class="v">{v}</span><span class="l">{l}</span><span class="s">{s}</span>{sp}</div>'  # noqa: E731
    _star = ('<a class="tile star" href="https://github.com/' + REPO + '" target="_blank" rel="noopener">'
             '<span class="v"><svg viewBox="0 0 16 16" aria-hidden="true"><path d="M8 1.6l1.9 4 4.3.5-3.2 2.9.9 4.3L8 11.1 4.1 13.3l.9-4.3L1.8 6.1l4.3-.5z" '
             'fill="currentColor"/></svg><span data-stars>' + (f"{STARS:,}" if STARS is not None else "–") + '</span></span>'
             '<span class="l">stars on GitHub</span><span class="s">' + REPO + '</span></a>')
    FACTS["progress_html"] = (
        '<div class="dash" aria-label="Key numbers">' + "".join(_tile(*x) for x in _tiles[:2]) + _star + "".join(_tile(*x) for x in _tiles[2:])
        + f'<p class="dash-n">A measurement is one method variant on one test set with one metric. The two small charts follow the '
          f'result files hour by hour, up to {PG["now"].strftime("%d %b %Y, %H:%M")} UTC.</p></div>')
else:
    FACTS["progress_html"] = ""
# the GitHub stars after the authors' names (24.11: the tiles are off the page for now; progress_html is kept for later)
FACTS["stars_html"] = (f'<a class="stars" href="https://github.com/{REPO}" target="_blank" rel="noopener" title="Stars of the repository on GitHub">'
                       '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M8 1.6l1.9 4 4.3.5-3.2 2.9.9 4.3L8 11.1 4.1 13.3l.9-4.3L1.8 6.1l4.3-.5z" '
                       'fill="currentColor"/></svg><span data-stars>' + (f"{STARS:,}" if STARS is not None else "–") + '</span>'
                       '<span class="sr"> stars on GitHub</span></a>')

# 08.12: the paper, arXiv:2612.10878, next to the authors' names and as BibTeX in Get started
ARXIV_ID = "2612.10878"
PAPER_URL = f"https://arxiv.org/abs/{ARXIV_ID}"
FACTS["paper_html"] = (f'<a class="paper" href="{PAPER_URL}" target="_blank" rel="noopener" title="The paper on arXiv" '
                       f'translate="no">arXiv:{ARXIV_ID}</a>')
FACTS["bibtex"] = '@misc{alutis2026deblurring,\n  title         = {Deblurring Is Solved: An Open Framework for Making Motion Deblurring Reproducible and Accessible},\n  author        = {Alutis, Nikita and Chistov, Egor and Vatolin, Dmitriy},\n  year          = {2026},\n  eprint        = {2612.10878},\n  archivePrefix = {arXiv},\n  primaryClass  = {cs.CV},\n  url           = {https://arxiv.org/abs/2612.10878}\n}'

# ---------------------------------------------------------------- the mark
# site/logo-inline.svg takes its colours from the page's CSS variables (it follows the theme button); __ID__ keeps the
# filter ids of its two copies apart. site/logo.svg, logo-dark.svg (README) and favicon.svg are copied to docs/.
# The d of both wordmarks is the real d of Geologica (600 in the bar, 700 in the title) with the shake and the iris
# drawn on it: site/dletter-<weight>.svg, made by logo/glyph_d.py from the font files the site loads.
_dl = lambda w: (ROOT / "site" / f"dletter-{w}.svg").read_text(encoding="utf-8") if (ROOT / "site" / f"dletter-{w}.svg").exists() else ""  # noqa: E731
FACTS["logo_bar"] = _dl(600).replace("__ID__", "lb")
FACTS["logo_hero"] = _dl(700).replace("__ID__", "lh")

# ---------------------------------------------------------------- dataset cards
# Static facts and citations: site/datasets.json (curated from the papers and dataset pages, see datasets_sources.json).
# Measured characteristics, the same for every set: medians over the test frames of results/frames/data/frames_<set>.json.
CARD_MEASURED = ["grad_ratio", "motion", "texture", "brightness", "highlights", "noise", "psnr_med"]
cards = json.loads((ROOT / "site" / "datasets.json").read_text(encoding="utf-8")) if (ROOT / "site" / "datasets.json").exists() else {}
for ds in SETS:
    f = RES / "frames" / "data" / f"frames_{ds}.json"
    meas = {}
    if f.exists():
        fj = json.loads(f.read_text(encoding="utf-8"))
        cols, fr = fj["cols"], fj["frames"]
        for c in CARD_MEASURED:
            if c in cols:
                v = sorted(x[cols.index(c)] for x in fr if x[cols.index(c)] is not None)
                if v:
                    meas[c] = round(v[len(v) // 2], 3)
        meas["sequences"] = len({x[0] for x in fr})
    cards.setdefault(ds, {})["measured"] = meas
# Collage of each card: site/collage/<set>.jpg, listed in site/collage/index.json with the frames it shows. Eight blurry
# test frames per set at evenly spaced quantiles of the input PSNR (1/16, 3/16, ..., 15/16), one per sequence
# (RealBlur: per scene), ordered from the strongest to the weakest blur.
COLLAGE = ROOT / "site" / "collage"
if (COLLAGE / "index.json").exists():
    for ds, c in json.loads((COLLAGE / "index.json").read_text(encoding="utf-8")).items():
        if ds in cards and (COLLAGE / c["file"]).exists():
            cards[ds]["collage"] = {"src": "collage/" + c["file"], "w": c["w"], "h": c["h"],
                                    "lo": c["frames"][0]["psnr_in"], "hi": c["frames"][-1]["psnr_in"],
                                    "unit": ("scene" if ds.startswith("realblur") or ds == "gsblur"
                                             else "image" if ds == "miore" else "sequence")}

# ---------------------------------------------------------------- 25.11 layout: tags, data cards, dbis numbers
TAGS = ROOT / "site" / "tags"


def _tag(name):
    return (TAGS / name).read_text(encoding="utf-8").replace("<svg ", '<svg class="dtag" ', 1)


FACTS["tag_dbis"], FACTS["tag_dbisf"] = _tag("dbis-plain-css.svg"), _tag("dbisf-plain-css.svg")
FACTS["tag_dbis_big"], FACTS["tag_dbisf_big"] = _tag("dbis-css.svg"), _tag("dbisf-css.svg")
DBIS_FILES = ["NAFNet-64.json", "BSSTNet.json", "DSTNetPlus-L.json", "Turtle.json"]      # results/dbis/<file>, each with a "site" block
class _DbisUrl:   # 08.12: two repositories, dbis-<method> in Illaitar/dbis and dbisf-<method> in Illaitar/dbisf (dbis.repo)
    def format(self, model):     # the rule of dbis.repo (the package is not on the path yet at this point)
        rp = "Illaitar/dbisf" if model.startswith("dbisf-") else "Illaitar/dbis"
        return f"https://huggingface.co/{rp}/resolve/main/{model}/"


DBIS_URL = _DbisUrl()   # the folder of a model on Hugging Face (dbis.url); None: "soon"
# 27.11: the dbis package for pip (pyproject.toml): distribution DBIS_DIST, installed from DBIS_FROM (a PEP 508 direct
# reference; "" once it is on PyPI), described as coming from DBIS_WHERE; its size in KB of code
DBIS_DIST, DBIS_FROM, DBIS_WHERE = "deblurring-is-solved", " @ git+https://github.com/illaitar/deblurring-is-solved", "GitHub"
DBIS_WHEEL_KB = 100
FACTS["dbis_pip"] = f"{DBIS_DIST}{DBIS_FROM}"
FACTS["dbis_pip_bsst"] = f"{DBIS_DIST}[bsst]{DBIS_FROM}"
FACTS["dbis_where"] = DBIS_WHERE
MINUS = "−"
DBS = [json.loads((RES / "dbis" / f).read_text(encoding="utf-8")) | {"_file": f} for f in DBIS_FILES]
def _faster(a, x):
    """The time of dbisf against the authors': "24 % faster" (less time) below 1.5 times, else "5.6× faster"."""
    return f"{a / x:.1f}&times; faster" if a / x >= 1.5 else f"{100 * (1 - x / a):.0f}&nbsp;% faster"


FACTS["dbisf_gains"] = ", ".join(       # the "What you get" row: time and weight size of every dbisf against the authors
    f'{_J["site"]["title"].split(",")[0]} <b>{_faster(_J["site"]["latency_ms"]["authors"], _J["site"]["latency_ms"]["dbisf"])}, weights '
    f'{_J["site"]["weights_bytes"]["authors"] / _J["site"]["weights_bytes"]["dbisf"]:.1f}&times; smaller</b>'
    for _J in DBS)


def _t(ms):
    return f"{ms:.1f} ms" if ms < 1000 else f"{ms / 1000:.1f} s"


def _times(a, x, word):
    q = a / x
    return ["same", False] if abs(q - 1) < .05 else [f"{q:.1f}× {word}", q > 1]


def _pct(x, a):
    p = 100 * (x / a - 1)
    return ["same", False] if abs(p) < 1 else [f"{MINUS if p < 0 else '+'}{abs(p):.0f} %", p < 0]


def _dpsnr(d):
    return ["same", False] if abs(d) < 5e-6 else [f"{MINUS if d < 0 else '+'}{abs(d):.5f} dB", False]


_rows = []
for _J in DBS:
    _s = _J["site"]
    _L, _W, _T, _P = _s["latency_ms"], _s["weights_bytes"], _s["load_s"], _s["gopro_psnr"]
    _rows.append(f'<tr class="grp"><th scope="rowgroup" colspan="5">{_s["title"]}</th></tr>')
    for _kd, _lab in (("authors", "authors' code"), ("dbis", FACTS["tag_dbis"]), ("dbisf", FACTS["tag_dbisf"])):
        _b = (lambda v: f"<b>{v}</b>") if _kd == "dbisf" else (lambda v: v)
        _rows.append(f'<tr><td>{_lab}</td><td>{_b(f"{_W[_kd] / 1e6:.0f} MB")}</td><td>{_T[_kd]:.2f} s</td>'
                     f'<td>{_b(_t(_L[_kd]))}</td><td>{_P[_kd]:.4f}</td></tr>')
FACTS["dbis_table"] = (
    '<div class="scroll whybox"><table class="dbt"><thead><tr><th scope="col">Model</th><th scope="col">Weights</th>'
    '<th scope="col">Load</th><th scope="col">Time per 720p frame</th><th scope="col">GoPro PSNR</th></tr></thead><tbody>'
    + "".join(_rows) + '</tbody></table></div><p class="fig-note">Load: a fresh process, from CUDA ready to the network with '
    'its weights on the GPU. Time: the benchmark\'s latency harness on one A100, 1280&times;720, batch 1, the three versions '
    'of a method on the same node. ' + " ".join(f'{J["site"]["title"].split(",")[0]}: {J["site"]["time_mode"]}.' for J in DBS) +
    ' PSNR: all 1,111 GoPro test frames. Every number: ' + ", ".join(f'<a href="https://github.com/illaitar/deblurring-is-solved/blob/main/results/dbis/{J["_file"]}">'
                                  f'results/dbis/{J["_file"]}</a>' for J in DBS) + '.</p>')
PF_SETS = ("gopro", "reds_val", "bsd2", "dvd")   # sets scored like the leaderboard (RealBlur here lacks its ECC alignment)


def _set_psnr(J, kd):
    """Mean PSNR of version kd on every set it was run on as the leaderboard runs the method (dbisf: the Pareto chart's
    orange points): the four video sets in quality.mean_psnr_db, or all_sets.mean_psnr_db for an image method."""
    q = J.get("all_sets", J["quality"])["mean_psnr_db"]
    return {ds: round(q[ds][kd], 5) for ds in PF_SETS if isinstance(q.get(ds), dict) and q[ds].get(kd) is not None}


DBIS_PAY = {}
for _J in DBS:
    _s = _J["site"]
    _L, _W, _T, _P = _s["latency_ms"], _s["weights_bytes"], _s["load_s"], _s["gopro_psnr"]
    DBIS_PAY[_s["row_key"]] = {
        "source": _s["source"], "checkpoint": _s["checkpoint"], "note": _s["note"], "extra_note": _s.get("extra_note"),
        "pip": _s.get("pip", "torch numpy safetensors zstandard"),
        "wheel": DBIS_DIST, "dist": DBIS_DIST, "from": DBIS_FROM, "where": DBIS_WHERE, "wheel_kb": DBIS_WHEEL_KB,
        "extra": "bsst" if _s["source"] == "BSSTNet" else None,     # torchvision for BSSTNet's deformable convolutions
        "authors": {"mb": round(_W["authors"] / 1e6), "ms": _L["authors"], "load": _T["authors"], "psnr": _P["authors"]},
        "models": [{"name": _s["models"][kd], "kind": kd, "ext": _s["ext"][kd], "file": _s["models"][kd] + _s["ext"][kd],
                    "about": _s.get("about", {}).get(kd), "mb": round(_W[kd] / 1e6), "ms": _L[kd], "load": _T[kd],
                    "psnr": _P[kd], "d_mb": _times(_W["authors"], _W[kd], "smaller"), "d_ms": _times(_L["authors"], _L[kd], "faster") if _L["authors"] / _L[kd] >= 1.5 else _pct(_L[kd], _L["authors"]),
                    "d_load": _times(_T["authors"], _T[kd], "faster"), "d_psnr": _dpsnr(_P[kd] - _P["authors"]),
                    "sets": _set_psnr(_J, kd),   # PSNR per set: the Pareto chart draws dbisf with it
                    "url": DBIS_URL.format(model=_s["models"][kd]) + _s["models"][kd] + _s["ext"][kd] if DBIS_URL else None}
                   for kd in ("dbis", "dbisf")]}
# 01.12: every row of the same GoPro checkpoint links to its hosted models: all variant rows (whole frame, TLC) of the
# methods with a site block, and the models without one that are on Hugging Face (results/dbis/hosted.json, written by
# tools/hf_hosted.py from the repository), matched to rows by method name
def _norm(x):
    x = re.sub(r"-GoPro$", "", str(x or "")).lower().replace("+", "plus")
    return re.sub(r"[^a-z0-9]", "", x)


sys.path.insert(0, str(ROOT))
import dbis as _DBIS  # noqa: E402
_HOSTED_F = RES / "dbis" / "hosted.json"
HOSTED = json.loads(_HOSTED_F.read_text(encoding="utf-8")) if _HOSTED_F.exists() else {}
# 01.12: the site blocks of the mass port (results/dbis/<source>.json with a row_key), tolerant of missing numbers
_row_keys = {_r["key"] for _r in rows}
for _f in sorted((RES / "dbis").glob("*.json")):
    if _f.name in DBIS_FILES or _f.name in ("anatomy.json", "hosted.json", "ports.json", "ports_merge.json"):
        continue
    _s = json.loads(_f.read_text(encoding="utf-8")).get("site") or {}
    _rk = _s.get("row_key")
    if not _rk or _rk not in _row_keys or _rk in DBIS_PAY:
        continue
    _L, _W, _P = _s.get("latency_ms") or {}, _s.get("weights_bytes") or {}, _s.get("gopro_psnr") or {}
    _ms = []
    for kd in ("dbis", "dbisf"):
        _n = (_s.get("models") or {}).get(kd)
        if not _n or _n not in HOSTED or _n not in _DBIS.MODELS:
            continue
        _file = _DBIS.MODELS[_n]["file"]
        _mb = round((_W.get(kd) or HOSTED[_n]["bytes"]) / 1e6)
        _ms.append({"name": _n, "kind": kd, "ext": "." + _file.rsplit(".", 1)[1], "file": _file, "about": None,
                    "status": (_s.get("status") or {}).get(kd), "mb": _mb, "ms": _L.get(kd), "psnr": _P.get(kd),
                    "d_mb": _times(_W["authors"], _W[kd], "smaller") if _W.get("authors") and _W.get(kd) else None,
                    "d_ms": (_times(_L["authors"], _L[kd], "faster") if _L["authors"] / _L[kd] >= 1.5 else _pct(_L[kd], _L["authors"]))
                            if _L.get("authors") and _L.get(kd) else None,
                    "d_psnr": _dpsnr(_P[kd] - _P["authors"]) if _P.get("authors") is not None and _P.get(kd) is not None else None,
                    "url": DBIS_URL.format(model=_n) + _file if DBIS_URL else None})
    if not _ms:
        continue
    DBIS_PAY[_rk] = {
        "source": _s.get("source"), "checkpoint": _s.get("checkpoint"), "note": _s.get("note"), "extra_note": _s.get("extra_note"),
        "pip": _s.get("pip", "torch numpy safetensors zstandard"), "wheel": DBIS_DIST, "dist": DBIS_DIST, "from": DBIS_FROM,
        "where": DBIS_WHERE, "wheel_kb": DBIS_WHEEL_KB, "extra": None,
        "authors": {"mb": round(_W["authors"] / 1e6) if _W.get("authors") else None, "ms": _L.get("authors"), "load": None,
                    "psnr": _P.get("authors")},
        "models": _ms}
_by_name = {}
for _r in rows:
    if _r["train"] == "GoPro":
        _by_name.setdefault(_norm(_r["name"]), []).append(_r["key"])
for _k, _v in list(DBIS_PAY.items()):
    _nm = next((_r["name"] for _r in rows if _r["key"] == _k), None)
    for _k2 in _by_name.get(_norm(_nm), []):
        DBIS_PAY.setdefault(_k2, _v)
_src = {}
for _n, _m in _DBIS.MODELS.items():
    if _n in HOSTED:
        _src.setdefault(_m["source"], []).append(_n)
for _s_, _names in sorted(_src.items()):
    _names.sort(key=lambda n: n.startswith("dbisf-"))     # dbis first, as in the site blocks
    for _k2 in _by_name.get(_norm(_s_), []):
        if _k2 in DBIS_PAY:
            continue
        DBIS_PAY[_k2] = {
            "source": _s_, "checkpoint": None, "note": None, "extra_note": None, "pip": "torch numpy safetensors zstandard",
            "wheel": DBIS_DIST, "dist": DBIS_DIST, "from": DBIS_FROM, "where": DBIS_WHERE, "wheel_kb": DBIS_WHEEL_KB,
            "extra": None, "authors": None,
            "models": [{"name": _n, "kind": "dbisf" if _n.startswith("dbisf-") else "dbis",
                        "ext": "." + _DBIS.MODELS[_n]["file"].rsplit(".", 1)[1], "file": _DBIS.MODELS[_n]["file"],
                        "about": None, "mb": round(HOSTED[_n]["bytes"] / 1e6),
                        "url": DBIS_URL.format(model=_n) + _DBIS.MODELS[_n]["file"] if DBIS_URL else None}
                       for _n in _names]}
for _v in DBIS_PAY.values():     # 01.12: the terms of the source, shown next to the download buttons
    _v.setdefault("terms", (_DBIS.SOURCES.get(_v.get("source")) or {}).get("license"))
# 01.12: the Download page: the package first (one call per model, weights fetched from Hugging Face), the raw weights
# second, then every hosted model as a catalog row whose Download button opens the download window of that checkpoint
def _terms(l):
    L = (l or "").lower()
    if not L or L.startswith("none") or "no license" in L or "states no license" in L:
        return "none", "no license stated"
    if any(x in L for x in ("non-commercial", "noncommercial", "by-nc", "academic public", "s-lab", "pi-lab")):
        return "nc", "non-commercial"
    if "gpl" in L:
        return "gpl", "AGPL" if "agpl" in L else "GPL"
    for k_, lab_ in (("apache", "Apache-2.0"), ("bsd", "BSD"), ("mit", "MIT"), ("cc by 4.0", "CC BY 4.0")):
        if k_ in L:
            return "ok", lab_
    return "other", (l or "")[:24]


_site_of = {}
for _f in sorted((RES / "dbis").glob("*.json")):
    if _f.name in ("anatomy.json", "hosted.json", "ports.json", "ports_merge.json"):
        continue
    _s = json.loads(_f.read_text(encoding="utf-8")).get("site") or {}
    if _s.get("source"):
        _site_of.setdefault(_s["source"], _s)
_row_of = {_r["key"]: _r for _r in rows}
_by_src = {}
for _n, _m in _DBIS.MODELS.items():
    if _n in HOSTED:
        _by_src.setdefault(_m["source"], []).append(_n)
_cat, _sp, _sz, _nst = [], [], [], {"exact": 0, "close": 0}
for _src, _names in _by_src.items():
    _s = _site_of.get(_src, {})
    _L, _W, _P = _s.get("latency_ms") or {}, _s.get("weights_bytes") or {}, _s.get("gopro_psnr") or {}
    _r = _row_of.get(_s.get("row_key"))
    _nm = _r["name"] if _r else _src
    _tr = _r["train"] if _r else ""
    _lic = (_DBIS.SOURCES.get(_src) or {}).get("license")
    _tc, _tl = _terms(_lic)
    # the key the window opens: the leaderboard row when it has our files, else a catalog-only entry
    _key = _r["key"] if _r and _r["key"] in DBIS_PAY else "src:" + _src
    if _key not in DBIS_PAY:
        _ms = []
        for _n in sorted(_names, key=lambda n: (n.startswith("dbisf-"), len(n), n)):
            _kd = "dbisf" if _n.startswith("dbisf-") else "dbis"
            _main = (_s.get("models") or {}).get(_kd) == _n
            _file = _DBIS.MODELS[_n]["file"]
            _ms.append({"name": _n, "kind": _kd, "ext": "." + _file.rsplit(".", 1)[1], "file": _file, "about": None,
                        "status": (_s.get("status") or {}).get(_kd) if _main else None, "mb": round(HOSTED[_n]["bytes"] / 1e6),
                        "ms": _L.get(_kd) if _main else None, "psnr": _P.get(_kd) if _main else None,
                        "d_mb": _times(_W["authors"], _W[_kd], "smaller") if _main and _W.get("authors") and _W.get(_kd) else None,
                        "d_ms": None, "d_psnr": _dpsnr(_P[_kd] - _P["authors"]) if _main and _P.get("authors") is not None and _P.get(_kd) is not None else None,
                        "url": DBIS_URL.format(model=_n) + _file if DBIS_URL else None})
        DBIS_PAY[_key] = {"source": _src, "checkpoint": _s.get("checkpoint"), "note": _s.get("note"), "extra_note": None,
                          "pip": "torch numpy safetensors zstandard", "wheel": DBIS_DIST, "dist": DBIS_DIST, "from": DBIS_FROM,
                          "where": DBIS_WHERE, "wheel_kb": DBIS_WHEEL_KB, "extra": None, "terms": _lic,
                          "authors": {"mb": round(_W["authors"] / 1e6) if _W.get("authors") else None, "ms": _L.get("authors"),
                                      "load": None, "psnr": _P.get("authors")},
                          "models": _ms, "_name": _nm, "_train": _tr}
    # 02.12: the main dbis / dbisf of this checkpoint (the site block's), the other files (TLC, tiled) as extra links
    _main = {kd: (_s.get("models") or {}).get(kd) for kd in ("dbis", "dbisf")}
    _sub = {"dbis": [], "dbisf": []}
    for _n in sorted(_names, key=lambda n: (n.startswith("dbisf-"), len(n), n)):
        _sub["dbisf" if _n.startswith("dbisf-") else "dbis"].append(_n)
    _cells = {}
    for kd in ("dbis", "dbisf"):
        _lst = _sub[kd]
        if not _lst:
            _cells[kd] = '<td class="dbc-c" data-l="' + kd + '"><span class="dbc-none">&ndash;</span></td>'
            continue
        _m0 = _main[kd] if _main[kd] in _lst else _lst[0]
        _mb = HOSTED[_m0]["bytes"] / 1e6
        _facts = [f"{_mb:.0f}&nbsp;MB" if _mb >= 10 else f"{_mb:.1f}&nbsp;MB"]
        _gain = []
        if kd == "dbis":
            _st = (_s.get("status") or {}).get("dbis") or "exact"
            if _m0 == _main["dbis"]:
                _nst[_st] = _nst.get(_st, 0) + 1
            _facts.append("the authors' outputs" if _st == "exact" else "close to the authors")
        else:
            if _L.get("authors") and _L.get("dbisf"):
                _q = _L["authors"] / _L["dbisf"]
                _sp.append(_q)
                if _q >= 1.05:
                    _gain.append(f"{_q:.1f}&times; faster")
            if _W.get("authors") and _W.get("dbisf"):
                _z = _W["authors"] / _W["dbisf"]
                _sz.append(_z)
                if _z >= 1.05:
                    _gain.append(f"{_z:.1f}&times; smaller")
            if _P.get("authors") is not None and _P.get("dbisf") is not None:
                _d = _P["dbisf"] - _P["authors"]
                _facts.append(f"GoPro {MINUS if _d < 0 else '+'}{abs(_d):.3f}&nbsp;dB")
        _url = DBIS_URL.format(model=_m0) + _DBIS.MODELS[_m0]["file"]
        _more = "".join(f' <a class="dbc-x" href="{DBIS_URL.format(model=_x) + _DBIS.MODELS[_x]["file"]}" download title="{_x}">'
                        f'{_x.split("-", 1)[1]}</a>' for _x in _lst if _x != _m0)
        _cells[kd] = (f'<td class="dbc-c" data-l="{kd}"><div class="dbc-w"><div class="dbc-i"><code>{_m0}</code>'
                      + (f'<b class="dbc-g">{" &middot; ".join(_gain)}</b>' if _gain else "")
                      + f'<span>{" &middot; ".join(_facts)}</span>'
                      + (f'<span class="dbc-more">also{_more}</span>' if _more else "")
                      + f'</div><a class="dbc-btn{" f" if kd == "dbisf" else ""}" href="{_url}" download="{_DBIS.MODELS[_m0]["file"]}" '
                      f'aria-label="Download {_m0}"><svg viewBox="0 0 16 16" aria-hidden="true"><path d="M8 2.5v8M4.5 7 8 10.5 11.5 7M3 13.5h10" '
                      f'fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/></svg>Download</a></div></td>')
    _q = " ".join([_nm, _src, _tr, " ".join(_names), _tl]).lower().replace('"', "")
    _cat.append((_nm, _tr, _key, _q, bool(_sub["dbisf"]), _tc,
                 f'<td class="dbc-tr" data-l="trained on">{_tr or "&ndash;"}</td>{_cells["dbis"]}{_cells["dbisf"]}'
                 f'<td class="dbc-tt" data-l="terms"><span class="dbc-t {_tc}" title="{(_lic or "").replace(chr(34), "")}">{_tl}</span></td>'))
# 02.12: one group (tbody) per method, its checkpoints GoPro first then by training set
_groups = {}
for _x in _cat:
    _groups.setdefault(_x[0], []).append(_x)
_tbodies = []
for _nm in sorted(_groups, key=str.lower):
    _g = sorted(_groups[_nm], key=lambda x: (x[1] != "GoPro", x[1]))
    _gq = " ".join(x[3] for x in _g)
    _gt = " ".join(sorted({x[5] for x in _g}))
    _rows_html = []
    for _i, _x in enumerate(_g):
        _head = (f'<th class="dbc-m" scope="rowgroup" rowspan="{len(_g)}"><b>{_nm}</b>'
                 f'<button type="button" class="dbc-use" data-k="{_x[2]}">How to use</button></th>' if _i == 0 else "")
        _rows_html.append(f"<tr>{_head}{_x[6]}</tr>")
    _tbodies.append(f'<tbody data-q="{_gq}" data-f="{1 if any(x[4] for x in _g) else 0}" data-t="{_gt}">' + "".join(_rows_html) + "</tbody>")
_cat = [(None, None, x) for x in _tbodies]
_med = lambda v: sorted(v)[len(v) // 2] if v else None
FACTS["dbisf_speed_med"] = f"{_med(_sp):.1f}" if _sp else None
FACTS["dbisf_speed_max"] = f"{max(_sp):.0f}" if _sp else None
FACTS["dbisf_size_med"] = f"{_med(_sz):.1f}" if _sz else None
_n_dbis = sum(1 for n in HOSTED if not n.startswith("dbisf-"))
_n_dbisf = len(HOSTED) - _n_dbis
_tcount = {}
for _src in _by_src:
    _k = _terms((_DBIS.SOURCES.get(_src) or {}).get("license"))[0]
    _tcount[_k] = _tcount.get(_k, 0) + 1
_HF, _HFF = f"https://huggingface.co/{_DBIS.HF_REPO}", f"https://huggingface.co/{_DBIS.HF_REPO_FAST}"
_GH = "https://github.com/illaitar/deblurring-is-solved"
_PIP = f'pip install "{DBIS_DIST}{DBIS_FROM}"'
FACTS["dbis_table"] = (
    '<style>'
    '.dl-two { display: grid; grid-template-columns: minmax(0, 7fr) minmax(0, 5fr); gap: 1rem; margin: .5rem 0 1.5rem; }'
    '@media (max-width: 52rem) { .dl-two { grid-template-columns: minmax(0, 1fr); } }'
    '.dl-card { border: 1px solid var(--ink-8); border-radius: 18px; padding: 1.25rem 1.3rem; display: grid; gap: .8rem; align-content: start; min-width: 0; background: var(--paper); }'
    '.dl-card.pri { background: var(--paper-2); border-color: transparent; }'
    '.dl-k { font: 500 var(--t-xs)/1 var(--mono); letter-spacing: .06em; text-transform: uppercase; color: var(--ink-56); }'
    '.dl-card h3 { margin: 0; font: 600 1.35rem/1.2 var(--display); letter-spacing: -.02em; }'
    '.dl-card p { margin: 0; font-size: var(--t-s); line-height: 1.55; color: var(--ink); }'
    '.dl-code { position: relative; min-width: 0; }'
    '.dl-code pre.code { margin: 0; background: var(--paper); font-size: .78rem; line-height: 1.75; padding: .9rem 1rem; white-space: pre; overflow-x: auto; }'
    '.dl-code .c { color: var(--ink-56); }'
    '.dl-btns { display: flex; flex-wrap: wrap; gap: .5rem; align-items: center; }'
    '.dl-btn { display: inline-flex; align-items: center; gap: .45rem; border-radius: 999px; padding: .6rem 1.1rem; font: 600 var(--t-s)/1 var(--sans); '
    'text-decoration: none; cursor: pointer; border: 1px solid var(--ink-16); color: var(--ink); background: var(--paper); }'
    '.dl-btn:hover { border-color: var(--ink-40); }'
    '.dl-btn.pri { background: var(--ink); color: var(--paper); border-color: var(--ink); }'
    '.dl-btn.pri:hover { background: var(--ink-72); border-color: var(--ink-72); }'
    '.dl-hf { font-size: 1.1em; line-height: 1; }'
    '.dbc-sum { font-size: var(--t-s); color: var(--ink); max-width: var(--read); margin: 0; }'
    '.dbc-sum b { color: var(--ink); }'
    '.dbc-ctl { display: flex; flex-wrap: wrap; gap: .5rem 1rem; align-items: center; margin: .6rem 0 .2rem; }'
    '.dbc-ctl input { font: inherit; font-size: var(--t-s); padding: .45rem .8rem; border-radius: 999px; border: 1px solid var(--ink-16); '
    'background: var(--paper); color: var(--ink); min-width: 0; width: min(18rem, 100%); }'
    '.dbc-n { font-size: var(--t-xs); color: var(--ink-56); margin-left: auto; }'
    '.dbc-wrap { position: relative; overflow-x: auto; border-top: 1px solid var(--ink-8); }'   # the .sr header stays inside
    '.dbc { width: 100%; border-collapse: collapse; font-size: var(--t-s); min-width: 48rem; }'
    '.dbc th { text-align: left; font: 500 var(--t-xs)/1.2 var(--mono); letter-spacing: .04em; text-transform: uppercase; color: var(--ink-40); '
    'padding: .7rem .6rem .5rem 0; border-bottom: 1px solid var(--ink-8); }'
    '.dbc td { padding: .7rem .6rem .7rem 0; border-bottom: 1px solid var(--ink-8); vertical-align: top; }'
    '.dbc tr:hover td { background: color-mix(in srgb, var(--paper-2) 60%, transparent); }'
    '.dbc-m b { font-weight: 600; } .dbc-m span { display: block; font-size: var(--t-xs); color: var(--ink-56); }'
    '.dbc-f { display: grid; gap: .1rem; } .dbc-f + .dbc-f { margin-top: .35rem; }'
    '.dbc-f code { font: 500 .78rem/1.3 var(--mono); }'
    '.dbc-f span { font-size: var(--t-xs); color: var(--ink-56); } .dbc-f span b { color: var(--fast); font-weight: 600; }'
    '.dbc-t { font-size: var(--t-xs); white-space: nowrap; padding: .15rem .5rem; border-radius: 999px; border: 1px solid var(--ink-16); color: var(--ink-72); }'
    '.dbc-t.nc, .dbc-t.gpl { border-color: color-mix(in srgb, var(--fast) 55%, transparent); color: var(--fast); }'
    '.dbc-t.none { border-style: dashed; color: var(--ink-56); }'
    '.dbc-a { text-align: right; padding-right: 0 !important; }'
    '.dbc-dl { font: 600 var(--t-xs)/1 var(--sans); padding: .5rem .85rem; border-radius: 999px; border: 1px solid var(--ink); background: var(--ink); '
    'color: var(--paper); cursor: pointer; white-space: nowrap; }'
    '.dbc-dl:hover { background: var(--ink-72); border-color: var(--ink-72); }'
    '.dbc-dl-m { display: none; margin-top: .5rem; }'
    '@media (max-width: 40rem) { .dbc-dl-m { display: inline-block; } .dbc-a, .dbc th:last-child { display: none; } }'
    '.dbc tbody + tbody tr:first-child > * { border-top: 1px solid var(--ink-16); }'
    '.dbc-h { vertical-align: bottom; } .dbc-h .dbc-logo { display: block; margin-bottom: .3rem; } .dbc-h .dbc-logo svg { height: 1.35rem; }'
    '.dbc-h > span:last-child { text-transform: none; letter-spacing: 0; font-family: var(--sans); color: var(--ink-56); }'
    '.dbc th.dbc-m { text-align: left; font: inherit; text-transform: none; letter-spacing: 0; color: var(--ink); padding: .8rem .8rem .8rem 0; vertical-align: top; }'
    '.dbc-m b { display: block; font: 600 1rem/1.25 var(--display); }'
    '.dbc-use { margin-top: .5rem; font: 500 var(--t-xs)/1 var(--sans); padding: .4rem .7rem; border-radius: 999px; border: 1px solid var(--ink-16); background: var(--paper); color: var(--ink-72); cursor: pointer; }'
    '.dbc-use:hover { border-color: var(--ink-40); color: var(--ink); }'
    '.dbc-tr { font-size: var(--t-xs); color: var(--ink-72); max-width: 11rem; }'
    '.dbc-c { min-width: 15rem; }'
    '.dbc-w { display: flex; gap: .75rem; align-items: flex-start; justify-content: space-between; }'
    '.dbc-i { display: grid; gap: .12rem; min-width: 0; } .dbc-i code { font: 500 .78rem/1.3 var(--mono); overflow-wrap: anywhere; }'
    '.dbc-i span { font-size: var(--t-xs); color: var(--ink-56); } .dbc-g { font-size: var(--t-xs); color: var(--fast); font-weight: 600; }'
    '.dbc-more { font-size: .7rem !important; } .dbc-x { color: var(--ink-56); margin-left: .35rem; } .dbc-x:hover { color: var(--ink); }'
    '.dbc-btn { flex: none; display: inline-flex; align-items: center; gap: .3rem; font: 600 var(--t-xs)/1 var(--sans); padding: .45rem .75rem; border-radius: 999px; '
    'border: 1px solid var(--ink-16); background: var(--paper); color: var(--ink); text-decoration: none; }'
    '.dbc-btn svg { width: .9rem; height: .9rem; } .dbc-btn:hover { border-color: var(--ink-40); }'
    '.dbc-btn.f { background: var(--ink); color: var(--paper); border-color: var(--ink); } .dbc-btn.f:hover { background: var(--ink-72); }'
    '.dbc-none { color: var(--ink-40); }'
    '@media (max-width: 40rem) { .dbc { min-width: 0; } .dbc thead { display: none; } .dbc tbody, .dbc tr, .dbc td, .dbc th { display: block; width: auto; }'
    ' .dbc td, .dbc th { border-bottom: 0 !important; padding: .35rem 0 !important; } .dbc tr { padding: .3rem 0 .6rem; border-bottom: 1px solid var(--ink-8); }'
    ' .dbc td[data-l]::before { content: attr(data-l); display: block; font: 500 .66rem/1.4 var(--mono); letter-spacing: .05em; text-transform: uppercase; color: var(--ink-40); }'
    ' .dbc-tr { max-width: none; } .dbc-c { min-width: 0; } .dbc-wrap { overflow: visible; } }'
    '</style>'
    '<div class="dl-two">'
    '<section class="dl-card pri" id="dl-pkg" aria-label="Install the package"><span class="dl-k">Recommended</span><h3>Install the package</h3>'
    f'<p>One call for every one of the {len(HOSTED)} models. The weight file comes from Hugging Face on first use, its sha256 is checked, and '
    'the network runs in plain PyTorch with the settings of the leaderboard (tiles, windows, precision).</p>'
    f'<div class="dl-code"><pre class="code" id="dl-pip">{_PIP}\n\nimport dbis\nnet = dbis.load("dbisf-NAFNet-64")   <span class="c"># any model below</span>\n'
    'out = net.restore(frames)            <span class="c"># an image, a clip or a video</span></pre></div>'
    '<div class="dl-btns"><button type="button" class="dl-btn pri" id="dl-copy">Copy</button>'
    f'<a class="dl-btn" href="{_GH}" target="_blank" rel="noopener">GitHub &nearr;</a>'
    f'<a class="dl-btn" href="{_HF}" target="_blank" rel="noopener"><span class="dl-hf" aria-hidden="true">&#129303;</span>dbis &nearr;</a>'
    f'<a class="dl-btn" href="{_HFF}" target="_blank" rel="noopener"><span class="dl-hf" aria-hidden="true">&#129303;</span>dbisf &nearr;</a></div></section>'
    '<section class="dl-card" id="dl-raw" aria-label="Raw weights"><span class="dl-k">Or by hand</span><h3>Raw weights</h3>'
    '<p>Each model is a folder on Hugging Face, the dbis versions in Illaitar/dbis and the dbisf versions in Illaitar/dbisf: its weight file (.safetensors for dbis, .wpk for dbisf, which the package unpacks), a JSON '
    'card and the terms of its source. The Download button of a row below lists its files.</p>'
    f'<div class="dl-btns"><a class="dl-btn" href="{_HF}/tree/main" target="_blank" rel="noopener"><span class="dl-hf" aria-hidden="true">&#129303;</span>'
    f'Browse dbis &nearr;</a><a class="dl-btn" href="{_HFF}/tree/main" target="_blank" rel="noopener"><span class="dl-hf" aria-hidden="true">&#129303;</span>Browse dbisf &nearr;</a><a class="dl-btn" href="leaderboard.csv">Every score (CSV)</a></div></section>'
    '</div>'
    f'<p class="dbc-sum" id="dbc-top"><b>{len(HOSTED)} models</b> of <b>{len(_by_src)}</b> released checkpoints: <b>{_n_dbis} dbis</b> '
    f'({_nst.get("exact", 0)} give the authors\' outputs exactly, {_nst.get("close", 0)} within a small difference) and '
    f'<b>{_n_dbisf} dbisf</b>' + (f', {FACTS["dbisf_speed_med"]}&times; faster than the authors\' code on median and up to '
                                   f'{FACTS["dbisf_speed_max"]}&times;, weights {FACTS["dbisf_size_med"]}&times; smaller on median' if _sp else "") +
    f'. Every file keeps the terms of its source: {_tcount.get("ok", 0)} permissive, {_tcount.get("gpl", 0)} GPL or AGPL, '
    f'{_tcount.get("nc", 0)} non-commercial, {_tcount.get("none", 0)} with no license stated.</p>'
    '<div class="dbc-ctl"><input type="search" id="dbc-q" placeholder="Find a method or a training set" aria-label="Find a model">'
    '<span class="seg" role="group" aria-label="Show" id="dbc-f">'
    '<button type="button" data-v="all" aria-pressed="true">All</button>'
    '<button type="button" data-v="dbisf" aria-pressed="false">With dbisf</button>'
    '<button type="button" data-v="ok" aria-pressed="false">Permissive terms</button></span>'
    f'<span class="dbc-n" id="dbc-n">{len(_cat)} of {len(_cat)} methods</span></div>'   # 03.12: in the HTML, so the page translations have it
    '<div class="dbc-wrap"><table class="dbc" id="dbc"><thead><tr><th scope="col">Method</th><th scope="col">Trained on</th>'
    f'<th scope="col" class="dbc-h"><span class="dbc-logo">{FACTS["tag_dbis"]}</span><span>the authors\' outputs</span></th>'
    f'<th scope="col" class="dbc-h"><span class="dbc-logo">{FACTS["tag_dbisf"]}</span><span>faster and lighter</span></th>'
    '<th scope="col">Terms</th></tr></thead>'
    + "".join(x[2] for x in _cat) + '</table></div>'
    '<script>(function () {'
    'var q = document.getElementById("dbc-q"), seg = document.getElementById("dbc-f"), n = document.getElementById("dbc-n");'
    'if (!q || !seg) return; var f = "all", rows = Array.prototype.slice.call(document.querySelectorAll("#dbc tbody"));'
    'function apply() { var t = q.value.trim().toLowerCase(), k = 0; rows.forEach(function (r) {'
    'var ok = (!t || r.getAttribute("data-q").indexOf(t) >= 0) && (f === "all" || (f === "dbisf" ? r.getAttribute("data-f") === "1" : (" " + r.getAttribute("data-t") + " ").indexOf(" ok ") >= 0));'
    'r.hidden = !ok; if (ok) k++; }); n.textContent = k + " of " + rows.length + " methods"; }'
    'q.addEventListener("input", apply);'
    'seg.addEventListener("click", function (e) { var b = e.target.closest("button"); if (!b) return; f = b.getAttribute("data-v");'
    'seg.querySelectorAll("button").forEach(function (x) { x.setAttribute("aria-pressed", String(x === b)); }); apply(); });'
    'if (q.value) apply();'   # 03.12: the count is in the HTML; a search box the browser refilled still filters
    'var cp = document.getElementById("dl-copy"), pre = document.getElementById("dl-pip");'
    'if (cp && pre) cp.addEventListener("click", function () { var t = pre.textContent.replace(/ +#.*$/gm, "");'
    'var done = function () { cp.textContent = "Copied"; setTimeout(function () { cp.textContent = "Copy"; }, 1500); };'
    'try { navigator.clipboard.writeText(t).then(done, function () {}); } catch (e) {} });'
    '})();</script>'
    '<h3 class="an-sub" style="margin-top:1.8rem">Four methods in detail: load time and speed on one A100</h3>'
    + FACTS["dbis_table"])
REPOS = json.loads((ROOT / "site" / "method_repos.json").read_text(encoding="utf-8"))
DATA_CARDS = [  # set, name, pairs, size, blur, license, authors' page
    ("gopro", "GoPro", "1,111 pairs", "1280&times;720", "", "CC BY 4.0", "https://seungjunnah.github.io/Datasets/gopro.html"),
    ("reds_val", "REDS val", "3,000 pairs", "1280&times;720", "", "CC BY 4.0", "https://seungjunnah.github.io/Datasets/reds.html"),
    ("bsd2", "BSD 2ms/16ms", "3,000 pairs", "640&times;480", "real blur", "no license stated", "https://github.com/zzh-tech/ESTRNN"),
    ("dvd", "DVD", "1,000 pairs", "1280&times;720", "", "no license stated", "https://www.cs.ubc.ca/labs/imager/tr/2017/DeepVideoDeblurring/"),
    ("realblur_j", "RealBlur-J", "980 images", "&asymp;670&times;760", "real blur", "CC BY 4.0", "https://github.com/rimchang/RealBlur"),
    ("realblur_r", "RealBlur-R", "980 images", "&asymp;680&times;773", "real blur", "CC BY 4.0", "https://github.com/rimchang/RealBlur"),
    ("gsblur", "GS-Blur", "1,000 images", "480&times;270 to 1920&times;1080", "", "no license stated", "https://github.com/dongwoohhh/GS-Blur"),
    ("miore", "MIORe", "300 images", "1920&times;1080", "", "no license stated", "https://github.com/george200150/MIORe"),
]
# 02.12: the datasets part of Visualizations: a compact card per set (its collage, name, venue and year, kind, size and how
# its blur is made) that opens the full card in a window, and the per-frame characteristics of every set for the profile
# (radar) and distribution (violin) charts
DATA_GROUPS = [
    ("Averaged from high-speed video", "Synthetic: consecutive frames of a 240 to 1000 fps video averaged into one blurry frame.",
     ["gopro", "reds_val", "dvd", "miore"]),
    ("Captured with a beam splitter", "Real: a blurry and a sharp camera see the same scene at the same moment.",
     ["bsd2", "realblur_j", "realblur_r"]),
    ("Rendered from 3D scenes", "Synthetic: Gaussian splats rendered along a camera path, with sensor noise added.", ["gsblur"]),
]
_GSHORT = {"gopro": "averaged video", "reds_val": "averaged video", "dvd": "averaged video", "miore": "averaged video",
           "bsd2": "beam splitter", "realblur_j": "beam splitter", "realblur_r": "beam splitter", "gsblur": "rendered 3D"}
_DC = {x[0]: x for x in DATA_CARDS}
_esc = lambda t: str(t or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
_compact, _full = [], []
for _g, _gd, _sets in DATA_GROUPS:
    for ds in _sets:
        _, nm, n, size, blur, lic, url = _DC[ds]
        c = cards.get(ds, {})
        col = c.get("collage")
        img = (f'<img src="{col["src"]}" alt="Blurry test frames of {_esc(nm)}" loading="lazy">' if col else '<span class="ph">being scored</span>')
        kind = "video" if ds in VIDEO_SETS else "single images"
        _compact.append(
            f'<button type="button" class="dcc" data-set="{ds}" aria-haspopup="dialog"><span class="dcc-img">{img}</span>'
            f'<span class="dcc-t"><b><i class="dsw" style="background: var(--ds-{ds})" aria-hidden="true"></i>{nm}</b><span>{_esc(c.get("venue"))} {_esc(c.get("year"))}</span></span>'
            f'<span class="dcc-f">{kind} &middot; {n}</span><span class="dcc-g">{_GSHORT[ds]}</span></button>')
        facts = [("Scored here", c.get("used_here")), ("Blur", c.get("blur_source")), ("Camera", c.get("capture")),
                 ("Licence", c.get("licence") or lic)]
        dl = "".join(f"<div><dt>{k}</dt><dd>{_esc(v)}</dd></div>" for k, v in facts if v)
        lb = f'<a href="benchmarks.html#set-{ds}">Leaderboard on {nm} &rarr;</a>' if ds in SETS else ""
        bib = f'<button type="button" class="dset-bib" data-bib="{ds}">Copy BibTeX</button>' if c.get("bibtex") else ""
        _full.append(
            f'<article class="dset" id="set-card-{ds}" data-name="{nm}" data-sub="{_g}: {_esc(c.get("venue"))} {_esc(c.get("year"))}">'
            f'<div class="dset-img">{img}</div><div class="dset-txt"><p class="dset-d">{_esc(c.get("description"))}</p>'
            f'<dl class="dset-f">{dl}</dl><div class="dset-l">{lb}<a href="{url}" target="_blank" rel="noopener">Authors\' release &nearr;</a>{bib}</div>'
            f'</div></article>')
FACTS["data_cards"] = '<div class="dcc-grid">' + "".join(_compact) + '</div><div id="dset-full" hidden>' + "".join(_full) + "</div>"

# per-frame characteristics of every set (results/frames/data/frames_<set>.json): quantiles and a 36-bin histogram on a
# range shared by the sets (1st to 99th percentile of all frames), for the violins; medians for the profiles
DS_CHARS = [("psnr_in", "Blur", "PSNR of the blurry input, dB (lower: stronger blur)", True),
            ("grad_ratio", "Detail left", "mean gradient of the input over the sharp frame (lower: more detail lost)", True),
            ("motion", "Motion", "median optical flow between sharp frames, px per frame (video sets)", False),
            ("nonuniform", "Non-uniform motion", "spread of the flow over its median (video sets)", False),
            ("texture", "Texture", "mean gradient of the sharp frame", False),
            ("brightness", "Brightness", "mean luma of the sharp frame, 0 to 255", False),
            ("contrast", "Contrast", "standard deviation of the luma", False),
            ("noise", "Noise", "Immerkaer noise estimate of the input", False),
            ("highlights", "Clipped highlights", "share of input pixels at 250 or more, %", False),
            ("colorfulness", "Colourfulness", "Hasler and Suesstrunk measure of the sharp frame", False)]
DS_DIST = {"chars": [], "sets": {}, "group": {d: gi for gi, g in enumerate(DATA_GROUPS) for d in g[2]},
           "groupNames": [g[0] for g in DATA_GROUPS]}
_vals = {}
for ds in SETS:
    _f = RES / "frames" / "data" / f"frames_{ds}.json"
    if not _f.exists():
        continue
    _j = json.loads(_f.read_text(encoding="utf-8"))
    _cols = _j["cols"]
    for k, *_ in DS_CHARS:
        if k in _cols:
            _i = _cols.index(k)
            _vals[(ds, k)] = sorted(float(fr[_i]) for fr in _j["frames"] if fr[_i] is not None)


def _qt(v, p):
    if not v:
        return None
    x = p * (len(v) - 1)
    a = int(x)
    return v[a] + (v[min(a + 1, len(v) - 1)] - v[a]) * (x - a)


for k, lab, about, inv in DS_CHARS:
    _all = sorted(x for (ds, kk), v in _vals.items() if kk == k for x in v)
    if not _all:
        continue
    lo, hi = _qt(_all, .01), _qt(_all, .99)
    if hi <= lo:
        hi = lo + 1
    DS_DIST["chars"].append({"k": k, "label": lab, "about": about, "inv": inv, "lo": round(lo, 4), "hi": round(hi, 4)})
    for ds in SETS:
        v = _vals.get((ds, k))
        if not v:
            continue
        hist = [0] * 36
        for x in v:
            hist[min(35, max(0, int((x - lo) / (hi - lo) * 36)))] += 1
        mx = max(hist) or 1
        DS_DIST["sets"].setdefault(ds, {})[k] = {"n": len(v), "q": [round(_qt(v, p), 4) for p in (.05, .25, .5, .75, .95)],
                                                 "h": [round(c / mx, 3) for c in hist]}

data = {
    "datasets": cards, "imgBase": IMG_BASE, "dsDist": DS_DIST,
    "sets": SETS, "setLabel": SET_LABEL, "full": FULL, "input": INPUT_PSNR,
    "seq": seq_names, "seqInput": {ds: [round(seq_in[ds][s], 3) if s in seq_in.get(ds, {}) else None
                                        for s in seq_names[ds]] for ds in SETS},
    "rows": rows, "extra": sorted(iqa_have), "ref": iqa_ref, "videoSets": VIDEO_SETS,
    "trainGroups": [g for g in GROUP_ORDER if g != "GoPro" and any(r["tg"] == g for r in rows)],
    "dbis": {k: v for k, v in DBIS_PAY.items() if k.startswith("src:") or any(r["key"] == k for r in rows)},
    "repo": {k: u for k, u in REPOS.items() if any(k in (r["base"], r["key"]) for r in rows)},   # base, or a row's key
    "tags": {"dbis": FACTS["tag_dbis"], "dbisf": FACTS["tag_dbisf"]},
}

# ---------------------------------------------------------------- page
tpl = (ROOT / "site" / "template.html").read_text(encoding="utf-8")
missing = sorted(set(re.findall(r"\{\{(\w+)\}\}", tpl)) - set(FACTS))
if missing:
    sys.exit(f"template placeholders without a value: {missing}")
page = re.sub(r"\{\{(\w+)\}\}", lambda m: str(FACTS[m.group(1)]), tpl)
payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
page = page.replace("/*__DATA__*/null", payload)
# 27.11: the anatomy of the dbis networks (tools/anatomy.py) for section 05's heat maps
_anat = RES / "dbis" / "anatomy.json"
page = page.replace("/*__ANATOMY__*/null", _anat.read_text(encoding="utf-8").strip().replace("</", "<\\/")
                    if _anat.exists() else "null")
# frame-level sections (site/frames.js) and their lazily fetched data: results/frames/{data,img} -> docs/{data,img}
page = page.replace("/*__FRAMES_JS__*/", (ROOT / "site" / "frames.js").read_text(encoding="utf-8").replace("</script", "<\\/script"))
import shutil  # noqa: E402
src = RES / "frames" / "data"
if src.is_dir():
    shutil.copytree(src, ROOT / "docs" / "data", dirs_exist_ok=True)
src = RES / "frames" / "img"
if src.is_dir():
    if IMG_BASE:
        (ROOT / "docs" / "img").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src / "index.json", ROOT / "docs" / "img" / "index.json")
    else:
        shutil.copytree(src, ROOT / "docs" / "img", dirs_exist_ok=True)
out = ROOT / "docs"
out.mkdir(exist_ok=True)
if COLLAGE.is_dir():
    (out / "collage").mkdir(exist_ok=True)
    for p in sorted(COLLAGE.glob("*.jpg")):
        shutil.copyfile(p, out / "collage" / p.name)
    # 03.12 (speed): the home page's door shows the GoPro collage 152 px tall; a 320 px WebP instead of the full JPEG
    if (COLLAGE / "gopro.jpg").exists():
        from PIL import Image
        _im = Image.open(COLLAGE / "gopro.jpg").convert("RGB")
        _im.resize((round(_im.width * 320 / _im.height), 320), Image.LANCZOS).save(out / "collage" / "gopro_door.webp", "WEBP", quality=80, method=6)
import pages as SITEPAGES  # noqa: E402  (01.12: home page + Benchmarks, Visualizations, Download, made from the one page)
_facts = {k: FACTS.get(k) for k in ("dbisf_speed_med", "dbisf_speed_max", "dbisf_size_med")}
_facts["input_psnr"] = INPUT_PSNR       # 05.12: the Try it page's table (tools/demo.py)
for _name, _html in SITEPAGES.split(page, _facts).items():
    (out / _name).write_text(_html, encoding="utf-8")
SITEPAGES.HISTORY.copy_assets(out)      # 03.12: the History page's pictures -> docs/history/
SITEPAGES.DEMO.copy_assets(out)         # 05.12: the Try it page's sample photos -> docs/demo/
(out / ".nojekyll").write_text("", encoding="utf-8")
for name in ("logo.svg", "logo-dark.svg", "favicon.svg", "wordmark.svg", "wordmark-dark.svg"):
    if (ROOT / "site" / name).exists():
        shutil.copyfile(ROOT / "site" / name, out / name)
if PG:                                   # the dashboard of the README, one image per GitHub theme
    (out / "dashboard.svg").write_text(PROG.tiles_svg(PG, BEST, len(SETS), "light"), encoding="utf-8")
    (out / "dashboard-dark.svg").write_text(PROG.tiles_svg(PG, BEST, len(SETS), "dark"), encoding="utf-8")

with open(out / "leaderboard.csv", "w", encoding="utf-8", newline="") as fh:
    w = csv.writer(fh)
    head = ["method", "variant", "type", "family", "year", "venue", "trained_on", "params_M", "gmac_720p", "ms_720p"]
    xm = [js for js in IQA.values() if js in iqa_have]
    for ds in SETS:
        head += [f"{SET_LABEL[ds]}_{m}" for m in ["psnr", "ssim", "lpips"] + xm + ["frames", "final"]]
    w.writerow(head)
    for r in sorted(rows, key=lambda r: -(r["s"].get("gopro", {}).get("psnr") or 0)):
        line = [r["name"], r["variant"], r["task"], r["family"], r["year"], r["venue"], r["train"], r["params"], r["gmac"], r["ms"]]
        for ds in SETS:
            c = r["s"].get(ds)
            line += ([c["psnr"], c["ssim"], c["lpips"]] + [c.get(m, "") for m in xm] + [c["n"], "yes" if c["ok"] else "no"]
                     if c else [""] * (5 + len(xm)))
        w.writerow(line)


# ---------------------------------------------------------------- README: one table per test set
def md_table(ds, n=None):
    rs = [r for r in rows if r["gopro_trained"] and ds in r["s"] and r["s"][ds]["ok"]]
    rs.sort(key=lambda r: -r["s"][ds]["psnr"])
    lines = ["| # | Method | Type | Params, M | PSNR | SSIM | LPIPS |", "|---:|---|---|---:|---:|---:|---:|"]
    for i, r in enumerate(rs[:n]):
        c = r["s"][ds]
        meta = r["variant"].replace(",", ", ") + (f", {r['venue']} {r['year']}" if r["venue"] else f", {r['year']}")
        par = f"{r['params']:.1f}" if r["params"] else "–"
        f3 = lambda x: f"{x:.3f}" if x is not None else "–"
        lines.append(f"| {i + 1} | **{r['name']}** <sub>{meta}</sub> | {r['task']} | {par} | {c['psnr']:.2f} | {f3(c['ssim'])} | {f3(c['lpips'])} |")
    return "\n".join(lines), len(rs)


site_link = f"[interactive leaderboard]({SITE_URL})" if SITE_URL else "interactive leaderboard in [`docs/`](docs/) (GitHub Pages)"
blocks = []
for ds in SETS:
    top, n = md_table(ds, 10)
    full, _ = md_table(ds)
    blocks.append(f"### {SET_LABEL[ds]}\n\n{top}\n\n<details>\n<summary>All {n} rows on {SET_LABEL[ds]}</summary>\n\n{full}\n\n</details>")
gen = ("<!-- generated:start (tools/build_site.py writes this block; edit the script, not the text) -->\n"
       f"> [!NOTE]\n> Numbers as of {FACTS['built']}: "
       + (f"all {FACTS['n_rows']} variants scored on all their sets (eight for image methods, four for video methods). " if FACTS['n_complete'] == FACTS['n_rows'] else
          f"{FACTS['n_complete']} of {FACTS['n_rows']} variants scored on all their sets (eight for image methods, four for video methods), {FACTS['n_some']} on some. ")
       + f"GoPro-trained weights (other training sets are on the site), PSNR in dB (RealBlur: official ECC-aligned PSNR), sorted by PSNR. The full table is in "
       f"[`docs/leaderboard.csv`](docs/leaderboard.csv) and on the {site_link}.\n\n"
       + "\n\n".join(blocks) + "\n<!-- generated:end -->")
readme = ROOT / "README.md"
txt = readme.read_text(encoding="utf-8")
a, b = txt.find("<!-- generated:start"), txt.find("<!-- generated:end -->")
if a >= 0 and b > a:
    txt = txt[:a] + gen + txt[b + len("<!-- generated:end -->"):]
else:
    print("README.md has no generated block; left unchanged")
# progress block at the top of the README, between <!-- progress:start --> and <!-- progress:end -->
a, b = txt.find("<!-- progress:start"), txt.find("<!-- progress:end -->")
if PG and a >= 0 and b > a:
    pgen = ("<!-- progress:start (tools/build_site.py writes this block; edit the script, not the text) -->\n"
            f'<p align="center"><a href="https://github.com/{REPO}/stargazers"><img src="https://img.shields.io/github/stars/{REPO}?style=flat&amp;label=stars" alt="GitHub stars"></a></p>\n\n'
            f'<p align="center"><b>{PG["done"]:,} of {PG["possible"]:,} measurements done ({100 * PG["done"] / PG["possible"]:.0f} %)</b>'
            f' &nbsp;&middot;&nbsp; one measurement = a method variant on a test set with a metric &nbsp;&middot;&nbsp; '
            f'{PG["methods"]} methods, {PG["variants"]} variants, {PG["sets"]} test sets, {PG["metrics"]} metrics, as of '
            f'{PG["now"].strftime("%Y-%m-%d")}</p>\n<!-- progress:end -->')
    txt = txt[:a] + pgen + txt[b + len("<!-- progress:end -->"):]
readme.write_text(txt, encoding="utf-8")

if FRAGMENT:
    frag = re.sub(r"<!doctype html>\s*|</?html[^>]*>\s*|</?head>\s*|</?body>\s*", "", page, flags=re.I)
    frag = re.sub(r'<meta (charset|name="viewport")[^>]*>\s*', "", frag)
    # the artifact preview serves no binary type: the frame data go there as <file>.b64.txt (tools/stage_preview.py)
    frag = frag.replace("<script>/* Two methods, frame by frame", "<script>window.DBIS_B64 = true;</script>\n<script>/* Two methods, frame by frame", 1)
    Path(FRAGMENT).write_text(frag, encoding="utf-8")

print(f"rows {len(rows)} (complete {len(complete_all)}, partial {len(some)}, none {len(none_yet)}), page {len(page) / 1024:.0f} KiB")

"""Upload the dbis / dbisf weight files to Hugging Face: one repository, one folder per model (run where you are logged in).

    python tools/hf_upload_dbis.py WEIGHTS_DIR [MODEL ...] [--dry] [--private]

WEIGHTS_DIR holds the files made by `python -m dbis.convert` (weights/dbis/ by default). Every model of dbis.MODELS
with a recorded sha256 (all, or the MODELs named) goes to the folder <model>/ of its repository, dbis.repo(model) (08.12: Illaitar/dbis for dbis-<method>,
Illaitar/dbisf for dbisf-<method>): its
file, checked against the sha256, a JSON card (from dbis.MODELS and dbis.SOURCES), a model card README.md (the method,
the file with its numbers from results/dbis/<source>.json or results/dbis/ports.json, how to load it), LICENSE.md and
the license texts of hf/dbis/licenses/ of its source. The terms come from dbis.SOURCES (01.12): the "license" text of
every checkpoint the file is made from, the license file of its repository (hf/dbis/licenses/index.json), and a mark
for non-commercial terms and for repositories that state no license, in LICENSE.md, the model card and the index. The
repository's own README.md is the index of every model there (rebuilt from what is
uploaded and what the repository already holds) and its LICENSE.md says that each folder carries its own terms. Files
inside an uploaded model's folder that are not among its files are deleted in a commit of their own (the history keeps
them); files outside the model folders (the loose files of 26.11 that older versions of the package fetch) are left.
A model's file alone: hf_hub_download(dbis.repo(model), "<model>/<file>"), e.g.
`hf download Illaitar/dbisf dbisf-NAFNet-64/dbisf-NAFNet-64.wpk`.
"""
import hashlib
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from dbis import HF_REPO, HF_REPO_FAST, MODELS, SOURCES, path, repo, url  # noqa: E402


def hub(x):
    """The page of a repository, or of the repository that holds model x."""
    return f"https://huggingface.co/{x if '/' in x else repo(x)}"


PIP = 'pip install "deblurring-is-solved @ git+https://github.com/illaitar/deblurring-is-solved"'
CODE = "https://github.com/illaitar/deblurring-is-solved"
PAPER = "https://arxiv.org/abs/2612.10878"          # 08.12: arXiv:2612.10878; Hugging Face links a card that names it to the paper page
BIBTEX = '@misc{alutis2026deblurring,\n  title         = {Deblurring Is Solved: An Open Framework for Making Motion Deblurring Reproducible and Accessible},\n  author        = {Alutis, Nikita and Chistov, Egor and Vatolin, Dmitriy},\n  year          = {2026},\n  eprint        = {2612.10878},\n  archivePrefix = {arXiv},\n  primaryClass  = {cs.CV},\n  url           = {https://arxiv.org/abs/2612.10878}\n}'
SITE = "https://deblurring.io/"
LIC = ROOT / "hf" / "dbis" / "licenses"
# 01.12: the terms of a weight file come from dbis.SOURCES: the "license" of its source checkpoint (and of the further
# checkpoints under "extra" or "sources"), the license text copied from the pinned checkout of each repository
# (hf/dbis/licenses/index.json: code URL -> file, made from $C/ext/<repo>/), the Hub license id from the license's text.
LIC_INDEX = json.loads((LIC / "index.json").read_text(encoding="utf-8")) if (LIC / "index.json").exists() else {}
from terms_dbis import classify  # noqa: E402  (01.12: the license of a checkpoint from its text in SOURCES)


def parts(name):
    """Every checkpoint a model's file is made from: (file, code URL, commit, license text)."""
    m = MODELS[name]
    out = []
    for sname in [m["source"], *[s for s in m.get("sources", []) if s != m["source"]]]:
        src = SOURCES[sname]
        out.append((src["file"], src["code"], src.get("commit"), src["license"]))
        ex = src.get("extra")
        for e in ex if isinstance(ex, list) else []:
            out.append((e["file"], e.get("code", src["code"]), e.get("commit"), e.get("license", src["license"])))
        if isinstance(ex, dict) and ex.get("file"):
            out.append((ex["file"], src["code"], src.get("commit"), src["license"]))
    return out


def terms(name):
    """(Hub license id, license texts in hf/dbis/licenses/, the rows of the terms table, summary) of a model's file."""
    rows, texts, kinds = [], [], []
    for file, code, commit, lic in parts(name):
        c = classify(lic)
        kinds.append(c)
        rep = re.search(r"github\.com/([^/\s]+/[^/\s#)]+)", code)
        where = f"[{rep.group(1)}]({code})" if rep else code
        txt = (LIC_INDEX.get(code) or {}).get("file")
        if txt and txt not in texts:
            texts.append(txt)
        flag = "**No license stated.** " if c["none"] else "**Non-commercial use only.** " if c["nc"] else ""
        rows.append(f"`{Path(file).name}` of {where}" + (f" (commit {commit[:7]})" if commit and re.fullmatch(r"[0-9a-f]{7,40}", commit) else "")
                    + f" | {flag}{lic}" + (f" (`licenses/{txt}`)" if txt else " (no license file in the repository)"))
    ids = {c["id"] for c in kinds}
    summary = {"id": ids.pop() if len(ids) == 1 else "other",
               "label": "; ".join(dict.fromkeys(c["label"] for c in kinds)),
               "nc": any(c["nc"] for c in kinds), "none": any(c["none"] for c in kinds)}
    return summary["id"], texts, rows, summary


PORTS = ROOT / "results" / "dbis" / "ports.json"     # 01.12: per model numbers of the ported methods
PORT_NUM = json.loads(PORTS.read_text(encoding="utf-8"))["models"] if PORTS.exists() else {}
_KIND = {}


def video(name):
    """True for a model that restores clips (its class's kind; the network is built on the meta device)."""
    if name not in _KIND:
        from dbis import build
        _KIND[name] = build(name).kind == "video"
    return _KIND[name]


def numbers(name):
    """GoPro PSNR and time per 720p frame of a model and of the authors' code: from the "site" block of
    results/dbis/<source>.json (the first ten models) or from results/dbis/ports.json; missing values are None."""
    m = MODELS[name]
    kd = "dbisf" if name.startswith("dbisf-") else "dbis"
    res = ROOT / "results" / "dbis" / f"{m['source']}.json"
    site = json.loads(res.read_text(encoding="utf-8")).get("site") if res.exists() else None
    if site and site.get("models", {}).get(kd) == name:
        return {"psnr": site["gopro_psnr"][kd], "ms": site["latency_ms"][kd], "a_psnr": site["gopro_psnr"]["authors"],
                "a_ms": site["latency_ms"]["authors"], "a_bytes": site["weights_bytes"]["authors"]}
    p = PORT_NUM.get(name, {})
    return {"psnr": p.get("gopro_psnr"), "ms": p.get("latency_ms"), "a_psnr": p.get("authors_gopro_psnr"),
            "a_ms": p.get("authors_latency_ms"), "a_bytes": p.get("authors_bytes"), "status": p.get("status")}


CHANGES = ("Changes made to the source checkpoint (also stated for the Apache License 2.0, section 4): tensors renamed "
           "to the names of our code, tensors folded into the next layers where that is exact up to float rounding, "
           "fixed tensors that the code rebuilds dropped, and in dbisf files the weights rounded per output channel "
           "and entropy coded. The conversion is `python -m dbis.convert` of " + CODE + "; it checks the md5 of every "
           "source checkpoint (listed in the file's JSON card).")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _ms(x):
    return f"{x:.1f} ms" if x < 1000 else f"{x / 1000:.2f} s"


def card(name, size):
    m = MODELS[name]
    source = m["source"]
    src = SOURCES[source]
    lic, texts, rows, summ = terms(name)
    fast = name.startswith("dbisf-")
    vid = video(name)
    tags = ["deblurring", "motion-deblurring"] + (["video-deblurring"] if vid else []) + ["image-restoration", "dbis"]
    lname = ("no-license-stated" if summ["none"] else "non-commercial-terms-of-the-authors" if summ["nc"]
             else "terms-of-the-authors")
    head = ["---", f"license: {lic}"] + ([f"license_name: {lname}", "license_link: LICENSE.md"] if lic == "other" else []) + \
        ["library_name: pytorch", "pipeline_tag: image-to-image", "tags:"] + [f"- {t}" for t in tags] + ["---", ""]
    what = ("our fast and light version: a shorter run time and a smaller file, at most 0.05 dB below the authors' mean "
            "PSNR on every test set of the benchmark" if fast else
            "our code and weight file, the same outputs as the authors' code")
    ours = str(src.get("url", "")).startswith("not released")
    made = ("a checkpoint the benchmark trained with the authors' code and recipe (not released by the authors)" if ours
            else "the authors' checkpoint")
    trained = src.get("trained_on")
    sib = [n for n, x in MODELS.items() if x["source"] == source and n != name and x["sha256"]]
    lines = [f"# {name}", ""]
    if summ["nc"] or summ["none"]:
        lines += ["> **" + ("Non-commercial use only" if summ["nc"] else "No license stated by the authors")
                  + "**: this file keeps the terms of its source checkpoint, " + summ["label"] + " (see `LICENSE.md`)"
                  + ("." if not summ["none"] else "; without a license, the authors keep all rights."), ""]
    lines += [f"{src['method']} ({src['paper']}, {src['venue']}) in plain PyTorch, {what}. Made from {made}"
              + (f" (trained on {trained})" if trained else "") + f" by the conversion of [deblurring is solved]({CODE}) "
              f"([benchmark site]({SITE})); the authors' code: {src['code']}.", ""]
    if sib:
        lines.append("The same checkpoint in other versions: " + ", ".join(f"[{x}]({hub(x)}/tree/main/{x})" for x in sib) + ". ")
    lines += [f"Every model of this kind: [the index of {repo(name)}]({hub(name)}).", "", f"The paper: [arXiv:{PAPER.rsplit('/', 1)[1]}]({PAPER}).", ""]
    run = (f"python -m dbis.run {name} blurry_frames/ sharp_frames/   # a folder of frames (one clip) or a video file"
           if vid else f"python -m dbis.run {name} blurry.png sharp.png   # an image, a folder of frames or a video")
    lines += ["## Use", "", "```bash", PIP.replace("solved @", "solved[bsst] @") if source == "BSSTNet" else PIP, run,
              f"hf download {repo(name)} {path(name)}   # this file alone, without the package", "```", "",
              "```python", "import dbis",
              f'net = dbis.load("{name}")   # fetches only this folder\'s file on first use and checks its sha256',
              "out = net.restore(frames)   # frames [T, 3, H, W], [B, T, 3, H, W] or [3, H, W]", "```", "", "## File", ""]
    n = numbers(name)

    def f(v, fmt):
        return fmt(v) if v is not None else "–"
    if n["psnr"] is not None or n["ms"] is not None:
        lines += ["| File | Size | GoPro PSNR, dB | Time per 720p frame |", "|---|---:|---:|---:|",
                  f"| `{m['file']}` | {size / 1e6:.0f} MB | {f(n['psnr'], lambda v: f'{v:.4f}')} | {f(n['ms'], _ms)} |",
                  f"| the authors' code and checkpoint | {f(n['a_bytes'], lambda v: f'{v / 1e6:.0f} MB')} | "
                  f"{f(n['a_psnr'], lambda v: f'{v:.4f}')} | {f(n['a_ms'], _ms)} |", "",
                  "PSNR: the 1,111 GoPro test frames, 8-bit outputs, as the benchmark runs the method. Time: the "
                  "benchmark's latency harness, one A100, batch 1 ([DBIS.md](" + CODE + "/blob/main/DBIS.md))."]
    else:
        lines += ["| File | Size |", "|---|---:|", f"| `{m['file']}` | {size / 1e6:.0f} MB |"]
    if not fast:
        lines += ["", "The outputs equal those of the authors' code on the GoPro frames of the equality check of its port "
                  "(DBIS.md)."]
    lines += ["", "`" + Path(m["file"]).stem + ".json` here has the file's sha256, the source checkpoint and its md5, and "
              "the network's arguments. " + ("`.wpk` is the repository's wpack format (`dbis/wpack.py`, needs zstandard)."
                                             if m["file"].endswith(".wpk") else "`.safetensors`, float32."), "", "## Terms", "",
              "The file keeps the terms of the checkpoint it is made from: " + summ["label"] + ". See `LICENSE.md`"
              + (" and `licenses/`" if texts else "") + ". Cite the method's paper when you use its weights.", ""]
    tl = ["# Terms of the weight file", "", "| File | Source checkpoint | Terms |", "|---|---|---|"]
    tl += [f"| {'`' + m['file'] + '`' if i == 0 else 'the same file'} | {r} |" for i, r in enumerate(rows)]
    if summ["none"]:
        tl += ["", "No license stated: the repository of the source checkpoint has no license, so its authors keep all "
               "rights to it. This file is shared for research and evaluation only, as the benchmark uses it; ask the "
               "authors before any other use."]
    if summ["nc"]:
        tl += ["", "Non-commercial: the license of the source checkpoint allows non-commercial use only, and so does this "
               "file."]
    tl += ["", CHANGES, ""]
    return "\n".join(head + lines), "\n".join(tl), texts


def index_card(rows, rp):
    """The README.md of repository rp (08.12: Illaitar/dbis holds dbis-<method>, Illaitar/dbisf dbisf-<method>): every
    model folder there with its method, training set, file, size, GoPro PSNR and terms."""
    fast = rp == HF_REPO_FAST
    other = HF_REPO if fast else HF_REPO_FAST
    ex = "dbisf-NAFNet-64" if fast else "dbis-NAFNet-64"
    ex_file = f"{ex}/{ex}." + ("wpk" if fast else "safetensors")
    ex2 = "dbisf-Turtle" if fast else "dbis-Turtle"
    ex2_file = f"{ex2}/{ex2}." + ("wpk" if fast else "safetensors")
    head = ["---", "license: other", "license_name: per-model-terms-of-the-authors", "license_link: LICENSE.md",
            "library_name: pytorch", "pipeline_tag: image-to-image",
            "tags:", "- deblurring", "- motion-deblurring", "- video-deblurring", "- image-restoration", "- dbis", "---", ""]
    nc = sum(r["nc"] for r in rows)
    none = sum(r["none"] for r in rows)
    title = ("# dbisf: the fast and light weight files of deblurring is solved" if fast else
             "# dbis: the weight files of deblurring is solved that give the authors' outputs")
    what = ("`dbisf-<method>`: our fast and light versions of published deblurring networks, with a shorter run time and a "
            "smaller file, at most 0.05 dB below the authors' mean PSNR on every test set of the benchmark" if fast else
            "`dbis-<method>`: plain-PyTorch re-implementations of published deblurring networks that give the authors' outputs")
    lines = [title, "", f"{what} ([deblurring is solved]({CODE}), [benchmark site]({SITE})). One folder per model, each "
             "with its weight file, a JSON card (sha256, source checkpoint and its md5, the network's arguments), a model "
             "card and the terms of the checkpoint it is made from. "
             + ("The versions that give the authors' outputs, `dbis-<method>`," if fast else
                "The fast and light versions, `dbisf-<method>`,") + f" are in [{other}](https://huggingface.co/{other}).", "",
             f"**Terms differ per folder.** Of the {len(rows)} models, {nc} are for non-commercial use only and {none} "
             "come from repositories that state no license (their authors keep all rights; shared for research and "
             "evaluation only); the column Terms says which. Read the folder's `LICENSE.md` before you use a file.", "",
             f"The paper: [arXiv:{PAPER.rsplit('/', 1)[1]}]({PAPER}). Cite it as", "", "```bibtex", BIBTEX, "```", "",
             "## Download one model, not the repository", "", "```bash", PIP,
             "```", "", "```python", "import dbis",
             f'net = dbis.load("{ex}")   # fetches only {ex_file}, checks its sha256',
             "", "from huggingface_hub import hf_hub_download   # or without the package",
             f'f = hf_hub_download("{rp}", "{ex_file}")', "```", "",
             f"`hf download {rp} {ex2_file}` works from the shell; "
             f"`hf download {rp} --include \"{ex2}/*\"` takes the whole folder.", "",
             "## Models", "", "| Model | Method | Trained on | File | Size | GoPro PSNR, dB | Terms of the source |",
             "|---|---|---|---|---:|---:|---|"]
    for r in rows:
        psnr = f"{r['psnr']:.4f}" if r.get("psnr") is not None else "–"
        if r["none"]:
            lic = "**no license stated**" + ("" if r["lic"] == "no license stated" else f" ({r['lic']})")
        elif r["nc"]:
            lic = f"**non-commercial**: {r['lic']}"
        else:
            lic = r["lic"]
        lines.append(f"| [{r['name']}]({hub(rp)}/tree/main/{r['name']}) | {r['method']} | {r['trained_on'] or '–'} | "
                     f"`{r['file']}` | {r['bytes'] / 1e6:.0f} MB | {psnr} | {lic} |")
    lines += ["", "GoPro PSNR: the 1,111 GoPro test frames as the benchmark runs the method. Every folder keeps the terms "
              "of the checkpoint it is made from (its `LICENSE.md` and `licenses/`); cite the method's paper when you use "
              "its weights." + ("" if fast else " The folder `web/` holds NAFNet-64 as ONNX for the in-browser demo of the "
              "site."), ""]
    terms_md = ["# Terms", "", "The weight files in this repository are made from the authors' released checkpoints (and "
                "a few checkpoints the benchmark trained with the authors' code) and keep their terms. Each model folder "
                "has its own `LICENSE.md` (the source checkpoint and its terms) and the license texts in `licenses/`; "
                "the table of the README lists them.", "",
                f"- Non-commercial use only: {nc} folders (Academic Public License, CC BY-NC, CC BY-NC-SA, Pi-Lab and "
                "MIT-style non-commercial licenses).",
                f"- No license stated: {none} folders. The authors' repositories state no license, so the authors keep "
                "all rights; these files are shared for research and evaluation, as the benchmark uses them. Ask the "
                "authors before any other use.", "",
                f"The code that made and reads the files is MIT licensed: {CODE}.", "", CHANGES, ""]
    return "\n".join(head + lines), "\n".join(terms_md)


def prune(api, keep, folders, rp):
    """Delete the files inside the given model folders of repository rp that are not in keep (other paths are left)."""
    import hf_push
    from huggingface_hub import CommitOperationDelete
    have = hf_push._retry(f"list {rp}", lambda: api.list_repo_files(rp))
    gone = [f for f in have if f.split("/", 1)[0] in folders and f not in keep]
    if gone:
        hf_push._retry("prune", lambda: api.create_commit(
            rp, [CommitOperationDelete(path_in_repo=f) for f in gone],
            commit_message="files that are no longer part of their model's folder"))
    print(f"  {len(gone)} stale files deleted inside the model folders ({', '.join(gone) or 'none'})")


def existing_rows(api, names, rp):
    """Index rows of model folders already in repository rp and not uploaded now (read from their JSON cards)."""
    import hf_push
    rows = []
    have = hf_push._retry(f"list {rp}", lambda: api.list_repo_files(rp))
    for f in have:
        top, _, rest = f.partition("/")
        if top in MODELS and repo(top) == rp and top not in names and rest == Path(MODELS[top]["file"]).stem + ".json":
            c = json.loads(Path(hf_push._retry(f"card {f}", lambda f=f: api.hf_hub_download(rp, f))).read_text())
            rows.append(row_of(top, c["bytes"]))
    return rows


def row_of(name, size):
    m = MODELS[name]
    src = SOURCES[m["source"]]
    summ = terms(name)[3]
    return {"name": name, "method": f"{src['method']} ({src['venue']})", "file": m["file"], "bytes": size,
            "trained_on": src.get("trained_on"), "psnr": numbers(name)["psnr"], "lic": summ["label"],
            "nc": summ["nc"], "none": summ["none"]}


args = sys.argv[1:]
dry, private = "--dry" in args, "--private" in args
pos = [a for a in args if not a.startswith("--")]
wdir, only = Path(pos[0]), set(pos[1:])
stage_root = Path(tempfile.mkdtemp(prefix="hf_dbis_", dir=wdir.parent))
api = None
if not dry:
    import huggingface_hub
    from huggingface_hub import HfApi

    import hf_push
    huggingface_hub.set_client_factory(hf_push._client_factory)
    api = HfApi()
order = list(MODELS)
for rp in (HF_REPO, HF_REPO_FAST):          # 08.12: dbis-<method> -> Illaitar/dbis, dbisf-<method> -> Illaitar/dbisf
    stage = stage_root / rp.split("/")[1]
    stage.mkdir()
    keep, rows, names = set(), [], set()
    for name, m in MODELS.items():
        if repo(name) != rp or not m["sha256"] or (only and name not in only):
            continue
        p = wdir / m["file"]
        sha = sha256(p)
        if sha != m["sha256"]:
            sys.exit(f"{p}: sha256 {sha} differs from the recorded {m['sha256']}")
        src = SOURCES[m["source"]]
        c = {"model": name, "file": m["file"], "path": path(name), "bytes": p.stat().st_size, "sha256": sha,
             "store": m["store"], "class": f"dbis.{src['arch']}.{m['cls']}", "args": m["args"],
             "source": {k: v for k, v in src.items() if k != "arch"}, "load": f'import dbis; net = dbis.load("{name}")',
             "code": CODE}
        readme, terms_md, texts = card(name, p.stat().st_size)
        ops = [(p, m["file"]), (json.dumps(c, indent=1, ensure_ascii=False).encode("utf-8"), Path(m["file"]).stem + ".json"),
               (readme.encode("utf-8"), "README.md"), (terms_md.encode("utf-8"), "LICENSE.md")]
        ops += [(LIC / t, "licenses/" + t) for t in texts]
        for x, q in ops:
            t = stage / name / q
            t.parent.mkdir(parents=True, exist_ok=True)
            keep.add(f"{name}/{q}")
            if isinstance(x, bytes):
                t.write_bytes(x)
            else:
                try:
                    t.hardlink_to(x)
                except (OSError, AttributeError):
                    shutil.copy2(x, t)
        names.add(name)
        rows.append(row_of(name, p.stat().st_size))
        print(f"{name}/: {len(ops)} files, {sum(len(x) if isinstance(x, bytes) else x.stat().st_size for x, _ in ops) / 2 ** 20:.0f} MiB")
    if only and not names:
        continue
    if api is not None:
        rows += existing_rows(api, names, rp)
    rows.sort(key=lambda r: order.index(r["name"]))
    index, root_terms = index_card(rows, rp)
    (stage / "README.md").write_text(index, encoding="utf-8")
    (stage / "LICENSE.md").write_text(root_terms, encoding="utf-8")
    print(f"{rp}: {len(names)} models staged, {len(rows)} in its index")
    if dry:
        continue
    hf_push.push(stage, rp, "model", lfs=["*.wpk", "*/licenses/*.txt"],
                 message="one folder per model: weight file, cards and terms", private=private)
    prune(api, keep, names, rp)
    for n in sorted(names):
        print(f"{n}: {url(n)}")
print(f"staged files left in {stage_root}")

"""Upload the dbis / dbisf weight files to Hugging Face: one repository, one folder per model (run where you are logged in).

    python tools/hf_upload_dbis.py WEIGHTS_DIR [MODEL ...] [--dry] [--private]

WEIGHTS_DIR holds the files made by `python -m dbis.convert` (weights/dbis/ by default). Every model of dbis.MODELS
with a recorded sha256 (all, or the MODELs named) goes to the folder <model>/ of dbis.HF_REPO = Illaitar/dbis: its
file, checked against the sha256, a JSON card (from dbis.MODELS and dbis.SOURCES), a model card README.md (the method,
the file with its numbers from results/dbis/<source>.json, how to load it), LICENSE.md and the license texts of
hf/dbis/licenses/ of its source. The repository's own README.md is the index of every model there (rebuilt from what is
uploaded and what the repository already holds) and its LICENSE.md says that each folder carries its own terms. Files
inside an uploaded model's folder that are not among its files are deleted in a commit of their own (the history keeps
them); files outside the model folders (the loose files of 26.11 that older versions of the package fetch) are left.
A model's file alone: hf_hub_download("Illaitar/dbis", "<model>/<file>") or `hf download Illaitar/dbis <model>/<file>`.
"""
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from dbis import HF_REPO, MODELS, SOURCES, path  # noqa: E402

HUB = f"https://huggingface.co/{HF_REPO}"

PIP = 'pip install "deblurring-is-solved @ git+https://github.com/illaitar/deblurring-is-solved"'
CODE = "https://github.com/illaitar/deblurring-is-solved"
SITE = "https://illaitar.github.io/deblurring-is-solved/"
LIC = ROOT / "hf" / "dbis" / "licenses"
# per source: the Hub license id, the license texts in hf/dbis/licenses/, and the terms row of LICENSE.md
TERMS = {
    "NAFNet-64": ("mit", ["NAFNet-LICENSE.txt"],
                  "`NAFNet-GoPro-width64.pth` of [megvii-research/NAFNet](https://github.com/megvii-research/NAFNet) "
                  "(commit 2b4af71) | MIT, Copyright (c) 2022 megvii-model (`licenses/NAFNet-LICENSE.txt`)"),
    "BSSTNet": ("other", ["RAFT-LICENSE.txt"],
                "`BSST_gopro.pth` of [huicongzhang/BSSTNet](https://github.com/huicongzhang/BSSTNet) (commit c35a43c) "
                "| MIT, as its README states (\"This project is open sourced under MIT license\"); the repository has "
                "no LICENSE file |\n| the same file | `raft-things.pth` of [princeton-vl/RAFT](https://github.com/"
                "princeton-vl/RAFT) | BSD 3-Clause, Copyright (c) 2020, princeton-vl (`licenses/RAFT-LICENSE.txt`)"),
    "DSTNetPlus-L": ("apache-2.0", ["DSTNet-plus-LICENSE.txt"],
                     "`DSTNetPlus_L_gopro.pth` of [sunny2109/DSTNet-plus](https://github.com/sunny2109/DSTNet-plus) "
                     "(release v0.1.0) | Apache License 2.0 (`licenses/DSTNet-plus-LICENSE.txt`)"),
    "Turtle": ("mit", ["Turtle-LICENSE.txt"],
               "`GoPro_Deblur.pth` of [Ascend-Research/Turtle](https://github.com/Ascend-Research/Turtle) (commit "
               "7094f42) | MIT, Copyright (c) 2024 Huawei Technologies Co., Ltd. (`licenses/Turtle-LICENSE.txt`)"),
    "Concertormer": ("mit", ["Concertormer-LICENSE.txt"],
                     "`Concertormer.pth` (CSA_models.zip, models/GoPro/) of [setsunil/Concertormer](https://github.com/"
                     "setsunil/Concertormer) (commit 94269c5) | MIT, Copyright (c) 2022 megvii-model "
                     "(`licenses/Concertormer-LICENSE.txt`)"),
    "Concertormer-lite": ("mit", ["Concertormer-LICENSE.txt"],
                          "`Concertormer_lite.pth` (CSA_models.zip, models/GoPro/) of [setsunil/Concertormer]("
                          "https://github.com/setsunil/Concertormer) (commit 94269c5) | MIT, Copyright (c) 2022 "
                          "megvii-model (`licenses/Concertormer-LICENSE.txt`)"),
}
VIDEO = {"BSSTNet", "DSTNetPlus-L", "Turtle"}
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
    src, (lic, texts, row) = SOURCES[source], TERMS[source]
    fast = name.startswith("dbisf-")
    res = ROOT / "results" / "dbis" / f"{source}.json"
    site = json.loads(res.read_text(encoding="utf-8"))["site"] if res.exists() else None
    tags = ["deblurring", "motion-deblurring"] + (["video-deblurring"] if source in VIDEO else []) + \
        ["image-restoration", "dbis"]
    head = ["---", f"license: {lic}"] + (["license_name: mit-and-bsd-3-clause", "license_link: LICENSE.md"]
                                         if lic == "other" else []) + \
        ["library_name: pytorch", "pipeline_tag: image-to-image", "tags:"] + [f"- {t}" for t in tags] + ["---", ""]
    what = ("our fast and light version: a shorter run time and a smaller file, at most 0.05 dB below the authors' mean "
            "PSNR on every test set of the benchmark" if fast else
            "our code and weight file, the same outputs as the authors' code")
    sib = [n for n, x in MODELS.items() if x["source"] == source and n != name and x["sha256"]]
    lines = [f"# {name}", "",
             f"{src['method']} ({src['paper']}, {src['venue']}) in plain PyTorch, {what}. Made from the authors' GoPro "
             f"checkpoint by `python -m dbis.convert` of [deblurring is solved?]({CODE}) ([benchmark site]({SITE})); "
             f"the authors' code: {src['code']}.", ""]
    if sib:
        lines.append("The same method " + ("with the authors' outputs" if fast else "faster and lighter") + ": "
                     + ", ".join(f"[{s}]({HUB}/tree/main/{s})" for s in sib) + ". ")
    lines += [f"Every model: [the index of {HF_REPO}]({HUB}).", ""]
    run = (f"python -m dbis.run {name} blurry_frames/ sharp_frames/   # a folder of frames (one clip) or a video file"
           if source in VIDEO else f"python -m dbis.run {name} blurry.png sharp.png   # an image, a folder of frames or a video")
    lines += ["## Use", "", "```bash", PIP.replace("solved @", "solved[bsst] @") if source == "BSSTNet" else PIP, run,
              f"hf download {HF_REPO} {path(name)}   # this file alone, without the package", "```", "",
              "```python", "import dbis",
              f'net = dbis.load("{name}")   # fetches only this folder\'s file on first use and checks its sha256',
              "out = net.restore(frames)   # frames [T, 3, H, W], [B, T, 3, H, W] or [3, H, W]", "```", "", "## File", ""]
    kd = "dbisf" if fast else "dbis"
    if site:
        lines += ["| File | Size | GoPro PSNR, dB | Time per 720p frame |", "|---|---:|---:|---:|",
                  f"| `{m['file']}` | {size / 1e6:.0f} MB | {site['gopro_psnr'][kd]:.4f} | {_ms(site['latency_ms'][kd])} |",
                  f"| the authors' code and checkpoint | {site['weights_bytes']['authors'] / 1e6:.0f} MB | "
                  f"{site['gopro_psnr']['authors']:.4f} | {_ms(site['latency_ms']['authors'])} |", "",
                  "PSNR: the 1,111 GoPro test frames, 8-bit outputs. Time: the benchmark's latency harness, one A100, "
                  "batch 1 ([DBIS.md](" + CODE + "/blob/main/DBIS.md) has every number and option)."]
    else:
        lines += ["| File | Size |", "|---|---:|", f"| `{m['file']}` | {size / 1e6:.0f} MB |", "",
                  "The outputs equal those of the authors' code on the GoPro test frames we compared."]
    lines += ["", "`" + Path(m["file"]).stem + ".json` here has the file's sha256, the source checkpoint and its md5, and "
              "the network's arguments. " + ("`.wpk` is the repository's wpack format (`dbis/wpack.py`, needs zstandard)."
                                             if fast else "`.safetensors`, float32."), "", "## Terms", "",
              "The file keeps the terms of the checkpoint it is made from: see `LICENSE.md`"
              + (" and `licenses/`" if texts else "") + ". Cite the method's paper when you use its weights.", ""]
    terms = ["# Terms of the weight file", "", "| File | Source checkpoint | Terms |", "|---|---|---|",
             f"| `{m['file']}` | " + row + " |", "", CHANGES, ""]
    return "\n".join(head + lines), "\n".join(terms), texts


def index_card(rows):
    """The repository's README.md: every model folder with its method, file, size, GoPro PSNR and terms."""
    head = ["---", "license: other", "license_name: per-model-terms-of-the-authors", "license_link: LICENSE.md",
            "library_name: pytorch", "pipeline_tag: image-to-image",
            "tags:", "- deblurring", "- motion-deblurring", "- video-deblurring", "- image-restoration", "- dbis", "---", ""]
    lines = ["# dbis: every weight file of deblurring is solved?", "",
             f"Plain-PyTorch re-implementations of published deblurring networks ([deblurring is solved?]({CODE}), "
             f"[benchmark site]({SITE})): `dbis-<method>` gives the authors' outputs, `dbisf-<method>` is our fast and "
             "light version (at most 0.05 dB below the authors on every test set of the benchmark). One folder per "
             "model, each with its weight file, a JSON card (sha256, source checkpoint and its md5, the network's "
             "arguments), a model card and the terms of the checkpoint it is made from.", "",
             "## Download one model, not the repository", "", "```bash", PIP,
             "```", "", "```python", "import dbis",
             'net = dbis.load("dbisf-NAFNet-64")   # fetches only dbisf-NAFNet-64/dbisf-NAFNet-64.wpk, checks its sha256',
             "", "from huggingface_hub import hf_hub_download   # or without the package",
             f'f = hf_hub_download("{HF_REPO}", "dbisf-NAFNet-64/dbisf-NAFNet-64.wpk")', "```", "",
             f"`hf download {HF_REPO} dbisf-Turtle/dbisf-Turtle.wpk` works from the shell; "
             f"`hf download {HF_REPO} --include \"dbisf-Turtle/*\"` takes the whole folder.", "",
             "## Models", "", "| Model | Method | File | Size | GoPro PSNR, dB | Terms of the source |",
             "|---|---|---|---:|---:|---|"]
    for r in rows:
        psnr = f"{r['psnr']:.4f}" if r.get("psnr") is not None else "–"
        lines.append(f"| [{r['name']}]({HUB}/tree/main/{r['name']}) | {r['method']} | `{r['file']}` | "
                     f"{r['bytes'] / 1e6:.0f} MB | {psnr} | {r['lic']} |")
    lines += ["", "Terms: every folder keeps the terms of the checkpoint it is made from (its `LICENSE.md` and "
              "`licenses/`); cite the method's paper when you use its weights. The loose files at the top level are "
              "the layout of 26.11, kept for older versions of the package.", ""]
    terms = ["# Terms", "", "The weight files in this repository are made from the authors' released checkpoints and keep "
             "their terms. Each model folder has its own `LICENSE.md` (the source checkpoint and its terms) and the "
             "license texts in `licenses/`; the table of the README lists them. The code that made and reads the files "
             f"is MIT licensed: {CODE}.", "", CHANGES, ""]
    return "\n".join(head + lines), "\n".join(terms)


def prune(api, keep, folders):
    """Delete the files inside the given model folders that are not in keep (other paths are left), in one commit."""
    import hf_push
    from huggingface_hub import CommitOperationDelete
    have = hf_push._retry(f"list {HF_REPO}", lambda: api.list_repo_files(HF_REPO))
    gone = [f for f in have if f.split("/", 1)[0] in folders and f not in keep]
    if gone:
        hf_push._retry("prune", lambda: api.create_commit(
            HF_REPO, [CommitOperationDelete(path_in_repo=f) for f in gone],
            commit_message="files that are no longer part of their model's folder"))
    print(f"  {len(gone)} stale files deleted inside the model folders ({', '.join(gone) or 'none'})")


def existing_rows(api, names):
    """Index rows of model folders already in the repository and not uploaded now (read from their JSON cards)."""
    import hf_push
    rows = []
    have = hf_push._retry(f"list {HF_REPO}", lambda: api.list_repo_files(HF_REPO))
    for f in have:
        top, _, rest = f.partition("/")
        if top in MODELS and top not in names and rest == Path(MODELS[top]["file"]).stem + ".json":
            c = json.loads(Path(hf_push._retry(f"card {f}", lambda f=f: api.hf_hub_download(HF_REPO, f))).read_text())
            rows.append(row_of(top, c["bytes"]))
    return rows


def row_of(name, size):
    m = MODELS[name]
    src = SOURCES[m["source"]]
    res = ROOT / "results" / "dbis" / f"{m['source']}.json"
    site = json.loads(res.read_text(encoding="utf-8"))["site"] if res.exists() else None
    kd = "dbisf" if name.startswith("dbisf-") else "dbis"
    return {"name": name, "method": f"{src['method']} ({src['venue']})", "file": m["file"], "bytes": size,
            "psnr": site["gopro_psnr"][kd] if site else None, "lic": TERMS[m["source"]][0]}


args = sys.argv[1:]
dry, private = "--dry" in args, "--private" in args
pos = [a for a in args if not a.startswith("--")]
wdir, only = Path(pos[0]), set(pos[1:])
stage = Path(tempfile.mkdtemp(prefix="hf_dbis_", dir=wdir.parent))
keep, rows, names = set(), [], set()
for name, m in MODELS.items():
    if not m["sha256"] or (only and name not in only):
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
    readme, terms, texts = card(name, p.stat().st_size)
    ops = [(p, m["file"]), (json.dumps(c, indent=1, ensure_ascii=False).encode("utf-8"), Path(m["file"]).stem + ".json"),
           (readme.encode("utf-8"), "README.md"), (terms.encode("utf-8"), "LICENSE.md")]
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
api = None
if not dry:
    import huggingface_hub
    from huggingface_hub import HfApi

    import hf_push
    huggingface_hub.set_client_factory(hf_push._client_factory)
    api = HfApi()
    rows += existing_rows(api, names)
order = list(MODELS)
rows.sort(key=lambda r: order.index(r["name"]))
index, terms = index_card(rows)
(stage / "README.md").write_text(index, encoding="utf-8")
(stage / "LICENSE.md").write_text(terms, encoding="utf-8")
print(index)
if dry:
    print(f"dry run: staged in {stage}")
    sys.exit(0)
hf_push.push(stage, HF_REPO, "model", lfs=["*.wpk", "*/licenses/*.txt"],
             message="one folder per model: weight file, cards and terms", private=private)
prune(api, keep, names)
for n in sorted(names):
    print(f"{n}: https://huggingface.co/{HF_REPO}/resolve/main/{path(n)}")
print(f"staged files left in {stage}")

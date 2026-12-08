"""Write the tables of the ported methods (01.12) into DBIS.md and PACKAGE.md, between the markers
<!-- ports:begin --> and <!-- ports:end --> (added before "## dbisf on every test set" / "## Training" the first time).

    python tools/docs_ports.py

From dbis.MODELS / dbis.SOURCES (the models in the package) and results/dbis/ports.json (their numbers, made by the
merge of 01.12). Running it again rewrites only the text between the markers.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import dbis  # noqa: E402
from terms_dbis import classify  # noqa: E402

NUM = json.loads((ROOT / "results" / "dbis" / "ports.json").read_text(encoding="utf-8"))["models"]
HF = None   # 08.12: per model, f"https://huggingface.co/{dbis.repo(n)}/tree/main"
BEGIN, END = "<!-- ports:begin -->", "<!-- ports:end -->"


def ms(x):
    return "–" if x is None else f"{x:.1f} ms" if x < 1000 else f"{x / 1000:.2f} s"


def terms(m):
    labs, nc, none = [], False, False
    srcs = [m["source"], *[s for s in m.get("sources", []) if s != m["source"]]]
    for s in srcs:
        src = dbis.SOURCES[s]
        texts = [src["license"]] + [e.get("license", src["license"]) for e in src.get("extra", [])
                                    if isinstance(src.get("extra"), list) and isinstance(e, dict)]
        for t in texts:
            c = classify(t)
            labs.append(c["label"])
            nc, none = nc or c["nc"], none or c["none"]
    lab = "; ".join(dict.fromkeys(labs))
    return ("**no license stated**" if none and lab == "no license stated" else
            f"**no license stated** ({lab})" if none else f"**non-commercial**: {lab}" if nc else lab), nc, none


names = [n for n in dbis.MODELS if n not in dbis.HAND[1]]
fams = {}
for n in names:
    fams.setdefault(dbis.SOURCES[dbis.MODELS[n]["source"]]["arch"], []).append(n)
n_nc = sum(terms(dbis.MODELS[n])[1] for n in names)
n_none = sum(terms(dbis.MODELS[n])[2] for n in names)
n_f = sum(n.startswith("dbisf-") for n in names)
stat = {}
for n in names:
    stat[NUM.get(n, {}).get("status")] = stat.get(NUM.get(n, {}).get("status"), 0) + 1

rows = ["| Model | Method | Trained on | Size | GoPro PSNR, dB | Per 720p frame | Status | Terms |",
        "|---|---|---|---:|---:|---:|---|---|"]
for n in sorted(names, key=lambda n: (dbis.SOURCES[dbis.MODELS[n]["source"]]["method"].lower(), n)):
    m, e = dbis.MODELS[n], NUM.get(n, {})
    src = dbis.SOURCES[m["source"]]
    size = f"{e['bytes'] / 1e6:.0f} MB" if e.get("bytes") else "–"
    psnr = f"{e['gopro_psnr']:.4f}" if e.get("gopro_psnr") is not None else "–"
    if e.get("gopro_delta_db") is not None:
        psnr += f" ({'−' if e['gopro_delta_db'] < 0 else '+'}{abs(e['gopro_delta_db']):.3f})"
    rows.append(f"| [`{n}`](https://huggingface.co/{dbis.repo(n)}/tree/main/{n}) | {src['method']} ({src['venue']}) | {src.get('trained_on') or '–'} | {size} | "
                f"{psnr} | {ms(e.get('latency_ms'))} | {e.get('status') or '–'} | {terms(m)[0]} |")
dbis_md = [BEGIN, "", "### Every ported method (01.12)", "",
           f"{len(names)} more models of {len(fams)} methods, ported from their authors' code by the mass port of "
           f"28.11 to 01.12 ({len(names) - n_f} dbis, {n_f} dbisf), every one with the same `dbis.load(name)` and "
           "`net.restore(frames)`. Status of a dbis model: the equality check of its port against the authors' code on "
           "GoPro GOPR0384_11_00 (exact: largest difference of an output value 1e-4 or less and the same PSNR to "
           "0.0005 dB; close: within 1e-2 and 0.01 dB, from float16 or a replaced CUDA kernel, exact in float32). "
           "Status of a dbisf model: done (within 0.05 dB of the authors on every set of its leaderboard row, latency "
           "measured) or partial (a number is missing). GoPro PSNR: the leaderboard row of the authors' code, which "
           "dbis reproduces; for dbisf the row plus its measured difference (in brackets). Per 720p frame: the "
           "latency harness of the benchmark on one A100, batch 1. Every number and its source: "
           "[`results/dbis/ports.json`](results/dbis/ports.json).", "",
           f"Terms: {n_nc} models are for non-commercial use only and {n_none} come from repositories that state no "
           "license (the authors keep all rights; shared for research and evaluation). The column Terms marks both; "
           "each model's folder on Hugging Face has its `LICENSE.md`.", ""] + rows + ["", END]

fam_rows = ["| Method | Models | Terms |", "|---|---|---|"]
for arch, ns in sorted(fams.items(), key=lambda kv: dbis.SOURCES[dbis.MODELS[kv[1][0]]["source"]]["method"].lower()):
    src = dbis.SOURCES[dbis.MODELS[ns[0]]["source"]]
    t = "; ".join(dict.fromkeys(terms(dbis.MODELS[n])[0] for n in ns))
    fam_rows.append(f"| {src['method']} ({src['venue']}) | " + ", ".join(f"`{n}`" for n in ns) + f" | {t} |")
pkg_md = [BEGIN, "", f"And {len(names)} more models of {len(fams)} methods (01.12; numbers in "
          "[DBIS.md](https://github.com/illaitar/deblurring-is-solved/blob/main/DBIS.md)). "
          f"{n_nc} of them are for non-commercial use only and {n_none} come from repositories that state no license: "
          "the column Terms says which.", ""] + fam_rows + ["", END]


def put(path, block, before):
    p = ROOT / path
    s = p.read_text(encoding="utf-8")
    text = "\n".join(block)
    if BEGIN in s:
        s = re.sub(re.escape(BEGIN) + ".*?" + re.escape(END), lambda _: text, s, flags=re.S)
    else:
        i = s.index(before)
        s = s[:i] + text + "\n\n" + s[i:]
    p.write_text(s, encoding="utf-8")
    print(f"{path}: {len(block)} lines between the markers")


put("DBIS.md", dbis_md, "## dbisf on every test set")
put("PACKAGE.md", pkg_md, "## Training")

# NOTICE: the code of every new package re-implements its authors' code and keeps its terms (each package's
# __init__.py has the full credits)
hand_arch = {dbis.SOURCES[s]["arch"] for s in dbis.HAND[0]}
note = [BEGIN, "", "Ported 28.11-01.12 (one folder per method; the license as the authors' repository states it, the text "
        "in hf/dbis/licenses/ where the repository has a license file):", ""]
for arch in sorted(fams):
    if arch in hand_arch:
        continue
    seen = []
    for n in fams[arch]:
        src = dbis.SOURCES[dbis.MODELS[n]["source"]]
        if (src["code"], src["license"]) not in seen:
            seen.append((src["code"], src["license"]))
    note.append(f"dbis/{arch}/")
    for code, lic in seen:
        c = classify(lic)
        mark = " [NON-COMMERCIAL]" if c["nc"] else " [NO LICENSE STATED: all rights with the authors]" if c["none"] else ""
        note += [f"    {code}", f"    {lic}{mark}"]
note += ["", END]
p = ROOT / "NOTICE"
if not p.exists():
    sys.exit("no NOTICE here (the cluster copy has none): run this in the repository")
s = p.read_text(encoding="utf-8")
text = "\n".join(note)
s = re.sub(re.escape(BEGIN) + ".*?" + re.escape(END), lambda _: text, s, flags=re.S) if BEGIN in s else s.rstrip() + "\n\n" + text + "\n"
p.write_text(s, encoding="utf-8")
print(f"NOTICE: {len(note)} lines between the markers")
print({k: v for k, v in stat.items()})

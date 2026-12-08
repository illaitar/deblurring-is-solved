"""Rewrite only the cards (README.md, LICENSE.md) of Illaitar/dbis and Illaitar/dbisf from the current generator.

    python tools/hf_cards_dbis.py [--dry]           # run where you are logged in to Hugging Face

08.12: made for the paper (arXiv:2612.10878) and the split into two repositories, after the weight files had left the
machine. For each repository (dbis.HF_REPO: dbis-<method>, dbis.HF_REPO_FAST: dbisf-<method>) it reads the JSON card of
every model folder that belongs there (its file size), builds the folder's README.md and LICENSE.md with card() and the
repository's README.md and LICENSE.md with index_card() of tools/hf_upload_dbis.py, and commits the files that differ
from the repository in commits of at most 100 files. Weight files and JSON cards are not touched.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
SRC = (ROOT / "tools" / "hf_upload_dbis.py").read_text(encoding="utf-8")
NS = {"__file__": str(ROOT / "tools" / "hf_upload_dbis.py"), "__name__": "hf_upload_dbis_cards"}
exec(compile(SRC.split("\nargs = sys.argv[1:]\n")[0], "hf_upload_dbis.py", "exec"), NS)   # the functions, not the upload

import huggingface_hub                                   # noqa: E402
from huggingface_hub import CommitOperationAdd, HfApi    # noqa: E402

import hf_push                                           # noqa: E402

dry = "--dry" in sys.argv
huggingface_hub.set_client_factory(hf_push._client_factory)
api = HfApi()
MODELS, repo = NS["MODELS"], NS["repo"]
order = list(MODELS)
for rp in (NS["HF_REPO"], NS["HF_REPO_FAST"]):
    files = hf_push._retry(f"list {rp}", lambda rp=rp: api.list_repo_files(rp))
    have = set(files)

    def text(f, rp=rp):
        return Path(hf_push._retry(f"get {f}", lambda: api.hf_hub_download(rp, f))).read_text(encoding="utf-8")

    ops, rows = [], []
    for f in files:
        top, _, rest = f.partition("/")
        if top in MODELS and repo(top) == rp and rest == Path(MODELS[top]["file"]).stem + ".json":
            c = json.loads(text(f))
            readme, terms_md, _ = NS["card"](top, c["bytes"])
            for name, new in (("README.md", readme), ("LICENSE.md", terms_md)):
                q = f"{top}/{name}"
                if new != (text(q) if q in have else ""):
                    ops.append(CommitOperationAdd(q, new.encode("utf-8")))
            rows.append(NS["row_of"](top, c["bytes"]))
    rows.sort(key=lambda r: order.index(r["name"]))
    index, root_terms = NS["index_card"](rows, rp)
    for name, new in (("README.md", index), ("LICENSE.md", root_terms)):
        if new != (text(name) if name in have else ""):
            ops.append(CommitOperationAdd(name, new.encode("utf-8")))
    print(f"{rp}: {len(rows)} model folders, {len(ops)} cards to update")
    if dry:
        for o in ops[:2]:
            print("---", o.path_in_repo)
            print(o.path_or_fileobj.decode("utf-8")[:1200])
        continue
    for k in range(0, len(ops), 100):
        part = ops[k:k + 100]
        hf_push._retry(f"commit {k}", lambda part=part, rp=rp: api.create_commit(
            rp, part, commit_message="Cards: the paper, arXiv:2612.10878; dbis and dbisf in two repositories"))
        print("  committed", k + len(part))

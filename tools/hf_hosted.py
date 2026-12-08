"""hf_hosted.py: which dbis models are on Hugging Face now, for the site's download links.

    python tools/hf_hosted.py            # -> results/dbis/hosted.json

Lists the repositories dbis.HF_REPO and dbis.HF_REPO_FAST (08.12: dbis and dbisf, one folder per model) through the
public Hugging Face API and keeps every model of the
package registry (dbis.MODELS) whose weight file is in its folder: {model: {"file": ..., "bytes": ...}}. The site links a
leaderboard row to a model only when the model is in this file, so a model is offered for download once it is uploaded
(tools/hf_upload_dbis.py) and this file is rewritten.
"""
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import dbis  # noqa: E402

size = {}
for rp in (dbis.HF_REPO, dbis.HF_REPO_FAST):
  url = f"https://huggingface.co/api/models/{rp}/tree/main?recursive=true"
  tree = []
  while url:                      # 01.12: the listing comes in pages (about 1,000 entries); the next one is in the Link header
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "dbis-site-builder"}), timeout=60) as r:
        tree += json.load(r)
        nxt = [p.split(";")[0].strip(" <>") for p in (r.headers.get("Link") or "").split(",") if 'rel="next"' in p]
    url = nxt[0] if nxt else None
  size.update({(rp, x["path"]): (x.get("lfs") or {}).get("size", x.get("size")) for x in tree if x.get("type") == "file"})
hosted = {}
for name, m in sorted(dbis.MODELS.items()):
    p = (dbis.repo(name), f"{name}/{m['file']}")
    if p in size:
        hosted[name] = {"file": m["file"], "bytes": size[p]}
out = ROOT / "results" / "dbis" / "hosted.json"
with open(out, "w", encoding="utf-8", newline="\n") as f:
    json.dump(hosted, f, indent=1, sort_keys=True)
    f.write("\n")
print(f"{len(hosted)} of {len(dbis.MODELS)} registry models are on {dbis.HF_REPO} and {dbis.HF_REPO_FAST} -> {out.relative_to(ROOT)}")

"""Merge the ported methods (one work folder per family, made by the port agents of 28.11-01.12) into the dbis package.

    python tools/merge_ports.py WORK_ROOT --base BASE_DBIS [--weights FILE] [--exclude FILE] [--all] [--dry]

WORK_ROOT/<family>/dbis/<pkg>/ is a port: the package's code and its registry.json ({"sources": ..., "models": ...},
the format of dbis.SOURCES / dbis.MODELS). BASE_DBIS is the dbis package the ports started from (a copy of dbis/ of
28.11): a file of an existing package (nafnet, concertormer, dstnetplus, ...) that a port extended is taken only if this
repository still has the base version of it or the port's version this script copied last (results/dbis/ports_merge.json), so a change
made here by hand is never overwritten (a conflict stops the script). Files are never deleted. Running it again changes nothing unless a port changed.

The registries go into dbis/_ports.py (PORT_SOURCES, PORT_MODELS), which dbis/__init__.py merges after its own
entries: an entry written in dbis/__init__.py is never replaced. sha256 of a model: the one in --weights
(model -> {"sha256", "bytes"}, written by the conversion: dbis files from the authors' checkpoints, dbisf files from the
ports' weights/), else the one in its registry. Without --all, only models with a sha256 that are not in --exclude
(model -> reason) are written, and only the sources they use; --all writes every model (sha256 null where not made
yet), for the conversion itself.
"""
import argparse
import filecmp
import json
import pprint
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKIP_SUFFIX = (".pyc", ".bak", ".orig", ".pre_dbisf", ".r1128", ".qc64")
DROP_MODEL_KEYS = {"local_file"}           # paths inside a port's work folder


def port_files(pkg):
    """The files of a port's package that belong in dbis/<pkg>/: code and data, not caches, backups or registry.json."""
    for p in sorted(pkg.rglob("*")):
        rel = p.relative_to(pkg)
        if not p.is_file() or "__pycache__" in rel.parts or p.name == "registry.json" or p.name.endswith(SKIP_SUFFIX) \
                or ".bak" in p.name or p.name.startswith("registry"):
            continue
        yield rel


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("work", type=Path)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--weights", type=Path)
    ap.add_argument("--exclude", type=Path)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--adopt", action="store_true", help="take the files of the ports' packages found here as copies made "
                    "by this script (once, for copies made before results/dbis/ports_merge.json existed)")
    ap.add_argument("--changed", type=Path, help="write the packages whose code changed to this JSON file")
    a = ap.parse_args()
    sys.path.insert(0, str(ROOT))
    import dbis
    hand_s, hand_m = set(dbis.HAND[0]), set(dbis.HAND[1])
    weights = json.loads(a.weights.read_text()) if a.weights and a.weights.exists() else {}
    exclude = json.loads(a.exclude.read_text()) if a.exclude and a.exclude.exists() else {}

    import hashlib
    man_p = ROOT / "results" / "dbis" / "ports_merge.json"     # file -> sha256 of the port's version copied here last
    man = json.loads(man_p.read_text()) if man_p.exists() else {}

    def sha(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()
    copied, same, conflicts, changed = [], 0, [], set()
    sources, models, origin = {}, {}, {}
    for reg in sorted(a.work.glob("*/dbis/*/registry.json")):
        pkg, fam = reg.parent, reg.parent.parent.parent.name
        for rel in port_files(pkg):
            src, dst, base = pkg / rel, ROOT / "dbis" / pkg.name / rel, a.base / pkg.name / rel
            key = f"dbis/{pkg.name}/{rel.as_posix()}"
            if dst.exists() and filecmp.cmp(src, dst, shallow=False):
                same += 1
                man.setdefault(key, sha(dst))
                continue
            ours = dst.exists() and (man.get(key) == sha(dst) or (a.adopt and key not in man))
            if dst.exists() and not ours and not (base.exists() and filecmp.cmp(base, dst, shallow=False)):
                conflicts.append(f"{fam}: {key} differs here and in the port (and here is neither the base nor the "
                                 "port's version copied before)")
                continue
            copied.append(key + (" (updated)" if dst.exists() else ""))
            changed.add(pkg.name)
            if not a.dry:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                man[key] = sha(dst)
        r = json.loads(reg.read_text(encoding="utf-8"))
        for k, v in r.get("sources", {}).items():
            if k in hand_s:
                if v != dbis.SOURCES[k]:
                    print(f"note: {fam} has its own version of source {k}; dbis/__init__.py's is kept")
                continue
            if k in sources and sources[k] != v:
                conflicts.append(f"source {k}: {origin[k]} and {fam} differ")
            sources[k], origin[k] = v, fam
        for k, v in r.get("models", {}).items():
            if k in hand_m:
                continue
            v = {x: y for x, y in v.items() if x not in DROP_MODEL_KEYS}
            if k in models and models[k] != v:
                conflicts.append(f"model {k}: {origin['m:' + k]} and {fam} differ")
            models[k], origin["m:" + k] = v, fam
    if conflicts:
        sys.exit("conflicts:\n  " + "\n  ".join(conflicts))
    if not a.dry:
        man_p.write_text(json.dumps(dict(sorted(man.items())), indent=0), encoding="utf-8")
    if a.changed:
        a.changed.write_text(json.dumps(sorted(changed)))

    out_m = {}
    for k, v in models.items():
        v = dict(v)
        w = weights.get(k)
        if w:
            if v.get("sha256") and v["sha256"] != w["sha256"]:
                sys.exit(f"{k}: the registry's sha256 {v['sha256']} differs from the file's {w['sha256']}")
            v["sha256"] = w["sha256"]
        if not a.all and (not v.get("sha256") or k in exclude):
            continue
        out_m[k] = v
    used = {s for v in out_m.values() for s in [v["source"], *v.get("sources", [])]}
    out_s = {k: v for k, v in sources.items() if a.all or k in used}
    missing = sorted(s for s in used if s not in out_s and s not in hand_s)
    if missing:
        sys.exit(f"models refer to sources no registry has: {missing}")

    text = ('"""The models of the mass port (28.11-01.12): written by tools/merge_ports.py from the registry.json of each\n'
            "port, do not edit. dbis/__init__.py merges them after its own entries (see SOURCES, MODELS there).\n"
            '"""\n\n'
            f"PORT_SOURCES = {pprint.pformat(out_s, width=120, sort_dicts=False)}\n\n"
            f"PORT_MODELS = {pprint.pformat(out_m, width=120, sort_dicts=False)}\n")
    target = ROOT / "dbis" / "_ports.py"
    changed = not target.exists() or target.read_text(encoding="utf-8") != text
    if not a.dry and changed:
        target.write_text(text, encoding="utf-8")
    left = sorted(set(models) - set(out_m))
    print(f"code: {len(copied)} files copied, {same} already the same")
    for c in copied:
        print("  " + c)
    print(f"registry: {len(out_s)} sources, {len(out_m)} models in dbis/_ports.py"
          f" ({'changed' if changed else 'unchanged'}{', dry run' if a.dry else ''}); left out: {len(left)}")
    for k in left:
        print(f"  {k}: {exclude.get(k) or 'no weight file (no sha256)'}")


if __name__ == "__main__":
    main()

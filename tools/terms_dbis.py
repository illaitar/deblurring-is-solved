"""The terms of a checkpoint from the "license" text that dbis.SOURCES records for it (01.12), shared by
tools/hf_upload_dbis.py (model cards, LICENSE.md, the index of Illaitar/dbis) and tools/docs_ports.py (DBIS.md and
PACKAGE.md tables): the Hugging Face license id, a short name, and marks for non-commercial terms and for repositories
that state no license.
"""

HUB_IDS = [("academic public license", "other", "Academic Public License, non-commercial"),
           ("agpl-3.0", "agpl-3.0", "AGPL-3.0"), ("cc by-nc-sa 4.0", "cc-by-nc-sa-4.0", "CC BY-NC-SA 4.0, non-commercial"),
           ("cc by-nc 4.0", "cc-by-nc-4.0", "CC BY-NC 4.0, non-commercial"),
           ("pi-lab license", "other", "Pi-Lab License 1.0, non-commercial"),
           ("mit-style", "other", "MIT-style, non-commercial"), ("apache", "apache-2.0", "Apache-2.0"),
           ("bsd 3-clause", "bsd-3-clause", "BSD-3-Clause"), ("mit", "mit", "MIT")]


def classify(text):
    """The license of one checkpoint from its text in SOURCES: {"id": Hub license id, "label": short name,
    "nc": non-commercial only, "none": no license stated}."""
    t = text.lower().strip()
    if t.startswith(("none stated", "not stated", "no license")) or "states no license" in t[:60]:
        if "cc by 4.0" in t:            # TUR: the code states no license, the weights' model card says CC BY 4.0
            return {"id": "cc-by-4.0", "label": "weights CC BY 4.0 (code: no license stated)", "nc": False, "none": False}
        return {"id": "other", "label": "no license stated", "nc": False, "none": True}
    for key, hub, label in HUB_IDS:
        if t.startswith(key):
            return {"id": hub, "label": label, "nc": "non-commercial" in label, "none": False}
    return {"id": "other", "label": text.split(";")[0].split(" (")[0], "nc": "non-commercial" in t, "none": False}

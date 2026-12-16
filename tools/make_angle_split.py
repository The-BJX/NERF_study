"""Create angle-heldout views of real_newcap / real_newcap_sky.

For each base dataset (white or sky) and each training camera, a metadata-only
dataset directory is written whose images/masks are referenced in the base
dataset.  All frames of the training camera are ``train``; all frames of the
other camera are ``test`` (held out by elevation).

    real_newcap_train_v1  : train = low camera (v1),  test = high camera (v2)
    real_newcap_train_v2  : train = high camera (v2), test = low camera (v1)

Run ``tools/visual_hull.py --data <variant> ...`` afterwards to produce a
training-only point cloud (the base dataset's points3d uses both cameras).
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "nerf_lab" / "data"


def main():
    for base in ["real_newcap", "real_newcap_sky"]:
        src = DATA / base
        meta = json.load(open(src / "meta.json", encoding="utf-8"))
        for tr in ["v1", "v2"]:
            out = DATA / f"{base}_train_{tr}"
            out.mkdir(parents=True, exist_ok=True)
            m = copy.deepcopy(meta)
            m["name"] = out.name
            m["split_mode"] = "angle_heldout"
            m["train_view"] = tr
            m["heldout_view"] = "v2" if tr == "v1" else "v1"
            for f in m["frames"]:
                f["split"] = "train" if f["view"] == tr else "test"
                # path relative to the variant directory
                for key in ("file", "mask"):
                    f[key] = "../" + base + "/" + f[key].replace("\\", "/")
            m["note"] = m.get("note", "") + f" | angle split: train={tr}, heldout={'v2' if tr == 'v1' else 'v1'}"
            json.dump(m, open(out / "meta.json", "w", encoding="utf-8"), indent=1)
            ntr = sum(x["split"] == "train" for x in m["frames"])
            nte = sum(x["split"] == "test" for x in m["frames"])
            print(f"[split] {out.name}: train {ntr} ({tr}), test {nte}")


if __name__ == "__main__":
    main()

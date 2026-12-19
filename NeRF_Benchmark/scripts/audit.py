"""Independent split, reprojection, foreground and output checks. CPU only."""

from pathlib import Path as P
import json
import zipfile
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from report import Kmat

z = zipfile.ZipFile("datasets/original/pos3b.zip")
w2c = {}
for line in z.read("colmap/images.txt").decode().splitlines():
    if not line or line.startswith("#"):
        continue
    s = line.split()
    w2c[s[-1]] = np.c_[
        Rotation.from_quat(np.array(s[2:5] + s[1:2], float)).as_matrix(),
        np.array(s[5:8], float),
    ]
for path in sorted(P("datasets/splits").glob("*.json")):
    s = json.loads(path.read_text())
    name = s["dataset"]
    root = P("datasets/processed", name)
    m = json.loads((root / "meta.json").read_text())
    ids = {
        k: set(x["index"] for x in s[k]) for k in ["train", "test", "val", "excluded"]
    }
    assert set.union(*ids.values()) == set(range(len(m["frames"])))
    assert sum(len(a) for a in ids.values()) == len(m["frames"])
    for k in ids:
        assert all(m["frames"][x["index"]]["id"] == x["id"] for x in s[k])
    if path.stem.endswith("_high"):
        assert (
            max(x["deg"] for x in s["train"]) <= 25
            and min(x["deg"] for x in s["test"]) >= 45
        )
    if name != path.stem:
        continue
    K = Kmat(m, m["width"], m["height"])
    pixels = []
    coverage = []
    err = []
    for f in m["frames"]:
        C = np.array(f["c2w"])
        T = np.linalg.inv(C)[:3]
        center = np.array(m["target"])
        X = center + np.eye(3) * (0.03 if name in ("pos3b", "newcap") else 0.5)

        def uv(A):
            q = (X @ A[:, :3].T + A[:, 3]) @ K.T
            return q[:, :2] / q[:, 2:]

        if name == "pos3b":
            err.append(abs(uv(w2c[P(f["id"]).name]) - uv(T)).max())
        point = K @ (T[:, :3] @ center + T[:, 3])
        u, v = (point[:2] / point[2]).astype(int)
        mask = Image.open(root / f["mask"])
        pixels.append(mask.getpixel((int(u), int(v))) > 127)
        coverage.append(f["foreground"])
    assert min(coverage) > 0 and max(coverage) < 1
    print(
        name,
        "mean foreground",
        np.mean(coverage),
        "projected target inside mask fraction",
        np.mean(pixels),
        "max COLMAP px",
        max(err, default=None),
    )
    if err:
        assert max(err) < 0.001
for path in P("results/metrics").glob("*.json"):
    r = json.loads(path.read_text())
    if "views" not in r:
        continue
    split = json.loads(P("datasets/splits", r["config"]["split"] + ".json").read_text())
    assert [v["id"] for v in r["views"]] == [x["id"] for x in split["test"]]
    for v in r["views"]:
        folder = P("results/images", r["id"], str(v["index"]))
        assert all(
            (folder / file).exists()
            for file in ["gt.png", "rgb.png", "alpha.png", "error.png", "geom.npz"]
        )
    print("verified", r["id"], len(r["views"]))

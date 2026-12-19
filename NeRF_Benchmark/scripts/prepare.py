"""Run from NeRF_Benchmark. All conversions write to separate directories."""

from pathlib import Path as P
import json
import zipfile
import hashlib
import sys
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

base = P("datasets")
flip = np.diag([1, -1, -1, 1])


def save(path, d):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(d, indent=1))


def process(name):
    zpath = base / "original" / (name + ".zip")
    z = zipfile.ZipFile(zpath)
    real = name in ("pos3b", "newcap")
    out = base / "processed" / name
    frames = []

    def read(n):
        return json.loads(z.read(n))

    def im(n):
        return Image.open(z.open(n))

    err = []
    if name == "pos3b":
        t = read("transforms.json")
        K = [t[k] for k in ("fl_x", "fl_y", "cx", "cy")]
        w, h = t["w"], t["h"]
        a = z.read("colmap/cameras.txt").decode().splitlines()[1].split()
        assert a[1] == "OPENCV" and np.allclose(
            np.array(a[2:], float), [w, h, *K, 0, 0, 0, 0], rtol=0, atol=1e-6
        )
        cams = {}
        for line in z.read("colmap/images.txt").decode().splitlines():
            if not line or line.startswith("#"):
                continue
            s = line.split()
            M = np.eye(4)
            M[:3, :3] = Rotation.from_quat(np.array(s[2:5] + s[1:2], float)).as_matrix()
            M[:3, 3] = s[5:8]
            cams[s[-1]] = M
        assert len(cams) == len(t["frames"]) == 140
        for i, f in enumerate(t["frames"]):
            C = np.array(f["transform_matrix"]) @ flip
            err.append(
                float(abs(np.linalg.inv(C) - cams[P(f["file_path"]).name]).max())
            )
            assert f["split"] == ("test" if i % 7 == 0 else "train")
            frames.append((f["file_path"], f["mask_path"], C, f["split"], None))
        assert max(err) < 1e-6
        lo, hi = [-0.0717, -0.0696, -0.17], [0.1283, 0.1304, 0.02]
        center = [0.0283, 0.0304, -0.07]
    elif name == "newcap":
        m = read("real_newcap/meta.json")
        assert m["convention"] == "opencv_c2w" and m["bg_color"] == [1] * 3
        K = [m[k] for k in ("fx", "fy", "cx", "cy")]
        w, h = m["width"], m["height"]
        lo, hi = m["bounds_min"], m["bounds_max"]
        center = m["calib"]["world_centre"][:2] + [-0.07]
        for f in m["frames"]:
            frames.append(
                (
                    "real_newcap/" + f["file"],
                    "real_newcap/" + f["mask"],
                    np.array(f["c2w"]),
                    f["split"],
                    f["view"],
                )
            )
    else:
        lo, hi = [-1.5] * 3, [1.5] * 3
        center = [0] * 3
        for s in ["train", "val", "test"]:
            m = read(name + "/transforms_" + s + ".json")
            for f in m["frames"]:
                frames.append(
                    (
                        name + "/" + f["file_path"].removeprefix("./") + ".png",
                        None,
                        np.array(f["transform_matrix"]) @ flip,
                        s,
                        None,
                    )
                )
        w, h = im(frames[0][0]).size
        K = [w / 2 / np.tan(m["camera_angle_x"] / 2)] * 2 + [w / 2, h / 2]
    assert len(set(f[0] for f in frames)) == len(frames)
    meta = dict(
        name=name,
        convention="opencv_c2w",
        width=w,
        height=h,
        fx=K[0],
        fy=K[1],
        cx=K[2],
        cy=K[3],
        near=0.05 if real else 2.0,
        far=1.2 if real else 6.0,
        bounds_min=lo,
        bounds_max=hi,
        bg_color=[1] * 3,
        target=center,
        frames=[],
        sha256=hashlib.sha256(zpath.read_bytes()).hexdigest(),
        max_colmap_error=max(err, default=None),
    )
    for folder in ["images", "masks"]:
        (out / folder).mkdir(parents=True, exist_ok=True)
    hashes = {}
    for i, (fn, mn, C, s, v) in enumerate(frames):
        assert (
            np.allclose(C[:3, :3].T @ C[:3, :3], np.eye(3), atol=1e-5)
            and abs(np.linalg.det(C[:3, :3]) - 1) < 1e-5
        )
        dx = C[:3, 3] - center
        e = float(
            np.degrees(np.arcsin(dx[2] * (-1 if real else 1) / np.linalg.norm(dx)))
        )
        x, y, d = C[:3, :3].T @ (-dx)
        u, b = K[0] * x / d + K[2], K[1] * y / d + K[3]
        assert d > 0 and 0 < u < w and 0 < b < h, (fn, u, b)
        img = im(fn)
        if mn:
            mask = im(mn).convert("L")
            rgb = img.convert("RGB")
        else:
            mask = img.getchannel("A")
            rgb = Image.new("RGB", (w, h), "white")
            rgb.paste(img, (0, 0), mask)
        assert mask.size == rgb.size == (w, h) and mask.getextrema() == (0, 255)
        key = hashlib.sha256(rgb.tobytes()).hexdigest()
        assert hashes.setdefault(key, s) == s, fn
        paths = ["%s/%04d.png" % (k, i) for k in ("images", "masks")]
        for a, p in zip([rgb, mask], paths):
            if not (out / p).exists():
                a.save(out / p, compress_level=1)
        meta["frames"].append(
            dict(
                id=fn,
                file=paths[0],
                mask=paths[1],
                c2w=C.tolist(),
                split=s,
                elevation=e,
                view=v,
                foreground=float((np.asarray(mask) > 127).mean()),
            )
        )
    save(out / "meta.json", meta)

    def split(tag, labels):
        data = {
            s: [
                dict(index=i, id=f["id"], deg=f["elevation"])
                for i, f in enumerate(meta["frames"])
                if labels[i] == s
            ]
            for s in ["train", "val", "test", "excluded"]
        }
        assert data["train"] and data["test"]
        save(base / "splits" / (name + tag + ".json"), dict(dataset=name, **data))
        print(
            name + tag,
            {
                k: (
                    len(a),
                    round(min(x["deg"] for x in a), 2),
                    round(max(x["deg"] for x in a), 2),
                )
                for k, a in data.items()
                if a
            },
            max(err, default=None),
            flush=True,
        )

    split("", [f[3] for f in frames])
    if name == "newcap":
        for v in ["v1", "v2"]:
            src = read("real_newcap_train_" + v + "/meta.json")["frames"]
            assert all(
                P(a["file"]).name == P(b[0]).name
                and a["split"] == ("train" if b[-1] == v else "test")
                for a, b in zip(src, frames, strict=True)
            )
            split("_" + v, [a["split"] for a in src])
    if not real:
        split(
            "_high",
            [
                f["split"]
                if (
                    f["elevation"] >= 45
                    if f["split"] == "test"
                    else f["elevation"] <= 25
                )
                else "excluded"
                for f in meta["frames"]
            ],
        )


for n in sys.argv[1:]:
    process(n)

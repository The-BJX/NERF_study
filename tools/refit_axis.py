"""Refit the turntable axis point from branch-unified checkerboard poses.

The board poses carry a 4-fold ambiguity (90 deg rotation + an in-plane shift of
the grid origin), so a naive circle fit of the translations is polluted.  Here we
  1. pick, per frame, the 90-deg variant whose *rotation* matches the kinematic
     model (rotations are unambiguous),
  2. solve for the axis point c and the four per-variant in-plane shifts
     simultaneously with a single linear least-squares problem.

Model:  t_i + R_i[:,:2] s_k(i) = c + R_u(psi_i) (t_0 - c)
"""
from __future__ import annotations

import json

import cv2
import numpy as np

DATA = r"C:\codes\NERF_study\nerf_lab\data"

d = np.load(DATA + r"\pos3_calib_poses.npz")
R, t, times = d["R"], d["t"], d["time"]
mo = json.load(open(DATA + r"\pos3_motion.json"))
axis = np.array(mo["axis"])
rate = mo["rate"]

# --- 1. psi by accumulating relative rotations (skip flips) -------------------
psi = [0.0]
for i in range(1, len(R)):
    rv, _ = cv2.Rodrigues(R[i] @ R[i - 1].T)
    a = np.linalg.norm(rv)
    sgn = 1.0 if rv.ravel() @ axis > 0 else -1.0
    psi.append(psi[-1] + sgn * (a if a < np.deg2rad(5) else 0.0))
psi = np.array(psi)

# --- 2. choose the 90-deg variant by rotation only ---------------------------
Rzs = [cv2.Rodrigues(np.array([0, 0, np.pi / 2 * k]))[0] for k in range(4)]
R_u = np.stack([cv2.Rodrigues(axis * p)[0] for p in psi])
R0 = R[0]
variant = np.zeros(len(R), int)
for i in range(len(R)):
    errs = [np.linalg.norm(cv2.Rodrigues(R[i] @ Rzs[k] @ (R_u[i] @ R0).T)[0])
            for k in range(4)]
    variant[i] = int(np.argmin(errs))
print("variant counts", np.bincount(variant, minlength=4))

# --- 3. joint linear least squares for c and the per-variant shifts ----------
# unknown layout: c(3), s1(2), s2(2), s3(2)   (s0 = 0 by gauge)
# work in the plane perpendicular to the axis: (I - R_u) is singular along u,
# so only the 2D in-plane part of c is observable.  Basis (e1, e2) spans it.
e1 = np.cross(axis, [0.0, 0.0, 1.0])
if np.linalg.norm(e1) < 1e-6:
    e1 = np.cross(axis, [1.0, 0.0, 0.0])
e1 /= np.linalg.norm(e1)
e2 = np.cross(axis, e1)
B = np.stack([e1, e2], 1)                       # 3x2
n_unk = 2 + 3 * 2
A = np.zeros((2 * len(R), n_unk))
b = np.zeros(2 * len(R))
for i in range(len(R)):
    Rui = R_u[i]
    b[2 * i:2 * i + 2] = B.T @ (Rui @ t[0] - t[i])
    A[2 * i:2 * i + 2, 0:2] = B.T @ (np.eye(3) - Rui) @ B
    k = variant[i]
    if k >= 1:
        A[2 * i:2 * i + 2, 2 + 2 * (k - 1):4 + 2 * (k - 1)] = B.T @ R[i][:, :2]
x, *_ = np.linalg.lstsq(A, b, rcond=None)
# place c on the board plane (any point along the axis is equivalent for the
# orbit; taking the plane removes the free scalar)
c_pl = B @ x[0:2]
nrm0 = R[0][:, 2]
c = c_pl + (float((t[0] - c_pl) @ nrm0)) * axis
shifts = [np.zeros(3)] + [np.r_[x[3 + 2 * (k - 1):5 + 2 * (k - 1)], 0.0] for k in range(1, 4)]
print("axis point c", np.round(c, 4), "m")
print("variant shifts (cm)", [np.round(s[:2] * 100, 2) for s in shifts])

# --- 4. residuals -----------------------------------------------------------
res_r, res_t = [], []
for i in range(len(R)):
    Rp = R_u[i] @ R[0] @ Rzs[variant[i]]
    tp = c + R_u[i] @ (t[0] - c)
    ti = t[i] + R[i][:, :2] @ shifts[variant[i]][:2]
    res_r.append(np.degrees(np.linalg.norm(cv2.Rodrigues(Rp @ R[i].T)[0])))
    res_t.append(np.linalg.norm(tp - ti) * 100)
print(f"residual rotation {np.mean(res_r):.2f} deg (max {np.max(res_r):.2f}), "
      f"translation {np.mean(res_t):.3f} cm (max {np.max(res_t):.3f})")

# axis line should pass through the plate centre; report its in-plane offset
nrm = R[0][:, 2]
print("plane normal vs axis: %.2f deg" % np.degrees(
    np.arccos(np.clip(abs(nrm @ axis), -1, 1))))

mo["c"] = c.tolist()
mo["c_fit"] = dict(res_rot_deg=float(np.mean(res_r)),
                   res_trans_cm=float(np.mean(res_t)))
json.dump(mo, open(DATA + r"\pos3_motion.json", "w"), indent=1)
np.savez(DATA + r"\pos3_motion_fit.npz", c=c, shifts=np.array(shifts),
         variant=variant, psi=psi, t0=t[0], R0=R[0])
print("wrote pos3_motion.json (c updated) + pos3_motion_fit.npz")

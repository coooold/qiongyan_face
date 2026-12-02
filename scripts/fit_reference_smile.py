#!/usr/bin/env python3
"""Rebuild the closed-mouth reference expression (requires OSQP 1.1.3).

Fit native displacements in millimetres, keeping the dental interface fixed.
Each new triangle contact adds separating-plane inequalities. Path-area cuts
keep a folded lip triangle from flattening between neutral and peak.
"""

import argparse
import hashlib
import json
import os
import struct
import subprocess
import tempfile
from itertools import product
from pathlib import Path

import numpy as np
import osqp
from scipy import sparse
from scipy.sparse import load_npz

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / ".work/refine-v2/subdivision"
TARGET = Path(__file__).with_name("data") / "reference-expressions/smile-target.npz"
ASSETS = ROOT / "dist/assets"
NATIVE_SHA256 = "93686b72295f6b210bed67eff04234d0858adcac4fabd130bbc198e6e3b052a9"


def contacts(v, t, folder):
    rows = np.empty(len(t), [("tri", "<u4", 3), ("id", "<u4"), ("changed", "u1")])
    rows["tri"] = t
    rows["id"] = np.arange(len(t))
    rows["changed"] = 1
    with open(folder / "mesh.bin", "wb") as f:
        f.write(struct.pack("<II", len(v), len(t)))
        (v / 1000).astype("<f8").tofile(f)
        rows.tofile(f)
    dest = folder / "hits.json"
    subprocess.run(
        [
            str(
                ROOT
                / ".work/refine-v8"
                / (
                    "triangle-intersections-v8.exe"
                    if os.name == "nt"
                    else "triangle-intersections-v8"
                )
            ),
            str(folder / "mesh.bin"),
            str(dest),
        ],
        check=True,
        capture_output=True,
    )
    return {tuple(x[:2]) for x in json.loads(dest.read_text())["intersections"]}


def solve(folder, output):
    # All spatial constraints below use millimetres.
    fit = json.loads((ASSETS / "fitted.json").read_text("utf8"))
    native_file = ASSETS / fit["verticesFile"]
    if hashlib.sha256(native_file.read_bytes()).hexdigest() != NATIVE_SHA256:
        raise ValueError("The frozen mouth target requires the v31 native baseline.")
    fitted = np.fromfile(native_file, "<f4").reshape(-1, 3)
    target_data = np.load(TARGET)
    neutral = fitted.copy()
    neutral[target_data["rest_indices"]] += target_data["rest_correction"]
    desired = fitted.copy()
    desired[target_data["indices"]] = target_data["peak"]
    v = neutral.astype(float) * 1000
    raw = desired.astype(float) * 1000 - v
    sym = json.loads((ASSETS / fit["faceSymmetryFile"]).read_text("utf8"))
    N = len(v)
    idmap = np.arange(N)
    idmap[sym["recipients"]] = sym["donors"]
    mouth = (np.abs(v[:, 0]) < 70) & (v[:, 1] > 188) & (v[:, 1] < 272) & (v[:, 2] > 76)
    unique = np.unique(idmap[mouth])
    roles = np.full(N, -1)
    roles[unique] = np.arange(len(unique))
    roles = roles[idmap]
    nvar = len(unique)
    levels = []
    pins = set()
    for l in range(3):
        top = np.load(SUB / f"topology_l{l}.npz")
        t = top["triangles"]
        comp = top["component_id"][t[:, 0]]
        st = load_npz(SUB / f"stencil_l{l}.npz").tocsr()
        b = st @ v
        before = contacts(b, t, folder)
        touched = [i for i, j in before if comp[i] == 0 and comp[j] >= 3]
        pins.update(roles[st[np.unique(t[touched])].indices])
        levels.append((t, comp, st, b, before))
    pins.discard(-1)
    t = levels[0][0]
    edges = np.unique(
        np.sort(np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1), axis=0
    )
    a, b = edges.T
    valid = (roles[a] >= 0) & (roles[b] >= 0) & (roles[a] != roles[b])
    a, b = a[valid], b[valid]
    s = 3 / np.maximum(np.linalg.norm(v[a] - v[b], axis=1), 0.5)
    D = sparse.coo_matrix(
        (np.r_[s, -s], (np.tile(np.arange(len(a)), 2), np.r_[roles[a], roles[b]])),
        shape=(len(a), nvar),
    ).tocsr()

    # Per-vertex shifts (mm), reflected at the native correspondence pairs.
    sg = np.sign(v[:, 0] - sym["planeXMetres"] * 1000)
    target = raw[unique].copy()
    target[:, 0] *= sg[unique]
    signs = np.ones((N, 3))
    signs[:, 0] = sg
    weighted = np.ones(nvar)
    lm = np.load(ROOT / ".work/refine-v10/gnm_web_arrays.npz")[
        "landmark_indices"
    ].reshape(-1, 3)
    weighted[roles[lm[[48, 54]].ravel()]] = 110
    target[roles[lm[[48, 54]].ravel()], :2] *= 1.45
    weighted[roles[lm[[49, 53, 55, 59]].ravel()]] = 6
    P = sparse.kron(sparse.diags(weighted) + 3 * (D.T @ D), sparse.eye(3), format="csc")
    q = -(target * weighted[:, None]).ravel()
    hi0 = np.full((nvar, 3), 9.0)
    hi0[list(pins), :] = 0
    centers = roles[sym["centerIndices"]]
    hi0[centers[centers >= 0], 0] = 0
    A = [sparse.eye(3 * nvar, format="csr")]
    lo = [-hi0.ravel()]
    hi = [hi0.ravel()]
    seen = set()

    def add_separating_planes(l, pairs):
        t, _, S, base, _ = levels[l]
        rr = []
        cc = []
        vv = []
        bounds = []
        for i, j in pairs:
            key = (l, i, j)
            if key in seen:
                continue
            seen.add(key)
            vi, vj = t[i], t[j]
            a, b = base[vi], base[vj]
            e = np.roll(a, 1, axis=0) - a
            f = np.roll(b, 1, axis=0) - b
            m = np.cross(e[0], e[1])
            n = np.cross(f[0], f[1])
            axes = np.vstack(
                [
                    m,
                    n,
                    np.cross(e[:, None, :], f[None, :, :]).reshape(-1, 3),
                    np.cross(e, m),
                    np.cross(f, n),
                ]
            )
            axes = axes[np.linalg.norm(axes, axis=1) > 1e-14]
            axes /= np.linalg.norm(axes, axis=1)[:, None]
            axes = np.vstack([axes, -axes])
            sep = (b @ axes.T).min(0) - (a @ axes.T).max(0)
            k = sep.argmax()
            axis = axes[k]
            # Enforce separation on each vertex pair (hence on both convex triangles).
            for ia, ib in product(vi, vj):
                ns = np.r_[S[ia].indices, S[ib].indices]
                ws = np.r_[-S[ia].data, S[ib].data]
                ok = roles[ns] >= 0
                ns = ns[ok]
                ws = ws[ok]
                if not ns.size:
                    continue
                rr.extend([len(bounds)] * (3 * len(ns)))
                cc.extend((roles[ns, None] * 3 + np.arange(3)).ravel())
                vv.extend((ws[:, None] * axis * signs[ns]).ravel())
                bounds.append(-max(0, (base[ib] - base[ia]) @ axis) * 0.8)
        if bounds:
            A.append(
                sparse.coo_matrix((vv, (rr, cc)), shape=(len(bounds), 3 * nvar)).tocsr()
            )
            lo.append(bounds)
            hi.append(np.full(len(bounds), np.inf))

    for it in range(14):
        opt = osqp.OSQP()
        opt.setup(
            P=sparse.triu(P).tocsc(),
            q=q,
            A=sparse.vstack(A, format="csc"),
            l=np.concatenate(lo),
            u=np.concatenate(hi),
            eps_abs=4e-5,
            eps_rel=4e-5,
            max_iter=4500,
            verbose=False,
            polishing=False,
        )
        res = opt.solve()
        if not res.info.status.startswith("solved"):
            raise RuntimeError(res.info.status)
        w = res.x.reshape(-1, 3)
        w[list(pins)] = 0
        delta = np.zeros_like(v)
        ok = roles >= 0
        delta[ok] = w[roles[ok]] * signs[ok]
        delta[np.abs(delta) < 0.00005] = 0
        print(it, res.info.status, "corner mm", w[roles[lm[54]]].mean(0), flush=True)
        new = 0
        for l, (t, comp, st, base, before) in enumerate(levels):
            d = st @ delta
            bad = set()
            for pct in [0.25, 0.5, 0.75, 1]:
                pairs = contacts(base + pct * d, t, folder) - before
                bad.update(
                    (i, j)
                    for i, j in pairs
                    if comp[i] == 0 and comp[j] not in [1, 2] and base[t[i, 0], 1] < 270
                )

            # Along the neutral-to-peak path projected area is quadratic.
            a, b, c = base[t[:, 0]], base[t[:, 1]], base[t[:, 2]]
            du = d[t[:, 1]] - d[t[:, 0]]
            dv = d[t[:, 2]] - d[t[:, 0]]
            u = b - a
            vv = c - a
            normal = np.cross(u, vv)
            area = np.einsum("ij,ij->i", normal, normal)
            good = area > 1e-10
            unit = normal / np.maximum(area, 1e-10)[:, None]
            L = (unit * (np.cross(du, vv) + np.cross(u, dv))).sum(1)
            Q = (unit * np.cross(du, dv)).sum(1)
            peak = np.clip(-L / (2 * np.maximum(Q, 1e-20)), 0, 1)
            ratios = 1 + peak * (L + peak * Q)
            end = 1 + L + Q
            use = end < ratios
            peak[use] = 1
            ratios[use] = end[use]
            unsafe = np.where(good & (ratios < 0.22))[0]
            rows = []
            lower = []
            for k in unsafe:
                ta = peak[k]
                g1 = np.cross(vv[k] + ta * dv[k], unit[k]) * ta
                g2 = np.cross(unit[k], u[k] + ta * du[k]) * ta
                ns = []
                coeff = []
                for idx, grad in zip(t[k], [-g1 - g2, g1, g2]):
                    ids = st[idx].indices
                    valid = roles[ids] >= 0
                    ids = ids[valid]
                    ns.extend((roles[ids, None] * 3 + np.arange(3)).ravel())
                    coeff.extend(
                        (st[idx].data[valid, None] * signs[ids] * grad).ravel()
                    )
                row = sparse.csr_matrix(
                    (coeff, (np.zeros(len(ns), int), ns)), shape=(1, nvar * 3)
                )
                rows.append(row)
                lower.append(float((row @ w.ravel())[0]) + 0.28 - ratios[k])
            if rows:
                print(l, "area", len(rows), "min", ratios[unsafe].min(), flush=True)
                A.append(sparse.vstack(rows))
                lo.append(lower)
                hi.append(np.full(len(lower), np.inf))
                new += len(rows)
            if bad:
                print(l, len(bad), flush=True)
            new += len(bad)
            add_separating_planes(l, bad)
        if not new:
            output.parent.mkdir(parents=True, exist_ok=True)
            (delta * 0.001).astype("<f4").tofile(output)
            return
    raise RuntimeError("A contact or area constraint still fails on the fitted path.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / ".work/reference-expressions/reference-smile.bin",
    )
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as workspace:
        solve(Path(workspace), args.out)

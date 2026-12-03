"""Fit paired neck controls to exposed skin edges of the original left oblique photo."""
import argparse
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.sparse import coo_matrix, load_npz
from scipy.spatial import cKDTree
from scipy.optimize import lsq_linear

from refine_cheek_perioral import FIXED, PAIR
from refine_neck_chest import ASSETS, ROOT, SUB, PHOTO, images, project, ramp, read, sha, write

DATA = ROOT / 'scripts/data/oblique-neck'
BASE = DATA / 'baseline-v31'
WORK = ROOT / '.work/oblique-neck'
REFLECT = np.array([-1, 1, 1])
# Screen-left edge is occluded by the jaw above row 390. Below row 450 the
# shoulder and its strap begin. The opposite edge is exposed below the ear.
ROWS = (np.arange(390, 451), np.arange(294, 451))


def photo_curve(photo, rows, side):
    intensity = photo.min(2).astype(float)
    result = []
    for row in rows:
        line = intensity[row]
        inside = np.flatnonzero(line < 232)[side]
        outside = inside + (-1 if side == 0 else 1)
        result.append(inside + (outside-inside)*(232-line[inside])/(line[outside]-line[inside]))
    return np.array(result)


def basis(native, locked, pair, plane):
    x, y, z = native.T * 1000
    radius = abs(x - plane*1000)
    height = ramp((y-117)/18) * ramp((249-y)/14)
    # On the upper neck the jaw approaches from the front. Fade before its surface.
    weight = height * ramp((90-z)/24) * ramp((195-y)/22 + (75-z)/22)
    weight *= ramp(cKDTree(native[locked]).query(native)[0]/.009)
    weights = np.minimum(weight, weight[pair])
    heights = np.arange(125, 251, 14)
    vertical = CubicSpline(heights, np.eye(len(heights)), bc_type='clamped')(
        np.clip(y, heights[0], heights[-1]))
    # Overlapping sagittal bands distribute each measurement over the skin.
    fields = []
    for depth in [-16, 7, 32, 55]:
        band = np.exp(-.5*((z-depth)/15)**2) * weights * .001
        for axis in (0, 2):
            field = np.zeros((len(native), 3, len(heights)))
            factor = np.tanh((x-plane*1000)/18) if axis == 0 else ramp(radius/21)
            field[:, axis] = (band*factor)[:, None] * vertical
            fields.append((field + field[pair]*REFLECT[None, :, None])/2)
    return np.concatenate(fields, axis=2), len(heights)


class Outline:
    """Intersect the entire projected mesh with horizontal scan lines."""
    def __init__(self, surface, edges, camera, rows, side):
        self.camera, self.rows, self.side = camera, rows, side
        q = project(surface, camera)
        ymin, ymax = q[edges, 1].min(1), q[edges, 1].max(1)
        # Generous margin for vertical travel from X/Z displacement and camera roll.
        keep = (ymax >= rows.min()-8) & (ymin <= rows.max()+8)
        edges, ymin, ymax = edges[keep], ymin[keep], ymax[keep]
        self.ids, indices = np.unique(edges, return_inverse=True)
        local = indices.reshape(-1, 2)
        self.edges = [local[(ymin <= row+8) & (ymax >= row-8)] for row in rows]

    def measure(self, surface, fields=None):
        q = project(surface[self.ids], self.camera)
        if fields is not None:
            dq = np.einsum('ij,vjk->vik', np.array(self.camera['R'])[:2], fields[self.ids])
            dq *= np.array([1., -1.])[None, :, None]*self.camera['scale']
        curve, jac = [], []
        for row, edges in zip(self.rows, self.edges):
            a, b = edges.T
            cross = (q[a, 1] <= row) != (q[b, 1] <= row)
            a, b = a[cross], b[cross]
            t = (row-q[a, 1])/(q[b, 1]-q[a, 1])
            xx = q[a, 0] + t*(q[b, 0]-q[a, 0])
            k = xx.argmin() if self.side == 0 else xx.argmax()
            curve.append(xx[k])
            if fields is not None:
                i, j = a[k], b[k]
                slope = (q[j, 0]-q[i, 0])/(q[j, 1]-q[i, 1])
                motion = dq[i]*(1-t[k])+dq[j]*t[k]
                jac.append(motion[0]-slope*motion[1])
        return np.array(curve), np.array(jac)


def topology(level):
    stencil = load_npz(SUB/f'stencil_l{level}.npz')
    tri = np.load(SUB/f'topology_l{level}.npz')['triangles']
    edges = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    return stencil, edges


def fit_model(out):
    release = read(ROOT/'scripts/data/neck-fairing/release-v31.json')
    fit = read(BASE/'fitted.json')
    for name in ('fitted.json', fit['verticesFile'], fit['displacementFile']):
        assert sha(BASE/name) == release['sha256']['dist/assets/'+name]
    assert sha(PHOTO) == read(ROOT/'scripts/data/neck-profile/release-v27.json')['sha256']['dist/assets/reference.png']
    base, bind = [np.fromfile(BASE/name, '<f4').reshape(-1, 3).astype(float)
                  for name in (fit['verticesFile'], fit['displacementFile'])]
    plane = read(ASSETS/fit['faceSymmetryFile'])['planeXMetres']
    mapping = np.load(PAIR)
    pair = mapping['native_pair'].copy()
    pair[pair < 0] = np.flatnonzero(pair < 0)
    st2, edges2 = topology(2)
    fixed = np.load(FIXED)
    protect = np.unique(np.concatenate([fixed[k] for k in (
        'non_skin_surface_l2', 'nose_surface_l2',
        'lip_surface_l2', 'eyelid_surface_l2', 'oral_surface_l2')]))
    # The archived ear rectangle also contains exposed neck behind the jaw.
    # Protect its pinna and attachment above and lateral to the contour.
    ear = fixed['ear_surface_l2']
    ear_skin = (st2@base)[ear]
    neck_only = ((abs(ear_skin[:,0]-plane)<.046) & (ear_skin[:,1]<.248) & (ear_skin[:,2]<.012))
    protect = np.union1d(protect, ear[~neck_only])
    locked = np.unique(st2[protect].indices)
    # Lock every stencil feeding a pre-existing asymmetric S2 vertex at the
    # nape/skull junction, including the paired stencil on the other side.
    surface = st2@base
    surface_pair = mapping['vertex_pair']
    valid = surface_pair >= 0
    error = np.linalg.norm(surface[valid]-surface[surface_pair[valid]]*REFLECT-[2*plane, 0, 0], axis=1)
    asymmetric = np.flatnonzero(valid)[error > 1e-7]
    locked = np.union1d(locked, st2[asymmetric].indices)
    locked = np.union1d(locked, pair[locked])
    fields, nheight = basis(base, locked, pair, plane)
    model = base

    stencil, edges = topology(1)
    rest = stencil@model
    surface_fields = (stencil@fields.reshape(len(base), -1)).reshape(len(rest), 3, -1)
    photo = images()[1]
    oblique, front, sidecam = (fit['cameras'][i] for i in (1, 0, 2))
    measurements = []
    for side, rows in zip((0, -1), ROWS):
        rows = rows[rows%2 == 0]
        measurements.append((Outline(rest, edges, oblique, rows, side), photo_curve(photo, rows, side), 1.0))
    for cam, rows, side, weight in [(front, np.arange(346, 425, 2), 0, 1.4),
                                    (front, np.arange(346, 425, 2), -1, 1.4),
                                    (sidecam, np.arange(390, 493, 3), 0, 1.2)]:
        outline = Outline(rest, edges, cam, rows, side)
        target = (photo_curve(images()[0], rows, side) if cam is front
                  else outline.measure(stencil@base)[0])
        measurements.append((outline, target, weight))

    count = fields.shape[-1]
    coeff = np.zeros(count)
    identity = np.eye(count)
    regularize = np.vstack([.27*identity, 1.6*np.kron(np.eye(count//nheight),
                                                       np.diff(np.eye(nheight), 2, axis=0))])
    # Penalize local variation in the displacement on native skin. This stops
    # sparsely observed tangential motion from creating creases between views.
    triangles = np.load(SUB/'topology_l0.npz')['triangles']
    links = np.unique(np.sort(triangles[:, [0,1,1,2,2,0]].reshape(-1, 2), axis=1), axis=0)
    links = np.concatenate([links, links[:, ::-1]])
    u, v = links.T
    length = np.maximum(np.linalg.norm(base[u]-base[v], axis=1), .0001)
    inverse = 1/length**2
    lap = coo_matrix((inverse/np.bincount(u, inverse, minlength=len(base))[u], (u,v)),
                     shape=(len(base),len(base))).tocsr()
    flat = fields.reshape(len(base), -1)
    roughness = ((lap@flat-flat)*1000).reshape(-1,count)
    regularize = np.vstack([regularize, 2.4*roughness[roughness.any(axis=1)]])
    for _ in range(10):
        v = rest + surface_fields@coeff
        errors, derivatives = [], []
        for outline, target, weight in measurements:
            px, jac = outline.measure(v, surface_fields)
            errors.extend(weight*(target-px))
            derivatives.extend(weight*jac)
        system = np.vstack([derivatives, regularize])
        step = lsq_linear(system, np.r_[errors, -regularize@coeff],
                          bounds=(-12-coeff, 12-coeff)).x
        coeff += .65*step
    new = (model + fields@coeff).astype('<f4')
    delta = new.astype(float)-base
    updated = (bind+delta).astype('<f4')
    assert np.isfinite(new).all() and abs(updated-bind-delta).max() < 1e-8
    assert not np.any(delta[locked])
    assert np.max(abs(delta-delta[pair]*REFLECT)) < 3e-8
    a, b = st2@base, st2@new
    changed = np.any(a != b, axis=1)
    partner = mapping['vertex_pair'][changed]
    assert (partner >= 0).all()
    mirror = np.linalg.norm(b[changed]-b[partner]*REFLECT-[2*plane, 0, 0], axis=1)
    assert mirror.max() < 1e-7
    out.mkdir(parents=True, exist_ok=True)
    new.tofile(out/fit['verticesFile'])
    updated.tofile(out/fit['displacementFile'])
    result = dict(baseline=fit['modelRevision'], changedControls=int(np.any(delta, axis=1).sum()),
                  maxMoveMm=float(np.linalg.norm(delta, axis=1).max()*1000),
                  maximumS2MirrorErrorMm=float(mirror.max()*1000), edges={})
    for name, side, rows in zip(('anterior', 'posterior'), (0, -1), ROWS):
        outline = Outline(a, edges2, oblique, rows, side)
        old, new_px = [outline.measure(v)[0] for v in (a,b)]
        target = photo_curve(photo, rows, side)
        review = rows%2 == 1
        result['edges'][name] = dict(rows=[int(rows[0]),int(rows[-1])],
            oddRowRmsPx=[float(np.sqrt(np.mean((x[review]-target[review])**2))) for x in (old,new_px)])
        right_camera = fit['cameras'][5]
        opposite_side = -1 if side == 0 else 0
        mirrored = Outline(b, edges2, right_camera, rows, opposite_side).measure(b)[0]
        # Pixel centres of a 512-wide original and its mirror sum to 511.
        mismatch = float(np.max(np.abs(new_px+mirrored-511)))
        assert mismatch < .001
        result['edges'][name]['mirrorOutlineMaxDifferencePx'] = mismatch
        np.savez(out/(name+'.npz'), rows=rows, before=old, after=new_px, target=target)
    write(out/'fit-measurement.json',result)
    print(result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=WORK/'candidate')
    fit_model(parser.parse_args().out)

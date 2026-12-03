"""Fit the marked lateral neck silhouette on v35, sharing one scalar per native pair."""
import argparse
from pathlib import Path

import numpy as np
from scipy.interpolate import BSpline, CubicHermiteSpline
from scipy.optimize import lsq_linear

from refine_cheek_perioral import PAIR, turn_rms
from refine_neck_chest import ASSETS, ROOT, SUB, project, ramp, read, sha, write
from refine_oblique_neck import Outline
from refine_profile_shading import topology

DATA = ROOT/'scripts/data/subjaw-neck'
BASE = DATA/'baseline-v35'
WORK = ROOT/'.work/subjaw-neck'
REVISION = '2026-12-03-subjaw-neck-v36'


def build(out):
    out.mkdir(exist_ok=True, parents=True)
    fit = read(BASE/'fitted.json')
    baseline_revision = fit['modelRevision']
    previous = read(ROOT/'scripts/data/sternocleidomastoid/release-v35.json')['sha256']
    for key in ('verticesFile', 'displacementFile', 'faceSymmetryFile'):
        name = fit[key]
        assert sha((ASSETS if key == 'faceSymmetryFile' else BASE)/name) == previous['dist/assets/'+name]
    assert sha(BASE/'fitted.json') == previous['dist/assets/fitted.json']
    base, bind = [np.fromfile(BASE/fit[key], '<f4').reshape(-1, 3).astype(float)
                  for key in ('verticesFile', 'displacementFile')]
    sym = read(ASSETS/fit['faceSymmetryFile'])
    positive, negative = map(np.asarray, (sym['donors'], sym['recipients']))
    plane = sym['planeXMetres']
    camera = read(DATA/'outline-view.json')['camera']
    s2, tri = topology(2)
    surface = s2@base
    edges = np.concatenate([tri[:, [0,1]], tri[:, [1,2]], tri[:, [2,0]]])
    rows = np.arange(238, 451)
    outline = Outline(surface, edges, camera, rows, 0)
    before, _ = outline.measure(surface)
    # Continue the tangents of the exposed neck above and below the bump.
    start, end = 267, 424
    anchors = np.array([start, end])-rows[0]
    slopes = (before[anchors+2]-before[anchors-2])/4
    curve = CubicHermiteSpline([start, end], before[anchors], slopes)
    target = before.copy()
    inside = (rows >= start) & (rows <= end)
    target[inside] = curve(rows[inside])

    # Parameterize both sides on the marked side's chart. Taper the movement
    # in depth behind the jaw and before the posterior neck.
    folded = (base[negative]+base[positive]*[-1,1,1]+[2*plane,0,0])/2
    y = project(folded, camera)[:,1]
    x, z = abs(folded[:,0]-plane), folded[:,2]
    skin = np.load(SUB/'topology_l0.npz')['component_id']
    weight = ramp((x-.026)/.009)*np.exp(-((z-.023)/.027)**2)
    weight *= ramp((z+.025)/.016)*ramp((.064-z)/.015)
    weight *= ramp((y-253)/20)*ramp((442-y)/24)*(skin[positive]==0)*(skin[negative]==0)
    knots = np.r_[[246]*3, np.linspace(246, 448, 12), [448]*3]
    basis = BSpline.design_matrix(np.clip(y, 246, 448), knots, 3).toarray()
    native = np.zeros((len(base), basis.shape[1]))
    native[negative] = weight[:,None]*basis*.001
    native[positive] = -native[negative]
    fields = np.zeros((len(surface), 3, basis.shape[1]))
    fields[:,0] = s2@native
    coefficients = np.zeros(basis.shape[1])
    smooth = .4*np.diff(np.eye(len(coefficients)), n=2, axis=0)
    # Re-find the outermost intersection after every update, so hidden
    # triangles cannot keep driving the fit when the active contour changes.
    for _ in range(4):
        candidate = surface.copy()
        candidate[:,0] += fields[:,0]@coefficients
        current, jac = outline.measure(candidate, fields)
        system = np.vstack((jac, smooth))
        rhs = np.r_[target-current+jac@coefficients, np.zeros(len(smooth))]
        coefficients = lsq_linear(system, rhs, bounds=(0, 3)).x

    new = base.copy()
    new[:,0] += native@coefficients
    new = new.astype('<f4')
    delta = new-base
    updated = (bind+delta).astype('<f4')
    moved = delta[:,0]!=0
    assert np.isfinite(new).all() and np.isfinite(updated).all()
    assert not moved[skin!=0].any()
    assert abs(delta[negative,0]+delta[positive,0]).max()<1e-8
    assert abs(updated-bind-delta).max()<1e-8
    result = s2@new
    after, _ = outline.measure(result)
    # Reflect the complete surface about the fitted plane and measure the
    # other exposed boundary with the same scan-line convention.
    reflected = result*[-1,1,1]+[2*plane,0,0]
    opposite, _ = Outline(reflected, edges, camera, rows, 0).measure(reflected)
    core = np.arange(279, 407)-rows[0]
    assert abs(after[core]-opposite[core]).max()<.01
    assert np.max(abs(after[inside]-target[inside]))<.5
    assert max(abs(after[rows<255]-before[rows<255]))<.01
    # A smooth concave arc has no outward local minimum between its shoulders.
    assert not np.any((np.diff(after[core])[:-1]<0)&(np.diff(after[core])[1:]>0))
    # Check the actual S2 topology partners as well as the projected outlines.
    ids = np.flatnonzero((s2@moved.astype(float)) > 0)
    pairs = np.load(PAIR)['vertex_pair'][ids]
    assert (pairs >= 0).all()
    mirror_error = np.linalg.norm(result[ids]-(result[pairs]*[-1,1,1]+[2*plane,0,0]), axis=1)
    assert mirror_error.max() < 1e-7
    patch = (s2@abs(delta[:,0]))[tri].mean(1)>.00075
    report = dict(revision=REVISION, baseline=baseline_revision, changedNativeControls=int(moved.sum()),
        maximumMoveMm=float(np.max(abs(delta))*1000), mirrorDeltaErrorMm=float(abs(delta[negative]+delta[positive]).max()*1000),
        nativeBindDeltaErrorMm=float(abs(updated-bind-delta).max()*1000),
        maximumMirroredOutlineDifferencePx=float(abs(after[core]-opposite[core]).max()),
        maximumAffectedS2MirrorErrorMm=float(mirror_error.max()*1000),
        screenshotScalePixelsPerMetre=camera['scale'], targetRows=[start,end],
        maximumInwardOutlineShiftPx=float((after-before).max()),
        targetRmsPxBeforeAfter=[float(np.sqrt(np.mean((c[inside]-target[inside])**2))) for c in (before,after)],
        localNormalTurnRmsPerMetre=[turn_rms(v,tri,patch) for v in (surface,result)])
    np.savez(out/'contours.npz', rows=rows, before=before, after=after, target=target, mirrored=opposite)
    new.tofile(out/fit['verticesFile'])
    updated.tofile(out/fit['displacementFile'])
    native_hash, bind_hash = [sha(out/fit[key]) for key in ('verticesFile','displacementFile')]
    sym.update(version=36, modelRevision=REVISION, restGeometrySha256=native_hash)
    fit.update(modelRevision=REVISION, comparisonFile='subjaw-neck.json',
               browserValidationFile='browser-export-audit-subjaw-neck.json',
               faceSymmetryFile='face-animation-symmetry-subjaw-neck.json',
               fitMethod='Paired local silhouette fairing on the v35 lateral neck.',
               accuracy='Measured against the registered screenshot and a tangent-matched local neck contour.')
    write(out/fit['faceSymmetryFile'], sym)
    fit['headRefinement'].update(version=36, modelRevision=REVISION, geometrySha256=native_hash,
        bindSha256=bind_hash, faceSymmetrySha256=sha(out/fit['faceSymmetryFile']),
        geometryReport=fit['comparisonFile'], browserReport=fit['browserValidationFile'])
    fit['preservedRefinements'].update(baselineModelRevision=baseline_revision, baselineReport='sternocleidomastoid.json')
    fit['geometryMeasurementProvenance'].update(baselineModelRevision=baseline_revision,currentReport=fit['comparisonFile'])
    write(out/'fitted.json',fit)
    write(out/fit['comparisonFile'],dict(**report,nativeSha256=native_hash,bindSha256=bind_hash))
    print(report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=WORK/'candidate')
    build(parser.parse_args().out)

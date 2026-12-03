"""Rebuild the v35 neutral neck and its paired full-turn corrective in metres."""
import argparse
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree

from refine_cheek_perioral import FIXED
from refine_neck_chest import ASSETS, ROOT, SUB, ramp, read, sha, write
from refine_profile_shading import topology

DATA = ROOT/'scripts/data/sternocleidomastoid'
BASE = DATA/'baseline-v34'
WORK = ROOT/'.work/scm-turn'
REVISION = '2026-12-03-sternocleidomastoid-v35'


def build(out):
    out.mkdir(parents=True, exist_ok=True)
    fit = read(BASE/'fitted.json')
    baseline = fit['modelRevision']
    previous = read(ROOT/'scripts/data/perioral-shading/release-v34.json')['sha256']
    for name in ('fitted.json', fit['verticesFile'], fit['displacementFile'], fit['faceSymmetryFile']):
        assert sha((ASSETS if name == fit['faceSymmetryFile'] else BASE)/name) == previous['dist/assets/'+name]
    rest, bind = [np.fromfile(BASE/fit[key], '<f4').reshape(-1, 3).astype(float)
                  for key in ('verticesFile', 'displacementFile')]
    sym = read(ASSETS/fit['faceSymmetryFile'])
    a, b = map(np.asarray, (sym['donors'], sym['recipients']))
    plane = sym['planeXMetres']*1000
    mm = rest*1000
    x, y, z = mm.T
    angle = np.arctan2(abs(x-plane), z-14)
    radius = np.hypot(x-plane, z-14)
    # Angles in horizontal sections of the fitted neck. Trace two origins
    # above the manubrium/medial clavicle, merging below the mastoid.
    heights = [121, 142, 165, 188, 212, 234, 251]
    def band(angles, sigma):
        axis = PchipInterpolator(heights, np.radians(angles))(np.clip(y, heights[0], heights[-1]))
        arc_mm = radius*(angle-axis)
        return np.exp(-.5*(arc_mm/sigma)**2)

    s2, _ = topology(2)
    fixed = np.load(FIXED)
    pinna = np.load(ROOT/'scripts/data/v13/fairing/ear-scope/ear-scope-v13.npz')['l2']
    protected = [fixed[k] for k in ('oral_surface_l2', 'lip_surface_l2', 'non_skin_surface_l2')]
    locked = np.unique(s2[np.concatenate([pinna, *protected])].indices)
    clearance = cKDTree(mm[locked]).query(mm)[0]
    skin = np.load(SUB/'topology_l0.npz')['component_id'] == 0
    # The jaw projects forward above this diagonal on the fitted bust.
    neck = skin*ramp((y-121)/24)*ramp((251-y)/21)*ramp((277-y-.92*z)/15)
    neck *= ramp(clearance/17)*ramp((135-np.degrees(angle))/17)
    sternal = band([7, 18, 38, 63, 83, 97, 106], 7.5)
    clavicular = band([28, 39, 53, 70, 85, 97, 106], 11)
    belly = neck*(.60*sternal+.40*clavicular)*ramp(abs(x-plane)/7)
    # Broaden the existing narrow midline throat relief below the jaw.
    throat = neck*ramp((204-y)/19)*ramp((60-np.degrees(angle))/20)
    flank = np.exp(-.5*((x-plane-13)/7)**2)+np.exp(-.5*((x-plane+13)/7)**2)
    relief = 1.45*belly + throat*(1.65*flank-1.35*np.exp(-.5*((x-plane)/8)**2))
    radial = np.column_stack([np.sign(x-plane)*np.sin(angle), np.zeros_like(y), np.cos(angle)])
    reflect = np.array([-1, 1, 1])
    def paired(amount):
        raw = radial*amount[:, None]/1000
        field = np.zeros_like(rest)
        field[a] = (raw[a]+raw[b]*reflect)/2
        field[a[(neck[a] == 0) | (neck[b] == 0)]] = 0
        field[b] = field[a]*reflect
        center = np.asarray(sym['centerIndices'])
        field[center, 2] = raw[center, 2]
        field[np.linalg.norm(field, axis=1)<1e-7] = 0
        return field

    neutral = (rest+paired(relief)).astype('<f4')
    delta = neutral-rest
    updated = (bind+delta).astype('<f4')
    full_turn = paired(5.0*belly)
    moving = np.flatnonzero(np.any(full_turn[a], axis=1))
    # Native IDs with a positive-X displacement in micrometres. The runtime
    # reflects the same vector for the other side before posing the mesh.
    pairs = [[int(a[k]), int(b[k]), *np.round(full_turn[a[k], [0, 2]]*1e6, 1).tolist()]
             for k in moving]
    assert (x[a[moving]]>plane).all() and not np.any(full_turn[locked])
    assert not np.any(delta[locked]) and np.max(abs(updated-bind-delta))<1e-8
    assert np.max(abs(delta[a]-delta[b]*reflect))<2e-8
    native_name, bind_name = fit['verticesFile'], fit['displacementFile']
    neutral.tofile(out/native_name)
    updated.tofile(out/bind_name)
    native_sha, bind_sha = sha(out/native_name), sha(out/bind_name)
    sym.update(version=35, modelRevision=REVISION, restGeometrySha256=native_sha,
               sternocleidomastoidPairs=pairs)
    symmetry_name = 'face-animation-symmetry-sternocleidomastoid.json'
    write(out/symmetry_name, sym)
    report_name = 'sternocleidomastoid.json'
    audit_name = 'browser-export-audit-sternocleidomastoid.json'
    fit.update(modelRevision=REVISION, faceSymmetryFile=symmetry_name, comparisonFile=report_name,
               browserValidationFile=audit_name, fitMethod='Paired local sculpt and yaw-driven corrective on the v34 fitted neck.',
               accuracy='Muscle landmarks are surface approximations on the fitted bust.')
    fit['preservedRefinements'].update(baselineModelRevision=baseline, baselineReport='perioral-shading.json')
    fit['geometryMeasurementProvenance'].update(baselineModelRevision=baseline, currentReport=report_name)
    fit['headRefinement'].update(version=35, modelRevision=REVISION, geometrySha256=native_sha,
        bindSha256=bind_sha, faceSymmetrySha256=sha(out/symmetry_name), geometryReport=report_name, browserReport=audit_name)
    write(out/'fitted.json', fit)
    write(out/report_name, dict(revision=REVISION, baseline=baseline, nativeSha256=native_sha,
        bindSha256=bind_sha, changedNeutralControls=int(np.any(delta, axis=1).sum()),
        maximumNeutralMoveMm=float(np.linalg.norm(delta, axis=1).max()*1000), turnPairs=len(pairs),
        maximumActiveTurnReliefMm=float(np.linalg.norm(full_turn, axis=1).max()*1000)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=WORK/'candidate')
    build(parser.parse_args().out)

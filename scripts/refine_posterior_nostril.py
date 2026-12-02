"""Shorten the face-facing end of both nostrils on the frozen neutral head."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse import load_npz
from scipy.spatial import cKDTree

from audit_face_details_v18 import focused_contacts, mesh
from audit_face_surface_v13 import continuous_triangle_area
from raster_backend import RasterBackend
from refine_profile_nostril_v21 import APERTURE, ROOT, SUB, digest, smoothstep

BASE = ROOT/'scripts/data/posterior-nostril/baseline-v22'


def unit_normals(points):
    normal = np.cross(points[:, 1]-points[:, 0], points[:, 2]-points[:, 0])
    return normal / np.linalg.norm(normal, axis=1)[:, None].clip(min=1e-18)


def shorten(base, ap, triangles):
    mm = base*1000
    plane = 1000*ap['plane_x_m']
    lateral = abs(mm[:, 0]-plane)
    y, z = mm[:, 1:].T
    pair = ap['native_pair']
    distances = ap['rim_distance_m']
    weight = np.zeros(len(base))
    weight[:len(distances)] = smoothstep((8-1000*distances)/3)
    weight *= smoothstep((lateral-1)/3.5)*smoothstep((15-lateral)/4)
    weight *= smoothstep((y-247.5)/5)*smoothstep((265-y)/5)
    weight *= smoothstep((z-116)/7)*smoothstep((136-z)/9)
    weight[ap['protected_native']] = 0
    target = 2.8*np.minimum(weight, weight[pair])

    # Move the posterior wall and rim together. Limit the gradient across
    # physically adjacent thin walls, then soften it over a one-mm Gaussian scale.
    tree = cKDTree(mm)
    limited = target.copy()
    for i in np.flatnonzero(target):
        nearby = tree.query_ball_point(mm[i], 4)
        separation = np.linalg.norm(mm[nearby]-mm[i], axis=1)
        limited[i] = np.min(target[nearby]+.7*separation)
    shift = limited.copy()
    for i in np.flatnonzero(limited):
        nearby = tree.query_ball_point(mm[i], 3)
        separation = np.linalg.norm(mm[nearby]-mm[i], axis=1)
        mean = np.average(limited[nearby], weights=np.exp(-.5*separation**2))
        shift[i] = min(limited[i], mean)
    shift = .0005*(shift+shift[pair])
    delta = np.column_stack((-.23*shift*np.sign(mm[:, 0]-plane)*smoothstep((lateral-4)/3.5),
                             -.22*shift*np.tanh((y-255.4)/2), shift))
    # Preserve the orientation of skinny native floor triangles by interpolating
    # the middle control's motion along the longest edge, using the archived pair.
    turn = (unit_normals(base[triangles])*unit_normals((base+delta)[triangles])).sum(axis=1)
    for face in triangles[turn < .55]:
        if mm[face[0], 0] <= plane:
            continue
        longest = np.argmax(np.linalg.norm(mm[face]-mm[np.roll(face, -1)], axis=1))
        a, b, c = np.roll(face, -longest)
        ab = mm[b]-mm[a]
        t = np.clip(np.dot(mm[c]-mm[a], ab)/np.dot(ab, ab), 0, 1)
        delta[c] = (1-t)*delta[a]+t*delta[b]
        delta[pair[c]] = delta[c]*[-1, 1, 1]
    assert not delta[ap['protected_native']].any()
    return (base+delta).astype('<f4')


def visible(surface, triangles, inside, camera, raster):
    scale = 16*camera['scale']
    q = (surface-[0, .257, .131]) @ np.asarray(camera['R']).T
    _, hit, bary = raster.hits(np.c_[350+scale*q[:, 0], 350-scale*q[:, 1], q[:, 2]], triangles, 700)
    mask = hit >= 0
    cup = np.zeros_like(mask)
    cup[mask] = (inside[triangles[hit[mask]]]*bary[mask]).sum(axis=1) >= .5
    return mask, cup, 1000/scale


def build(out):
    out.mkdir(parents=True, exist_ok=True)
    fit = json.loads((BASE/'fitted.json').read_bytes())
    native, bind = BASE/fit['verticesFile'], BASE/fit['displacementFile']
    assert digest(native) == fit['headRefinement']['geometrySha256']
    assert digest(bind) == fit['headRefinement']['bindSha256']
    base, old_bind = mesh(native), mesh(bind)
    ap = np.load(APERTURE)
    new = shorten(base, ap, np.load(SUB/'topology_l0.npz')['triangles'])
    delta = new.astype(float)-base
    updated_bind = (old_bind+delta).astype('<f4')
    symmetry_error = float(np.abs(delta-delta[ap['native_pair']]*[-1,1,1]).max()*1000)
    bind_error = float(np.abs((updated_bind-old_bind)-delta).max()*1000)
    assert np.isfinite(new).all() and symmetry_error < 1e-5 and bind_error < 1e-5
    levels = {}
    for level in range(3):
        stencil = load_npz(SUB/f'stencil_l{level}.npz')
        tri = np.load(SUB/f'topology_l{level}.npz')['triangles']
        a, b = stencil@base, stencil@new.astype(float)
        touched = np.any(np.any(a!=b, axis=1)[tri], axis=1)
        contacts = [focused_contacts(v, tri, touched, out/f'contacts-{name}-{level}.json')
                    for name, v in [('old',a), ('new',b)]]
        affected = tri[touched]
        normal_dot = float((unit_normals(a[affected])*unit_normals(b[affected])).sum(axis=1).min())
        area = continuous_triangle_area(a,b,affected)
        assert contacts[0] == contacts[1] and normal_dot > 0 and area['minimum_area_m2'].min()>5e-13
        levels[level] = {'affectedFaces':int(touched.sum()), 'newContactPairs':0, 'minimumNormalDot':normal_dot,
                         'minimumContinuousAreaRatio':float(area['minimum_area_ratio'].min())}
    protected = ap['protected_surface_l2']
    assert np.array_equal(a[protected], b[protected])
    marker = np.zeros(len(base))
    marker[ap['inside_native']] = 1
    inside, raster = stencil@marker, RasterBackend()
    views = {}
    for idx in (0,1,2,4,5):
        cam = fit['cameras'][idx]
        before, old, pitch = visible(a,tri,inside,cam,raster)
        after, current, _ = visible(b,tri,inside,cam,raster)
        assert np.array_equal(before, after)
        result = {'outerSilhouetteChangedPixels':0, 'visibleVestibuleMm2':[old.sum()*pitch**2,current.sum()*pitch**2]}
        if idx in (2,4):
            # Positive image-column direction is towards the cheek on the left profile.
            if idx == 4:
                old, current = old[:, ::-1], current[:, ::-1]
            x0, x1 = np.where(old)[1], np.where(current)[1]
            middle = (x0.min()+x0.max())//2
            result['posteriorEndpointAdvanceMm'] = float((x0.max()-x1.max())*pitch)
            result['rearHalfVisibleMm2'] = [mask[:, middle:].sum()*pitch**2 for mask in [old,current]]
            assert result['posteriorEndpointAdvanceMm']>1 and current[:, middle:].sum()<.65*old[:, middle:].sum()
        views[cam['name']] = result
    new.tofile(out/native.name)
    updated_bind.tofile(out/bind.name)
    report = {'baselineRevision':fit['modelRevision'], 'baselineNativeSha256':digest(native),
              'baselineBindSha256':digest(bind), 'nativeSha256':digest(out/native.name),
              'bindSha256':digest(out/bind.name), 'apertureSupportSha256':digest(APERTURE),
              'changedControls':int(np.any(delta,axis=1).sum()), 'maxDisplacementMm':float(np.linalg.norm(delta,axis=1).max()*1000),
              'maxMirroredDeltaErrorMm':symmetry_error, 'maxBindDeltaErrorMm':bind_error, 'levels':levels, 'views':views,
              'measurement':'Full-mesh S2 first hits on the fixed cameras. Cup membership uses interpolated native vestibular labels. Rear-half area uses the baseline midpoint for both meshes.'}
    (out/'posterior-nostril.json').write_bytes((json.dumps(report,indent=2)+'\n').encode())
    print(json.dumps(views,indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT/'.work/posterior-nostril/reproduced')
    build(parser.parse_args().out)

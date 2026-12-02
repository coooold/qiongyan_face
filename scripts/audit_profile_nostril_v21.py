"""Check local shape, full-head visibility and pixel locality of the profile repair."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.sparse import load_npz

from audit_face_details_v18 import focused_contacts, mesh
from audit_face_surface_v13 import continuous_triangle_area
from refine_profile_nostril_v21 import APERTURE, ASSETS, BASE, ROOT, SUB, SKIN, digest
from raster_backend import RasterBackend


def visible_nose(surface, triangles, inside, camera, backend):
    # Zoom the original camera about the nostrils without clipping the mesh.
    rot = np.asarray(camera['R'])
    centered = (surface - [0, .257, .131]) @ rot.T
    scale = camera['scale'] * 10
    projected = np.c_[300 + centered[:, 0]*scale, 300 - centered[:, 1]*scale, centered[:, 2]]
    _, hit, weights = backend.hits(projected, triangles, 600)
    valid = hit >= 0
    cup = (inside[triangles[hit[valid]]]*weights[valid]).sum(axis=1) >= .5
    return valid, float(cup.sum()*(1000/scale)**2)


def audit(folder, out):
    out.mkdir(parents=True, exist_ok=True)
    report = json.loads((folder/'profile-nostril-v21.json').read_bytes())
    for name, expected in report['candidateSha256'].items():
        assert digest(folder/name) == expected
    base, new = [mesh(p/'fitted-vertices.bin') for p in [BASE, folder]]
    delta = new-base
    ap = np.load(APERTURE)
    pair = ap['native_pair']
    assert np.isfinite(new).all() and not delta[ap['mask']==0].any()
    assert not delta[ap['protected_native']].any() and not delta[:, 2].any()
    difference = mesh(folder/'fitted-displacement.bin')-mesh(BASE/'fitted-displacement.bin')
    bind_error = float(abs(difference-delta).max()*1000)
    symmetry_error = float(abs(delta-delta[pair]*[-1,1,1]).max()*1000)
    assert bind_error < 1e-5 and symmetry_error < 1e-5
    levels = {}
    for level in range(3):
        stencil = load_npz(SUB/f'stencil_l{level}.npz')
        top = np.load(SUB/f'topology_l{level}.npz')
        triangles = top['triangles']
        old_s, new_s = stencil@base, stencil@new
        touched = np.any(np.any(old_s!=new_s, axis=1)[triangles], axis=1)
        contacts = [focused_contacts(v, triangles, touched, out/f'{name}-contacts-{level}.json')
                    for v, name in [(old_s,'baseline'), (new_s,'candidate')]]
        assert contacts[0] == contacts[1]
        tri = triangles[touched]
        path = continuous_triangle_area(old_s, new_s, tri)
        normals = [np.cross(v[tri[:,1]]-v[tri[:,0]], v[tri[:,2]]-v[tri[:,0]]) for v in [old_s,new_s]]
        assert np.all((normals[0]*normals[1]).sum(axis=1) > 0) and path['minimum_area_m2'].min() > 5e-13
        levels[level] = {'affectedFaces': int(touched.sum()), 'newContactPairs': 0,
                         'minimumContinuousAreaRatio': float(path['minimum_area_ratio'].min())}
    assert np.array_equal(old_s[ap['protected_surface_l2']], new_s[ap['protected_surface_l2']])
    fit = json.loads((BASE/'fitted.json').read_bytes())
    mask = np.asarray(Image.open(folder/'changed-texels.png'), dtype=bool)
    before, after = [np.asarray(Image.open(p).convert('RGB')) for p in [ASSETS/fit['textureFile'],folder/SKIN]]
    assert np.array_equal(np.any(before!=after, axis=2), mask)
    marker = np.zeros(len(base))
    marker[ap['inside_native']] = 1
    inside = stencil@marker
    backend = RasterBackend()
    views = {}
    for idx in (0,1,2,4,5):
        cam = fit['cameras'][idx]
        old_mask, old_area = visible_nose(old_s, triangles, inside, cam, backend)
        new_mask, new_area = visible_nose(new_s, triangles, inside, cam, backend)
        edge_change = int((old_mask!=new_mask).sum())
        assert edge_change == 0
        views[cam['name']] = {'silhouetteChangedPixels': edge_change,
                              'visibleLabelledCupMm2BeforeAfter': [old_area,new_area]}
    result = {'candidateSha256': report['candidateSha256'], 'levels': levels, 'fixedCameraNoseViews': views,
              'maxBindDeltaErrorMm': bind_error, 'maxMirroredDeltaErrorMm': symmetry_error,
              'protectedNativeAndS2Exact': True, 'changedTexelMaskExact': True,
              'rejectedTrial': 'Unconstrained posterior rim target gave 12 new native intersection pairs. Limited displacements against adjacent thin walls before acceptance.'}
    (out/'profile-nostril-audit.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate', type=Path, default=ROOT/'.work/profile-nostril-v21')
    parser.add_argument('--out', type=Path, default=ROOT/'.work/profile-nostril-v21/audit')
    args = parser.parse_args()
    audit(args.candidate, args.out)

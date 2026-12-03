"""Bake neck colour and relightable skin detail on the fitted S2 UV surface."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates
from scipy.sparse import load_npz
from scipy.spatial import cKDTree

from audit_texture_repairs_v16 import polygon_mask
from raster_backend import RasterBackend

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / 'dist/assets'
SUB = ROOT / '.work/refine-v2/subdivision'
SOURCE = ASSETS / 'skin-neck-chest.png'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ramp(x):
    t = np.clip(x, 0, 1)
    return t*t*(3-2*t)


def cheek(p):
    x, y, z = p.T
    return (abs(x) > .030) & (abs(x) < .051) & (y > .245) & (y < .276) & (z > .085)


def bake(out):
    out.mkdir(parents=True, exist_ok=True)
    base = np.array(Image.open(SOURCE).convert('RGB'))
    top = np.load(SUB/'topology_l2.npz')
    triangles, uv = top['render_triangles'], top['render_uv']
    faces = top['render_to_vertex'][triangles]
    native = ASSETS/'fitted-vertices.bin'
    vertices = load_npz(SUB/'stencil_l2.npz') @ np.fromfile(native, '<f4').reshape(-1, 3)
    skin = top['render_triangle_material'] == 0
    fixed = np.load(ROOT/'scripts/data/v9/validation/fixed-surface-sets-v9.npz')
    protected = np.unique(np.concatenate([fixed[k] for k in (
        'ear_surface_l2', 'lip_surface_l2', 'oral_surface_l2', 'eyelid_surface_l2', 'nose_surface_l2')]))
    canonical = uv.copy()
    canonical[:, 0] = np.maximum(uv[:, 0], 1-uv[:, 0])
    root = json.loads((ASSETS/'scalp-appearance-v16.json').read_bytes())['pinna_root_uv']
    pinna = polygon_mask(canonical, np.array(root))
    ear = skin & (abs(vertices[faces, 0]).min(axis=1) > .045) & pinna[triangles].any(axis=1)
    protected = np.union1d(protected, faces[ear].ravel())
    guard = ramp(cKDTree(vertices[protected]).query(vertices)[0]/.006)
    normal = np.zeros_like(vertices)
    corners = vertices[faces[skin]]
    area_normal = np.cross(corners[:, 1]-corners[:, 0], corners[:, 2]-corners[:, 0])
    for indices in faces[skin].T:
        np.add.at(normal, indices, area_normal)
    weights = abs(normal / np.linalg.norm(normal, axis=1, keepdims=True).clip(1e-20))**4
    weights *= guard[:, None]/weights.sum(axis=1, keepdims=True).clip(1e-20)
    allowed = skin & ~np.isin(faces, protected).any(axis=1)
    raster = RasterBackend()

    def surface(size):
        # Interpolate the anatomical clearance with the same UV barycentrics.
        mask = raster.uv_mask(uv, triangles[skin & ~allowed], size)
        p, a, valid = raster.uv_surface(vertices, weights,
                                        faces[allowed], uv, triangles[allowed], size)
        return p, a, valid & ~mask

    size = len(base)
    p, projection, valid = surface(size)
    guard_uv = projection.sum(axis=2).clip(0, 1)
    cheeks = cheek(p.reshape(-1, 3)).reshape(valid.shape) & valid
    tone = np.median(base[cheeks], axis=0)
    # Choose a square entirely inside one measured malar surface and transfer
    # its band-pass texture, without its baked lighting or recognizable anatomy.
    clearance = distance_transform_edt(cheeks)
    cy, cx = np.unravel_index(clearance.argmax(), cheeks.shape)
    radius = int(clearance[cy, cx] / np.sqrt(2)) - 1
    patch = base[cy-radius:cy+radius, cx-radius:cx+radius].mean(axis=2).astype('f4')
    residual = patch - gaussian_filter(patch, 11)
    residual = np.clip(residual / max(.35, residual.std()), -3, 3)
    del clearance
    rng = np.random.default_rng(3619)
    lattice = rng.normal(size=(64, 64, 64)).astype('f4')

    def noise(points, spacing):
        return map_coordinates(lattice, points.T/spacing, order=1, mode='grid-wrap')

    atlas = base.copy()
    core = valid & (p[:, :, 1] < .188) & (guard_uv > .99)
    neck_tone = np.median(base[core], axis=0)
    for start in range(0, size, 128):
        rows = slice(start, start+128)
        points = p[rows][valid[rows]]
        x, y, z = points.T
        w = ramp((.232-y)/.041)*guard_uv[rows][valid[rows]]
        src = base[rows][valid[rows]].astype('f4')
        # Sample in anatomical coordinates so the two sides of a UV seam agree.
        detail = np.zeros_like(x)
        for axis, coords in enumerate([(y, z), (z, x), (x, y)]):
            sample = map_coordinates(residual, [coords[0]*7300+axis*65, coords[1]*7300],
                                     order=1, mode='reflect')
            detail += projection[rows, :, axis][valid[rows]] * sample
        pigment = noise(points, .0017)
        # Preserve the photographed neck gradients with reduced baked contrast.
        target = tone + .55*(src-neck_tone) + detail[:, None]*1.45
        target += pigment[:, None]*[1.4, 1.0, .95]
        atlas[rows][valid[rows]] = np.rint(src + w[:, None]*(target-src)).clip(0, 255)
    changed = np.any(atlas != base, axis=2)
    assert changed.any() and not (changed & (~valid | (p[:, :, 1] >= .232))).any()
    # Mipmap footprints cross the rear-neck chart cut. Extend the colour
    # delta into its empty gutter without touching any other chart's texels.
    occupied = raster.uv_mask(uv, triangles, size)
    distance, nearest = distance_transform_edt(~valid, return_indices=True)
    gutter = ~occupied & (distance <= 16) & changed[tuple(nearest)]
    source = tuple(nearest[:, gutter])
    delta = atlas[source].astype('i2') - base[source]
    atlas[gutter] = (base[gutter].astype('i2')+delta).clip(0, 255)
    changed = np.any(atlas != base, axis=2)
    assert not (changed & ~(valid | gutter)).any()
    Image.fromarray(changed).save(out/'changed-texels.png')
    Image.fromarray(atlas).save(out/'skin-fair-neck.png')
    info = dict(cheekMedianRGB=tone.tolist(), neckMedianBefore=neck_tone.tolist(),
                neckMedianAfter=np.median(atlas[core], axis=0).tolist(),
                changedTexels=int(changed.sum()), changedGutterTexels=int((changed & gutter).sum()),
                cheekDonorCenterXY=[int(cx), int(cy)],
                cheekDonorSidePixels=radius*2)
    del atlas, changed, core, base, p, valid, guard_uv, projection, cheeks, distance, nearest

    # Sample a pore-height field in metres onto the same posed-neutral charts.
    # Its slopes and the regional oil response are linear data for glTF PBR.
    size = 2048
    p, projection, valid = surface(size)
    a = projection.sum(axis=2).clip(0, 1)
    points = p[valid]
    x, y, z = points.T
    pores = noise(points, .00047)
    tissue = noise(points, .00125)
    height = np.zeros(valid.shape, 'f4')
    height[valid] = (.000015*tissue - .000044*np.maximum(pores-.25, 0)**1.4)*a[valid]
    normals = np.empty((*valid.shape, 3), 'uint8')
    normals[:] = [128, 128, 255]
    # Central differences in the +U and +V directions. Suppress derivatives
    # across seams or highly compressed charts to avoid isolated bright pixels.
    interior = valid[1:-1, 1:-1].copy()
    slopes = []
    for lo, hi in [(np.s_[1:-1, :-2], np.s_[1:-1, 2:]), (np.s_[2:, 1:-1], np.s_[:-2, 1:-1])]:
        distance = np.linalg.norm(p[hi]-p[lo], axis=2)
        interior &= valid[lo] & valid[hi] & (distance < .003) & (distance > .000015)
        slopes.append(np.clip((height[lo]-height[hi])/distance.clip(1e-6), -.32, .32))
    n = np.stack([*slopes, np.ones_like(slopes[0])], axis=2)
    n /= np.linalg.norm(n, axis=2)[:, :, None]
    normals[1:-1, 1:-1][interior] = np.rint(127.5*(n[interior]+1))
    Image.fromarray(normals).save(out/'skin-micro-normal.png')
    forehead = ramp((y-.285)/.035)*ramp((.385-y)/.045)*ramp((z-.078)/.030)
    cheek_oil = np.exp(-((y-.269)/.042)**2)*ramp((z-.061)/.035)
    roughness = np.full(valid.shape, 225, dtype='uint8')
    roughness[valid] = np.rint(225 + a[valid]*(22*ramp((.24-y)/.046)
        - 43*forehead - 22*cheek_oil + 8*tissue + 9*pores)).clip(155, 255)
    Image.fromarray(roughness).save(out/'skin-roughness.png')
    info.update(asset='skin-fair-neck.png', assetSha256=digest(out/'skin-fair-neck.png'),
                baselineTextureAsset=SOURCE.name, baselineTextureSha256=digest(SOURCE),
                mappingGeometrySha256=digest(native), changedMaskSha256=digest(out/'changed-texels.png'),
                normalFile='skin-micro-normal.png', roughnessFile='skin-roughness.png',
                normalSha256=digest(out/'skin-micro-normal.png'), roughnessSha256=digest(out/'skin-roughness.png'))
    (out/'skin-material.json').write_text(json.dumps(info, indent=2)+'\n', encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT/'.work/skin-material/bake')
    bake(parser.parse_args().out)

"""Fit the exposed neck outline and blend photo colour on visible neck/chest skin."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt, map_coordinates
from scipy.optimize import lsq_linear
from scipy.sparse import load_npz

from raster_backend import RasterBackend
from refine_front_jaw_v19 import ASSETS, ROOT, SUB, sha

BASE = ROOT / 'scripts/data/v25/baseline-v24'
PHOTO = ASSETS / 'reference.png'
DATA = ROOT / 'scripts/data/neck-chest'
REV = '2026-12-03-neck-chest-v26'
# Only skin-to-background rows. Shoulder straps and the bottom crop are excluded.
ROWS = [(386, 448), (398, 444), (392, 474), (386, 448)]


def read(p):
    return json.loads(p.read_bytes())


def write(p, value):
    p.write_bytes((json.dumps(value, indent=2, ensure_ascii=False) + '\n').encode())


def project(v, c):
    q = v @ np.array(c['R']).T
    q[:, :2] = q[:, :2] * [c['scale'], -c['scale']] + [c['tx'], c['ty']]
    return q


def ramp(x):
    t = np.clip(x, 0, 1)
    return t*t*(3-2*t)


def images():
    sheet = Image.open(PHOTO).convert('RGB')
    return [np.asarray(sheet.crop((x, y, x+512, y+512)))
            for x, y in [(0, 0), (512, 0), (1024, 0), (0, 512)]]


def fields(v, plane, pair):
    x, y, z = v.T
    support = ramp((.190-y)/.017)*ramp((y-.063)/.038)
    fields = []
    for h in [.115, .14, .16, .18]:
        weight = support*np.exp(-.5*((y-h)/.013)**2)*.001
        for axis, factor in [(0, np.tanh((x-plane)/.035)),
                             (2, ramp((z+.02)/.065)), (2, 1-ramp((z+.02)/.065))]:
            d = np.zeros_like(v)
            d[:, axis] = weight*factor
            assert (pair[weight>0]>=0).all()
            fields.append((d+d[pair]*[-1, 1, 1])/2)
    return np.stack(fields, axis=-1)


def measure(surface, edges, cameras, photos, stride, offset, basis=None):
    residuals, jac, metrics = [], [], {}
    for c, im, (start, end) in zip(cameras, photos, ROWS):
        q = project(surface, c)
        edges_view = edges[(q[edges, 1].max(1)>=start) & (q[edges, 1].min(1)<=end)]
        lower, upper = q[edges_view, 1].min(1), q[edges_view, 1].max(1)
        mask = im.min(2)<232
        view = []
        if basis is not None:
            dq = np.einsum('ij,vjk->vik', np.asarray(c['R'])[:2], basis)
            dq *= np.array([c['scale'], -c['scale']])[None, :, None]
        for y in range(start+offset, end+1, stride):
            a, b = edges_view[(lower<=y)&(upper>y)].T
            slope = (q[b, 0]-q[a, 0])/(q[b, 1]-q[a, 1])
            t = (y-q[a, 1])/(q[b, 1]-q[a, 1])
            xs = q[a, 0]+(y-q[a, 1])*slope
            k = [xs.argmin(), xs.argmax()]
            target = np.flatnonzero(mask[y])[[0,-1]]
            view.extend(xs[k]-target)
            if basis is not None:
                d = dq[a[k]]*(1-t[k,None,None])+dq[b[k]]*t[k,None,None]
                jac.extend(d[:,0]-slope[k,None]*d[:,1])
        metrics[c['name']] = float(np.sqrt(np.mean(np.square(view))))
        residuals.extend(view)
    return np.array(residuals), np.array(jac), metrics


def fit_geometry(v, basis, cameras, photos):
    s = load_npz(SUB/'stencil_l1.npz')
    tri = np.load(SUB/'topology_l1.npz')['triangles']
    edges = np.vstack([tri[:, [0,1]], tri[:, [1,2]], tri[:, [2,0]]])
    # All three sides of every face participate in the exterior min/max.
    vertices = s@v
    b = (s@basis.reshape(len(v), -1)).reshape(len(vertices), 3, -1)
    coeff = np.zeros(b.shape[-1])
    for _ in range(6):
        err, jac, _ = measure(vertices+b@coeff, edges, cameras, photos, 4, 0, b)
        reg = np.eye(len(coeff))*1.6
        step = lsq_linear(np.vstack([jac,reg]), np.r_[-err,-reg@coeff],
                          bounds=(-9.01-coeff,9.01-coeff)).x
        coeff += .75*step
    return basis@coeff


def bake(v, source, top, cameras, photos, rb, out):
    atlas = np.asarray(Image.open(source).convert('RGB'))
    size = len(atlas)
    tris, uv = top['render_triangles'], top['render_uv']
    faces = top['render_to_vertex'][tris]
    skin = top['render_triangle_material']==0
    domain = skin & (v[faces,1].max(1)<.193) & (v[faces,1].min(1)>.067)
    allowed = rb.uv_mask(uv,tris[domain],size) & ~rb.uv_mask(uv,tris[skin & ~domain],size)
    normals = np.zeros_like(v)
    a,b,c = v[faces].transpose(1,0,2)
    fn = np.cross(b-a,c-a)
    for idx in faces.T:
        np.add.at(normals,idx,fn)
    normals /= np.linalg.norm(normals,axis=1)[:,None].clip(1e-12)
    pos, norm, valid = rb.uv_surface(v,normals,faces[domain],uv,tris[domain],size)
    rows, cols = np.where(allowed & valid)
    points, ns = pos[rows,cols], norm[rows,cols]
    del pos,norm
    # Inner photo boundaries follow exposed skin above clothing. Distance to the
    # foreground silhouette additionally rejects background and antialiased rims.
    polys = [[(145,379),(390,379),(408,442),(386,483),(159,483),(142,442)],
             [(184,399),(348,391),(379,443),(335,481),(178,481),(175,437)],
             [(178,389),(345,386),(365,438),(280,456),(207,473),(189,457)],
             [(195,376),(356,376),(393,445),(390,487),(156,487),(151,447)]]
    sums = np.zeros_like(points)
    weights = np.zeros(len(points))
    for cam, photo, poly in zip(cameras,photos,polys):
        mask = Image.new('1',(512,512))
        ImageDraw.Draw(mask).polygon(poly,fill=1)
        clearance = distance_transform_edt(np.asarray(mask) & (photo.min(2)<232))
        q = project(points,cam)
        xy = q[:,[1,0]].T
        depth = rb.depth(project(v,cam),faces)
        distance = map_coordinates(clearance,xy,order=1)
        dz = np.abs(map_coordinates(depth,xy,order=1)-q[:,2])
        front = ns@np.asarray(cam['R'])[2]
        w = ramp((front-.25)/.55)*ramp((distance-3)/10)*ramp((.0015-dz)/.001)
        sample = np.stack([map_coordinates(ch.astype('f4'),xy,order=1) for ch in photo.transpose(2,0,1)],axis=1)
        sums += w[:,None]*sample
        weights += w
    base = atlas[rows,cols].astype(float)
    residual = np.clip(sums/weights[:,None].clip(1e-7)-base,-22,22)
    blend = .45*np.minimum(weights,1)*ramp((.188-points[:,1])/.018)*ramp((points[:,1]-.08)/.022)
    after = atlas.copy()
    after[rows,cols] = np.rint(base+residual*blend[:,None]).clip(0,255)
    changed = np.any(after!=atlas,axis=2)
    assert changed.any() and not (changed & ~allowed).any()
    Image.fromarray(after).save(out/'skin-neck-chest.png')
    Image.fromarray(changed).save(out/'changed-texels.png')
    return int(changed.sum())


def main(out):
    out.mkdir(parents=True,exist_ok=True)
    fit = read(BASE/'fitted.json')
    release = read(ROOT/'scripts/data/v24/release-v24.json')['sha256']
    for p in [BASE/'fitted.json',BASE/fit['verticesFile'],BASE/fit['displacementFile'],PHOTO,ASSETS/fit['textureFile'],ASSETS/fit['faceSymmetryFile']]:
        import hashlib
        assert hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n') if p.suffix=='.json' else p.read_bytes()).hexdigest()==release['dist/assets/'+p.name]
    sym = read(ASSETS/fit['faceSymmetryFile'])
    pair = np.load(ROOT/'scripts/data/v10/ears/final/subdivision-mirror-l2.npz')['native_pair']
    native = np.fromfile(BASE/fit['verticesFile'],'<f4').reshape(-1,3).astype(float)
    photos, cameras = images(),fit['cameras'][:4]
    basis = fields(native,sym['planeXMetres'],pair)
    delta = fit_geometry(native,basis,cameras,photos)
    new = (native+delta).astype('<f4')
    bind = np.fromfile(BASE/fit['displacementFile'],'<f4').reshape(-1,3)
    new_bind = (bind+delta).astype('<f4')
    assert np.max(abs(new_bind.astype(float)-bind-(new-native)))<1e-8
    new.tofile(out/fit['verticesFile'])
    new_bind.tofile(out/fit['displacementFile'])
    top = np.load(SUB/'topology_l2.npz')
    s = load_npz(SUB/'stencil_l2.npz')
    faces = top['triangles']
    edges = np.vstack([faces[:, [0,1]], faces[:, [1,2]], faces[:, [2,0]]])
    metrics = [measure(s@model,edges,cameras,photos,4,2)[2] for model in (native,new)]
    assert all(metrics[1][k]<metrics[0][k] for k in metrics[0])
    changed = bake(s@new,ASSETS/fit['textureFile'],top,cameras,photos,RasterBackend(),out)
    report = dict(revision=REV,baseline=fit['modelRevision'],held_out_rows_s2_rms_px=metrics,
                  max_displacement_mm=float(np.linalg.norm(new-native,axis=1).max()*1000),
                  changed_controls=int(np.any(new!=native,axis=1).sum()),changed_texels=changed,
                  sha256={p.name:sha(p) for p in [out/fit['verticesFile'],out/fit['displacementFile'],out/'skin-neck-chest.png',out/'changed-texels.png']})
    write(out/'neck-chest.json',report)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'.work/neck-chest/candidate')
    main(parser.parse_args().out)

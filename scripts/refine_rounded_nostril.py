"""Undo only the v23 nose displacement, then sculpt the marked corner and round the underside aperture."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter1d, map_coordinates
from scipy.sparse import load_npz
from scipy.spatial import cKDTree

from audit_face_details_v18 import focused_contacts, mesh
from audit_face_surface_v13 import continuous_triangle_area
from refine_posterior_nostril import unit_normals, visible
from refine_profile_nostril_v21 import APERTURE, ROOT, SUB, digest, smoothstep
from raster_backend import RasterBackend

DATA = ROOT/'scripts/data/rounded-nostril'
BASE = DATA/'baseline-v27'
OLD_NOSE = ROOT/'scripts/data/posterior-nostril/baseline-v22'
SHORTENED = ROOT/'scripts/data/v24/baseline-v23'


def read(path):
    return json.loads(path.read_bytes())


def rollback(name):
    prior, shortened, current = [mesh(d/name) for d in (OLD_NOSE, SHORTENED, BASE)]
    for directory, release in ((OLD_NOSE, ROOT/'scripts/data/v22/release-v22.json'),
                               (SHORTENED, ROOT/'scripts/data/posterior-nostril/release-v23.json')):
        key = (directory/name).relative_to(ROOT).as_posix() if directory == OLD_NOSE else 'dist/assets/'+name
        assert digest(directory/name) == read(release)['sha256'][key]
    fit = read(BASE/'fitted.json')
    assert fit['modelRevision'] == '2026-12-03-smooth-neck-profile-v27'
    field = 'geometrySha256' if name == fit['verticesFile'] else 'bindSha256'
    assert digest(BASE/name) == fit['headRefinement'][field]
    changed = np.any(prior != shortened, axis=1)
    assert np.array_equal(current[changed], shortened[changed])
    current[changed] = prior[changed]
    return current


def project(vertices, camera):
    q = (vertices-camera['center']) @ np.asarray(camera['rotation']).T
    tx, ty = camera['translation']
    return np.c_[tx+q[:,0]*camera['scale'], ty-q[:,1]*camera['scale'], q[:,2]]


def narrow(base, ap, camera, mask):
    plane = ap['plane_x_m']
    reflected = base.copy()
    reflected[:, 0] = plane-abs(base[:, 0]-plane)
    xy = project(reflected, camera)[:, :2]
    inset = map_coordinates(distance_transform_edt(mask), xy[:, ::-1].T, order=1, mode='constant')
    distances = 1000*ap['rim_distance_m']
    weight = np.zeros(len(base))
    weight[:len(distances)] = smoothstep((5.5-distances)/3)
    weight[ap['protected_native']] = 0
    weight *= smoothstep((1000*abs(base[:,0]-plane)-1.7)/2)
    weight *= smoothstep((inset-8.8)/8)

    # The mid-height rises towards the small corner of the opening in this
    # inspection view. Only vertical displacement is applied to the mesh.
    mid_height = 328 + 3*np.clip((xy[:,0]-224)/18, 0, 1)
    offset_mm = (xy[:,1]-mid_height)*1000/camera['scale']
    target = .93*weight*2.6*np.tanh(offset_mm/2.6)*np.exp(-.5*(offset_mm/4.5)**2)
    pair = ap['native_pair']
    target = (target+target[pair])/2
    mm = base*1000
    tree = cKDTree(mm)
    limited = target.copy()
    for i in np.flatnonzero(target):
        near = tree.query_ball_point(mm[i], 5)
        distance = np.linalg.norm(mm[i]-mm[near], axis=1)
        limited[i] = np.sign(target[i])*np.min(abs(target[near])+.5*distance)
    limited = (limited+limited[pair])/2
    result = base.copy()
    dy = limited.copy()
    for i in np.flatnonzero(limited):
        near = tree.query_ball_point(mm[i], 2.4)
        distance = np.linalg.norm(mm[i]-mm[near], axis=1)
        mean = np.average(limited[near], weights=np.exp(-.5*(distance/.8)**2))
        sign = np.sign(limited[i])
        dy[i] = sign*np.clip(sign*mean, 0, abs(limited[i]))
    result[:,1] += .0005*(dy+dy[pair])
    return result.astype('<f4')


def inspection(vertices, triangles, fraction, camera, mask, raster):
    _, hit, bary = raster.hits(project(vertices,camera)+[.5,.5,0], triangles, max(mask.shape))
    hit, bary = hit[:mask.shape[0], :mask.shape[1]], bary[:mask.shape[0], :mask.shape[1]]
    visible_skin = hit >= 0
    cup = np.zeros_like(visible_skin)
    cup[visible_skin] = (fraction[triangles[hit[visible_skin]]]*bary[visible_skin]).sum(axis=1) >= .5
    return visible_skin, cup



def bottom_review(surfaces, fit, raster, out):
    from PIL import ImageDraw
    camera = read(DATA/'bottom-pose.json')
    topology = np.load(SUB/'topology_l2.npz')
    render_faces = topology['render_triangles']
    faces = topology['render_to_vertex'][render_faces]
    atlas = np.asarray(Image.open(ROOT/'dist/assets'/fit['textureFile']).convert('RGB'))
    angles = np.linspace(-np.pi,np.pi,160,endpoint=False)
    rays = np.column_stack([np.cos(angles),np.sin(angles)])
    radii = np.arange(2,30,.17)
    center = np.array(camera['polarCenterLeft'])
    mirrored = np.array([2*camera['translation'][0]-center[0],center[1]])
    preview = Image.new('RGB',(2*360,250),'white')
    scores = []
    for i,surface in enumerate(surfaces):
        projected = project(surface,camera)
        projected[:,:2] *= 4
        rgb = raster.render(projected,faces,topology['render_uv'],render_faces,
                            topology['render_triangle_material'],atlas,size=camera['width']*4)[0]
        gray = rgb.mean(axis=2)
        values = []
        for origin in (center,mirrored):
            xy = origin + rays[:,None,:]*radii[None,:,None]
            sampled = map_coordinates(gray,(xy*4).transpose(2,0,1)[::-1],order=1)
            crossings = sampled > 101
            assert np.all(crossings.any(axis=1)) and not crossings[:,0].any()
            distances = gaussian_filter1d(radii[np.argmax(crossings,axis=1)],1.6,mode='wrap')
            ring = rays*distances[:,None]
            following = np.roll(ring,-1,axis=0)
            area = .5*abs(np.sum(ring[:,0]*following[:,1]-ring[:,1]*following[:,0]))
            length = np.linalg.norm(following-ring,axis=1).sum()
            values.append(float(4*np.pi*area/length**2))
        scores.append(values)
        if i in (0,2):
            x = 0 if i==0 else 360
            crop = Image.fromarray(rgb).crop((4*42,4*64,4*222,4*175))
            preview.paste(crop.resize((360,222),Image.Resampling.LANCZOS),(x,28))
            ImageDraw.Draw(preview).text((x+12,8),'Before' if i==0 else 'After',fill='black')
    assert np.all(np.array(scores[2]) > np.maximum(scores[0],scores[1]))
    preview.save(out/'bottom-comparison.png')
    return {'poseSha256':digest(DATA/'bottom-pose.json'),'circularityV27RollbackFinal':scores,
            'measurement':'Both visible dark rims at 4x S2 in the registered underside pose. Mean RGB threshold 101 on 160 radial samples, smoothed over 1.6 samples. Circularity is 4*pi*area/perimeter^2.'}


def build(out):
    out.mkdir(parents=True, exist_ok=True)
    fit, camera = read(BASE/'fitted.json'), read(DATA/'inspection-pose.json')
    mask = np.asarray(Image.open(DATA/'marked-region.png'), dtype=bool)
    ap = np.load(APERTURE)
    rolled = rollback(fit['verticesFile'])
    rolled_bind = rollback(fit['displacementFile'])
    current = mesh(BASE/fit['verticesFile'])
    result = narrow(rolled, ap, camera, mask)
    # Native XY sculpt selected from depth-rim and skin render iterations.
    # Each stored delta is relative to the registered side-corner edit above.
    sculpt = np.load(DATA/'aperture-controls.npz')
    ids = sculpt['index']
    result[ids, :2] = result[ids, :2].astype(float) + sculpt['delta_xy_m']
    delta = result.astype(float)-rolled
    bind = (rolled_bind+delta).astype('<f4')
    assert np.isfinite(result).all() and not delta[:,2].any()
    assert not delta[ap['protected_native']].any()
    mirror_error = float(abs(delta-delta[ap['native_pair']]*[-1,1,1]).max()*1000)
    bind_error = float(abs(bind-rolled_bind-delta).max()*1000)
    assert mirror_error<1e-5 and bind_error<1e-5
    # Retain all intervening non-nasal edits, including the v24 neck transition.
    neck = np.any(current != mesh(SHORTENED/fit['verticesFile']), axis=1)
    assert np.array_equal(result[neck], current[neck])
    assert np.array_equal(bind[neck], mesh(BASE/fit['displacementFile'])[neck])

    levels = {}
    for level in range(3):
        s = load_npz(SUB/f'stencil_l{level}.npz')
        tri = np.load(SUB/f'topology_l{level}.npz')['triangles']
        old, undo, new = [s@v for v in (current,rolled,result.astype(float))]
        affected = (np.any(old!=new,axis=1) | np.any(undo!=new,axis=1))[tri].any(axis=1)
        contacts = [focused_contacts(v,tri,affected,out/f'contacts-{name}-{level}.json') for name,v in
                    [('v27',old),('rollback',undo),('final',new)]]
        assert contacts[0] == contacts[1] == contacts[2]
        faces = tri[affected]
        area = continuous_triangle_area(undo,new,faces)
        normal_dot = float((unit_normals(undo[faces])*unit_normals(new[faces])).sum(axis=1).min())
        assert area['minimum_area_m2'].min()>5e-13 and normal_dot>0
        levels[level] = {'newContactPairs':0,'minimumNormalDot':normal_dot,
                         'minimumContinuousAreaRatio':float(area['minimum_area_ratio'].min())}
    assert np.array_equal(undo[ap['protected_surface_l2']],new[ap['protected_surface_l2']])
    mark = np.zeros(len(rolled))
    mark[ap['inside_native']] = 1
    fraction, raster = s@mark, RasterBackend()
    masks = [inspection(v,tri,fraction,camera,mask,raster) for v in (old,undo,new)]
    assert all(np.array_equal(shape,masks[0][0]) for shape,_ in masks)
    undo_cup, final_cup = masks[1][1], masks[2][1]
    bounds = [[int(x.min()),int(x.max())] for x in (np.where(undo_cup)[1],np.where(final_cup)[1])]
    outside = int(((undo_cup!=final_cup)&~mask).sum())
    assert np.max(np.abs(np.diff(bounds,axis=0))) <= 4
    counts = [int((cup&mask).sum()) for _,cup in masks]
    assert counts[2] < .8*counts[1]
    views = {}
    for i in (0,1,2,4,5):
        cam = fit['cameras'][i]
        samples = [visible(v,tri,fraction,cam,raster) for v in (old,undo,new)]
        assert all(np.array_equal(shape,samples[0][0]) for shape,_,_ in samples)
        views[cam['name']] = {'outerContourChangedPixels':0,
                              'cupMm2V27RollbackFinal':[float(c.sum()*pitch**2) for _,c,pitch in samples]}
    result.tofile(out/fit['verticesFile'])
    bind.tofile(out/fit['displacementFile'])
    report = {'baselineRevision':fit['modelRevision'], 'rollbackOf':'2026-12-03-posterior-nostril-v23',
              'restoredControls':int(np.any(rolled!=current,axis=1).sum()),'interveningEarNeckChestExact':True,
              'localChangedControls':int(np.any(delta,axis=1).sum()),'maxLocalVerticalMotionMm':float(abs(delta[:,1]).max()*1000),
              'localDepthCoordinateChangeMm':0,'maxLocalWidthCoordinateChangeMm':float(abs(delta[:,0]).max()*1000),'maxLocalMirrorErrorMm':mirror_error,'bindDeltaErrorMm':bind_error,
              'nativeSha256':digest(out/fit['verticesFile']),'bindSha256':digest(out/fit['displacementFile']),
              'baselineNativeSha256':digest(BASE/fit['verticesFile']),'baselineBindSha256':digest(BASE/fit['displacementFile']),
              'inspection':{'areaPixelsV27RollbackFinal':counts,'outsideCircleChangedCupPixels':outside,
                            'horizontalExtentPixelsRollbackFinal':bounds,'poseSha256':digest(DATA/'inspection-pose.json'),
                            'maskSha256':digest(DATA/'marked-region.png'),
                            'measurement':'First-hit S2 labelled vestibular surface in the registered user view; area counted inside the filled red outline.'},
              'bottom':bottom_review((old,undo,new),fit,raster,out),'views':views,'levels':levels}
    (out/'rounded-nostril.json').write_bytes((json.dumps(report,indent=2)+'\n').encode())
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'.work/alar-corner/accepted')
    build(parser.parse_args().out)

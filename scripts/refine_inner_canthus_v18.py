#!/usr/bin/env python3
"""Diagnose and locally refine the medial canthus of the accepted v17 head.

All evidence uses the actual native mesh and its existing subdivision surface.
Candidate outputs stay separate from deployable assets until joint review.
"""
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse import load_npz
from scipy.spatial import cKDTree
from PIL import Image, ImageDraw

from raster_backend import RasterBackend
from diagnose_ears_v8 import camera, normals, render as render_clay

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'scripts/data/v18/baseline-v17'
WORK = ROOT / '.work/v18/canthus'
SUB = ROOT / '.work/refine-v2/subdivision'
PLANE = -0.0003175994788762182


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def project(v, c):
    q = v @ np.asarray(c['R']).T
    return np.c_[q[:, 0] * c['scale'] + c['tx'],
                 -q[:, 1] * c['scale'] + c['ty'], q[:, 2]]


def crop_camera(c, box):
    x0, y0, x1, y1 = box
    scale = 512. / (x1 - x0)
    return {**c, 'scale': c['scale'] * scale,
            'tx': (c['tx'] - x0) * scale,
            'ty': (c['ty'] - y0) * scale}


def contact_sheet(rows, titles, dest, width=512):
    height = width + 30
    sheet = Image.new('RGB', (width * len(titles), height * len(rows)), '#eeeae6')
    d = ImageDraw.Draw(sheet)
    for row, (label, images) in enumerate(rows):
        for col, (title, im) in enumerate(zip(titles, images)):
            d.text((col * width + 8, row * height + 8), label + ' | ' + title, fill='#252a30')
            im = im.resize((width, width), Image.Resampling.LANCZOS)
            sheet.paste(im, (col * width, row * height + 30))
    sheet.save(dest, quality=95)


def load_assets():
    native = np.fromfile(BASE / 'fitted-vertices.bin', '<f4').reshape(-1, 3).astype(float)
    bind = np.fromfile(BASE / 'fitted-displacement.bin', '<f4').reshape(-1, 3).astype(float)
    model = dict(np.load(ROOT / '.work/refine-v10/gnm_web_arrays.npz'))
    fit = json.loads((BASE / 'fitted.json').read_text())
    return native, bind, model, fit


def c2(t):
    t = np.clip(t, 0, 1)
    return t*t*t*(10+t*(-15+6*t))


def candidate(out, strength=0.32, iterations=16, limit_mm=0.36):
    """Bounded fairing of actual medial mucosa, with the dry rim held fixed."""
    out.mkdir(parents=True, exist_ok=True)
    native, bind, model, fit = load_assets()
    q = model['quads'].astype(int)
    edges = np.concatenate([q[:,[0,1]],q[:,[1,2]],q[:,[2,3]],q[:,[3,0]]])
    edges = np.unique(np.sort(edges,axis=1),axis=0)
    edges = np.concatenate([edges,edges[:,::-1]])
    A = coo_matrix((np.ones(len(edges)), (edges[:,0],edges[:,1])), shape=(len(native),len(native))).tocsr()
    A = A.multiply(1/np.asarray(A.sum(axis=1))).tocsr()
    # The observed folded wet surface is physically behind the dry canthus.
    # A bounded 3-D support also includes the adjoining return surface, while
    # the dry margin, globe and exterior skin have exactly zero displacement.
    x,y,z = native.T
    support = (c2((x-.0168)/.0023) * c2((.0252-x)/.0037) *
               c2((y-.2898)/.0013) * c2((.2973-y)/.0025) *
               c2((z-.1084)/.00085) * c2((.1130-z)/.0022))
    support[(model['component_id']!=0) | (np.arange(len(native))>=6128)] = 0
    support[support <= 1e-12] = 0
    # Exact native canthus endpoint and the immediately connected dry bridge.
    canthus_controls = np.unique(model['landmark_indices'][[42,45]].ravel())
    protected = canthus_controls.copy()
    binding_source=(ROOT/'dist/vendor/EyelashBindings.js').read_text()
    binding_arcs=json.loads(binding_source.split('export const EYELASH_BINDINGS = ')[1].split(';')[0])
    lash_ids=[]
    for arc in binding_arcs:
        for row in arc['samples']:
            lash_ids.extend(row['root']['indices'])
            lash_ids.extend(row['skinward']['indices'])
    lash_ids=np.unique(lash_ids)
    canonical_lash_ids=np.unique(np.where((lash_ids>=6128)&(lash_ids<12256),lash_ids-6128,lash_ids))
    # Protect the complete sampled binding, not just the default 168 roots:
    # all supported lash densities and skinward frame anchors remain fixed.
    # Independent production full-blink audit found an extremely thin upper
    # return fold at these controls. Preserve it rather than moving a hidden
    # contact boundary or trading neutral smoothness for a closing-lid fold.
    closed_return_pins=np.array([555,558,561,562,609,1039,5870,5871,5872,5873,
                                6094,6095,6096,6097,6098],dtype=int)
    protected=np.unique(np.r_[protected,canonical_lash_ids,closed_return_pins])
    distance=cKDTree(native[protected]).query(native)[0]
    support*=c2(distance/.0008)
    support[protected] = 0
    result = native.copy()
    for _ in range(iterations):
        proposal = result + strength*support[:,None]*(A@result-result)
        d = proposal-native
        lengths = np.linalg.norm(d,axis=1)
        # A smooth radial trust bound avoids a new ridge at a hard displacement
        # clamp. It is applied to the displacement, never to surface positions.
        limit=limit_mm/1000
        d *= (limit*np.tanh(lengths/limit)/np.maximum(lengths,1e-20))[:,None]
        result = native+d
    delta = result-native
    ids = np.flatnonzero(support>1e-12)
    delta[ids+6128] = delta[ids]*[-1,1,1]
    result = (native+delta).astype('<f4')
    result.tofile(out/'fitted-vertices.bin')
    (bind+delta).astype('<f4').tofile(out/'fitted-displacement.bin')
    delta.astype('<f4').tofile(out/'native-delta.bin')
    np.savez_compressed(out/'canthus-support.npz',donor_ids=ids,recipient_ids=ids+6128,
                        native_ids=np.r_[ids,ids+6128],native_weight=support,
                        native_delta_m=delta,protected_canthus_ids=canthus_controls,
                        protected_native_ids=protected,
                        protected_lash_control_ids=canonical_lash_ids,
                        protected_closed_return_controls=closed_return_pins,
                        symmetry_plane_x_m=PLANE)
    report = {'version':18,'status':'candidate, pending independent topology / blink / gaze review',
              'baseline_native_sha256':sha(BASE/'fitted-vertices.bin'),
              'native_sha256':sha(out/'fitted-vertices.bin'),
              'method':'Bounded native medial mucosal fairing on original quad connectivity, dry margin fixed, exact reflected donor deltas.',
              'parameters':{'strength':strength,'iterations':iterations,'limit_mm':limit_mm},
              'changed_native':int(np.any(delta!=0,axis=1).sum()),
              'max_delta_mm':float(np.linalg.norm(delta,axis=1).max()*1000),
              'non_skin_max_mm':float(np.linalg.norm(delta[model['component_id']!=0],axis=1).max()*1000),
              'protected_lash_control_max_mm':float(np.linalg.norm(delta[canonical_lash_ids],axis=1).max()*1000),
              'landmark_42_delta_mm':((delta[model['landmark_indices'][42]]*model['landmark_weights'][42,:,None]).sum(axis=0)*1000).tolist(),
              'geometry':{}}
    for level in [0,1,2]:
        S=load_npz(SUB/f'stencil_l{level}.npz');top=dict(np.load(SUB/f'topology_l{level}.npz'))
        vb=S@native;va=S@result;tri=top['triangles'];f=tri[top['component_id'][tri[:,0]]==0]
        nb=np.cross(vb[f[:,1]]-vb[f[:,0]],vb[f[:,2]]-vb[f[:,0]])
        na=np.cross(va[f[:,1]]-va[f[:,0]],va[f[:,2]]-va[f[:,0]])
        lb=np.linalg.norm(nb,axis=1);la=np.linalg.norm(na,axis=1)
        sd=S@delta;changed=np.linalg.norm(sd,axis=1)>1e-12;affected=changed[f].any(axis=1)
        cos=np.einsum('ij,ij->i',nb[affected],na[affected])/np.maximum(lb[affected]*la[affected],1e-30)
        report['geometry'][str(level)]={'changed_vertices':int(changed.sum()),'affected_skin_faces':int(affected.sum()),
             'degenerate_faces':int((la<1e-12).sum()),'normal_turn_over_90':int((cos<=0).sum()),
             'affected_min_area_ratio':float((la[affected]/lb[affected]).min()),
             'affected_max_normal_change_deg':float(np.rad2deg(np.arccos(np.clip(cos,-1,1))).max())}
    (out/'candidate.json').write_text(json.dumps(report,indent=2)+'\n')
    render_comparison(out)
    print(json.dumps(report,indent=2))


def render_comparison(out):
    native, bind, model, fit = load_assets()
    after=np.fromfile(out/'fitted-vertices.bin','<f4').reshape(-1,3)
    top=dict(np.load(SUB/'topology_l2.npz'));S=load_npz(SUB/'stencil_l2.npz')
    tri=top['render_to_vertex'][top['render_triangles']]
    skin=np.asarray(Image.open(BASE/'skin-reference-v16.png').convert('RGB'))
    eye=np.asarray(Image.open(BASE/'eye-reference-v16.png').convert('RGB'))
    rb=RasterBackend();cameras=json.loads((WORK/'diagnosis/cameras.json').read_text())
    rows=[]
    for spec in cameras:
        name=spec['name'];c=spec['camera'];images=[]
        for v,label in [(S@native,'before'),(S@after,'after')]:
            clay,_,_,_=render_clay(v,top,c,rb)
            pixels,_,_=rb.render(project(v,c),tri,top['render_uv'],top['render_triangles'],top['render_triangle_material'],skin,eye,512)
            texture=Image.fromarray(pixels);clay.save(out/f'{name}-{label}-clay.png');texture.save(out/f'{name}-{label}-texture.png')
            images.extend([clay,texture])
        rows.append((name,images))
    contact_sheet(rows,['before clay','before texture','after clay','after texture'],out/'comparison.jpg',400)


def runtime_evidence(before_dir,after_dir,out):
    """Render production expression/gaze states, including exact lash tubes."""
    out.mkdir(parents=True,exist_ok=True)
    _,_,_,fit=load_assets()
    rb=RasterBackend();top=dict(np.load(SUB/'topology_l2.npz'))
    tri=np.fromfile(before_dir/'head-indices.bin','<u4').reshape(-1,3)
    uv=np.fromfile(before_dir/'head-uv.bin','<f4').reshape(-1,2)
    lashtri=np.fromfile(before_dir/'lash-indices.bin','<u4').reshape(-1,3)
    mats=top['render_triangle_material']
    eye=np.asarray(Image.open(BASE/'eye-reference-v16.png').convert('RGB'))
    camera_path=ROOT/'scripts/data/v18/canthus/final/runtime-cameras-v18.json'
    if not camera_path.exists():camera_path=WORK/'diagnosis/cameras.json'
    cameras=json.loads(camera_path.read_text())
    # The more medial diagnostic view exposed a small closing-lid seam that
    # the original front/under cameras could not establish by themselves.
    medial=ROOT/'scripts/data/v18/eye-position/final/closure-medial-gap-constraints-v18.json'
    if not medial.exists():medial=ROOT/'.work/v18/validation/closure-depth3p5/runtime05-medial-gap-constraints.json'
    if medial.exists():
        cameras.append({'name':'medial-close','camera':json.loads(medial.read_text())['camera'],
                        'source_view':None,'source_crop':None})
    manifest=json.loads((after_dir/'manifest.json').read_text())
    skin_by_directory={};texture_sources={}
    for directory in [before_dir,after_dir]:
        source=json.loads((directory/'manifest.json').read_text())['inputs']['atlas']
        path=Path(source['path'])
        if not path.exists() and source['sha256']==sha(BASE/'skin-reference-v16.png'):path=BASE/'skin-reference-v16.png'
        assert sha(path)==source['sha256'],'Runtime atlas has changed since export.'
        skin_by_directory[str(directory)]=np.asarray(Image.open(path).convert('RGB'))
        texture_sources[str(directory)]={'path':str(path),'sha256':source['sha256']}
    light=np.array([-.28,.38,.88]);light/=np.linalg.norm(light)

    def images(directory,state,c):
        v=np.fromfile(directory/f'{state}-head-position.bin','<f4').reshape(-1,3)
        n=np.fromfile(directory/f'{state}-head-normal.bin','<f4').reshape(-1,3)
        lash=np.fromfile(directory/f'{state}-lash-position.bin','<f4').reshape(-1,3)
        p=project(v,c)
        pixels,depth,_=rb.render(p,tri,uv,tri,mats,skin_by_directory[str(directory)],eye,512)
        pp=p.copy();pp[:,:2]+=.5
        geometry_depth,fids,bary=rb.hits(pp,tri,512);valid=fids>=0
        nn=np.sum(n[tri[fids[valid]]]*bary[valid,:,None],axis=1)@np.asarray(c['R']).T
        nn/=np.maximum(np.linalg.norm(nn,axis=1,keepdims=True),1e-20);nn[nn[:,2]<0]*=-1
        clay=np.full((512,512,3),244,np.uint8)
        clay[valid]=np.clip(230*(.3+.7*np.maximum(nn@light,0))[:,None],0,255)
        lp=project(lash,c);lp[:,:2]+=.5
        ld,lf,lb=rb.hits(lp,lashtri,512)
        visible=(lf>=0)&(ld>geometry_depth)
        clay[visible]=180;pixels[visible]=[35,27,25]
        return Image.fromarray(clay),Image.fromarray(pixels)

    rows=[]
    for spec in cameras:
        row=[]
        for folder,label in [(before_dir,'before'),(after_dir,'after')]:
            clay,texture=images(folder,'neutral',spec['camera'])
            row.extend([clay,texture])
            clay.save(out/f'neutral-{spec["name"]}-{label}-clay.png')
            texture.save(out/f'neutral-{spec["name"]}-{label}-texture.png')
        rows.append((spec['name'],row))
    contact_sheet(rows,['before actual clay+lashes','before texture+lashes','after actual clay+lashes','after texture+lashes'],out/'runtime-neutral-multiview.jpg',400)
    # Every production state is checked in the under-medial inspection camera
    # as well as the original front; this exposes the medial return surface.
    state_camera_names=['front','under-medial']+(['medial-close']if any(c['name']=='medial-close'for c in cameras)else [])
    for camera_name in state_camera_names:
        c=next(x['camera'] for x in cameras if x['name']==camera_name)
        rows=[]
        for state in [s['name'] for s in manifest['states']]:
            row=[]
            for folder,label in [(before_dir,'before'),(after_dir,'after')]:
                clay,texture=images(folder,state,c);row.extend([clay,texture])
                clay.save(out/f'{state}-{camera_name}-{label}-clay.png')
                texture.save(out/f'{state}-{camera_name}-{label}-texture.png')
            rows.append((state,row))
        contact_sheet(rows,['before clay','before texture','after clay','after texture'],out/f'runtime-{camera_name}-states.jpg',320)
    (out/'runtime-evidence.json').write_text(json.dumps({'source_before':str(before_dir),
        'source_after':str(after_dir),'before_manifest_sha256':sha(before_dir/'manifest.json'),
        'after_manifest_sha256':sha(after_dir/'manifest.json'),
        'native_sha256':manifest['inputs']['native']['sha256'],
        'states':[s['name'] for s in manifest['states']],
        'cameras':cameras,'texture_sources':texture_sources,'eye_texture_sha256':sha(BASE/'eye-reference-v16.png'),
        'rendering':'Actual exported production S2 positions / normals / lash tubes; fixed diagnostic diffuse shader and each runtime manifest\'s exact texture atlas. Not a substitute photograph.'},indent=2)+'\n')
    print(json.dumps({'runtime_evidence':str(out),'native_sha256':manifest['inputs']['native']['sha256']}))


def diagnose(out):
    out.mkdir(parents=True, exist_ok=True)
    native, bind, model, fit = load_assets()
    S = load_npz(SUB / 'stencil_l2.npz')
    top = dict(np.load(SUB / 'topology_l2.npz'))
    v = S @ native
    tri = top['render_to_vertex'][top['render_triangles']]
    skin = np.asarray(Image.open(BASE / 'skin-reference-v16.png').convert('RGB'))
    eye = np.asarray(Image.open(BASE / 'eye-reference-v16.png').convert('RGB'))
    reference = Image.open(ROOT / 'dist/assets/reference.png').convert('RGB')
    rb = RasterBackend()
    lm = np.sum(native[model['landmark_indices']] * model['landmark_weights'][:, :, None], axis=1)
    cn = lm[42]
    specs = [
        ('front', crop_camera(fit['cameras'][0], [294, 211, 344, 261]), 0, [294, 211, 344, 261]),
        ('left-front', crop_camera(fit['cameras'][1], [200, 209, 250, 259]), 1, [200, 209, 250, 259]),
        ('left-profile', crop_camera(fit['cameras'][2], [95, 208, 145, 258]), 2, [95, 208, 145, 258]),
        ('inner-oblique', camera([-.45, -.05, .89], cn + [.004, .002, -.001], 19000), None, None),
        ('under-medial', camera([.20, -.50, .84], cn + [.004, .002, -.001], 19000), None, None),
    ]
    rows, info = [], []
    palette = np.array([[204, 156, 118], [65, 125, 180], [210, 70, 40], [165, 50, 210],
                        [95, 195, 235], [75, 225, 155], [230, 185, 30]], dtype=np.uint8)
    for name, c, view, box in specs:
        p = project(v, c)
        pix, depth, mat = rb.render(p, tri, top['render_uv'], top['render_triangles'],
                                    top['render_triangle_material'], skin, eye, 512)
        texture = Image.fromarray(pix)
        clay, normal, face, bary = render_clay(v, top, c, rb)
        material = np.full((512, 512, 3), 244, np.uint8)
        valid = face >= 0
        fm = top['triangle_material'][face[valid]]
        material[valid] = palette[fm]
        material = Image.fromarray(material)
        if view is not None:
            ref = reference.crop((view*512+box[0], box[1], view*512+box[2], box[3])).resize((512,512), Image.Resampling.LANCZOS)
        else:
            ref = normal
        images = [ref, texture, clay, material]
        rows.append((name, images))
        for tag, im in zip(['photo-or-normals', 'texture', 'clay', 'ownership'], images):
            im.save(out / f'{name}-{tag}.png')
        np.savez_compressed(out / f'{name}-hits.npz', face_id=face, bary=bary, material=mat,
                            camera_R=np.asarray(c['R']), scale=c['scale'], translation=[c['tx'], c['ty']])
        info.append({'name': name, 'camera': c, 'source_view': view, 'source_crop': box})
    contact_sheet(rows, ['original / normals', 'actual S2 texture', 'actual S2 clay', 'material ownership'], out/'diagnosis.jpg', 400)
    # Native controls and their source positions identify the real lid sheets.
    local = ((native[:,0] > .011) & (native[:,0] < .031) &
             (native[:,1] > .281) & (native[:,1] < .307) & (native[:,2] > .087) &
             (model['component_id'] == 0))
    ids = np.flatnonzero(local)
    records = [{'id':int(i), 'p_mm':(native[i]*1000).tolist(),
                'region':int(model['region_id'][i]), 'material':int(model['material_id'][i])}
               for i in ids]
    (out/'native-controls.json').write_text(json.dumps(records, indent=2)+'\n')
    (out/'cameras.json').write_text(json.dumps(info, indent=2)+'\n')
    (out/'baseline.json').write_text(json.dumps({'native_sha256':sha(BASE/'fitted-vertices.bin'),
        'canthus_landmark_m':cn.tolist(), 'canthus_control_ids':model['landmark_indices'][42].tolist(),
        'canthus_control_weights':model['landmark_weights'][42].tolist(),
        'local_native_controls':len(ids)}, indent=2)+'\n')
    print(json.dumps({'diagnosis':str(out/'diagnosis.jpg'), 'canthus_landmark_mm':(cn*1000).tolist(),
                      'canthus_control_ids':model['landmark_indices'][42].tolist(), 'native_controls':len(ids)}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--diagnose', action='store_true')
    parser.add_argument('--candidate', action='store_true')
    parser.add_argument('--runtime-evidence', action='store_true')
    parser.add_argument('--runtime-before', type=Path, default=ROOT/'.work/v18/runtime/baseline')
    parser.add_argument('--runtime-after', type=Path, default=ROOT/'.work/v18/runtime/candidate')
    parser.add_argument('--strength', type=float, default=.32)
    parser.add_argument('--iterations', type=int, default=16)
    parser.add_argument('--limit-mm', type=float, default=.36)
    parser.add_argument('--out', type=Path, default=WORK/'diagnosis')
    args = parser.parse_args()
    if args.diagnose:
        diagnose(args.out)
    if args.candidate:
        candidate(args.out,args.strength,args.iterations,args.limit_mm)
    if args.runtime_evidence:
        runtime_evidence(args.runtime_before,args.runtime_after,args.out)

#!/usr/bin/env python3
"""Independent inspection and integration audit of the v18 canthus/nose repair.

The native/bind files and official UV surface are measured directly.  Author
pass flags are never inputs.  The fixed baseline domains below keep a geometry
fold, a texture mark and an actual opening distinct; the clay and material
views are deliberately recorded separately.
"""
from pathlib import Path
import argparse
import hashlib
import json
import struct
import subprocess

import numpy as np
from PIL import Image, ImageDraw
from scipy.sparse import load_npz

from raster_backend import RasterBackend
from bake_reference_texture import vertex_normals
from audit_face_surface_v13 import continuous_triangle_area, contact_overlap_depth
from build_eyelash_bindings import FrontHits
from scipy.spatial import cKDTree
from audit_texture_repairs_v16 import sample as bilinear_sample

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'scripts/data/v18/baseline-v17'
SUB = ROOT/'.work/refine-v2/subdivision'
OUT = ROOT/'scripts/data/v18/validation'
PLANE = -.0003175994788762182


def read(p): return json.loads(Path(p).read_text())
def write(p, v): Path(p).write_text(json.dumps(v, indent=2)+'\n')
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def mesh(p): return np.fromfile(p, '<f4').reshape(-1, 3).astype(float)
def rgb(p): return np.asarray(Image.open(p).convert('RGB'))
def stats(a):
    a = np.asarray(a, float).ravel()
    return {'count': len(a), 'min': float(a.min()) if len(a) else 0.,
            'mean': float(a.mean()) if len(a) else 0.,
            'p95': float(np.percentile(a, 95)) if len(a) else 0.,
            'max': float(a.max()) if len(a) else 0.}


def anatomical_domains(p):
    x, y, z = p.T
    x = abs(x-PLANE)
    # Fixed before seeing any candidate.  These are independent locality guards,
    # not an author's optimization mask and not a blanket smoothing request.
    canthus = (x>.007)&(x<.034)&(y>.276)&(y<.311)&(z>.080)&(z<.126)
    nose = (x<.024)&(y>.238)&(y<.282)&(z>.108)&(z<.150)
    return canthus, nose


def camera(direction, target, size=512, width=.028):
    z = np.asarray(direction, float); z /= np.linalg.norm(z)
    x = np.cross([0, 1, 0], z); x /= np.linalg.norm(x)
    y = np.cross(z, x); R = np.stack([x, y, z])
    q = R@np.asarray(target); scale = size/width
    return {'R': R.tolist(), 'scale': scale,
            'tx': size/2-q[0]*scale, 'ty': size/2+q[1]*scale}


def crop(c, box, size):
    s = size/(box[2]-box[0])
    return {**c, 'scale': c['scale']*s,
            'tx': (c['tx']-box[0])*s, 'ty': (c['ty']-box[1])*s}


def views(fit, size=512):
    eye = [.018, .292, .112]
    nose = [PLANE, .254, .132]
    return [
        ('canthus-front', crop(fit['cameras'][0], [294,211,344,261], size), 0, [294,211,344,261]),
        ('canthus-left-front', crop(fit['cameras'][1], [200,209,250,259], size), 1, [200,209,250,259]),
        ('canthus-left-profile', crop(fit['cameras'][2], [95,208,145,258], size), 2, [95,208,145,258]),
        ('canthus-medial', camera([-.65,-.05,.76],eye,size,.025),None,None),
        ('canthus-under', camera([.18,-.60,.78],eye,size,.025),None,None),
        ('canthus-mirror-under', camera([-.18,-.60,.78],[2*PLANE-eye[0],eye[1],eye[2]],size,.025),None,None),
        ('nose-front', crop(fit['cameras'][0], [245,245,312,312], size), 0, [245,245,312,312]),
        ('nose-left-front', crop(fit['cameras'][1], [145,245,210,310], size), 1, [145,245,210,310]),
        ('nose-left-profile', crop(fit['cameras'][2], [65,250,130,315], size), 2, [65,250,130,315]),
        ('nose-low30', camera([0,-.5,.8660254],nose,size,.042),None,None),
        ('nose-low60', camera([0,-.8660254,.5],nose,size,.042),None,None),
        ('nose-low-left', camera([.65,-.45,.613],nose,size,.042),None,None),
        ('nose-low-right', camera([-.65,-.45,.613],nose,size,.042),None,None),
    ]


def project(v, c):
    q = v@np.asarray(c['R']).T
    return np.c_[q[:,0]*c['scale']+c['tx']+.5,
                 -q[:,1]*c['scale']+c['ty']+.5,q[:,2]]


def make_sheet(items, dest, labels, width=320):
    h = width+24
    im = Image.new('RGB',(len(labels)*width,len(items)*h),'#eceae6')
    d = ImageDraw.Draw(im)
    for row,(name,images) in enumerate(items):
        for col,(label,image) in enumerate(zip(labels,images)):
            im.paste(image.resize((width,width),Image.Resampling.LANCZOS),(col*width,row*h+24))
            d.text((col*width+5,row*h+6),name+' | '+label,fill='#222222')
    im.save(dest,quality=93)


def render_evidence(native_path, atlas_path, out, label, include_hits=False):
    out.mkdir(parents=True, exist_ok=True)
    top = dict(np.load(SUB/'topology_l2.npz'))
    v = np.asarray(load_npz(SUB/'stencil_l2.npz')@mesh(native_path))
    faces = top['render_to_vertex'][top['render_triangles']]
    normals = vertex_normals(v, top['triangles'])
    atlas = rgb(atlas_path); eye = rgb(BASE/'eye-reference-v16.png')
    fit = read(BASE/'fitted.json'); ref = Image.open(ROOT/'dist/assets/reference.png').convert('RGB')
    rb = RasterBackend(); rows = {'canthus':[], 'nose':[]}; records = []
    pal = np.array([[206,156,117],[70,125,180],[213,70,40],[163,50,209],
                    [90,195,235],[75,225,155],[232,186,30]],np.uint8)
    for name, c, vi, box in views(fit):
        p = project(v,c); size = 512
        tex,_,_ = rb.render(p,faces,top['render_uv'],top['render_triangles'],
                            top['render_triangle_material'],atlas,eye,size)
        depth,fid,bary = rb.hits(p,faces,size)
        valid = fid>=0; ff = faces[fid[valid]]
        nn = np.sum(normals[ff]*bary[valid,:,None],axis=1)
        nn /= np.maximum(np.linalg.norm(nn,axis=1,keepdims=True),1e-20)
        nn = nn@np.asarray(c['R']).T; nn[nn[:,2]<0] *= -1
        light = np.array([-.66,.35,.66]);light/=np.linalg.norm(light)
        second = light.copy();second[0]*=-1
        fields = {
            'clay': .25+.375*np.maximum(nn@light,0)+.375*np.maximum(nn@second,0),
            'left-light': .25+.75*np.maximum(nn@light,0),
            'right-light': .25+.75*np.maximum(nn@second,0),
        }
        images={'skin':Image.fromarray(tex)}
        for mode,intensity in fields.items():
            im=np.full((size,size,3),244,np.uint8)
            im[valid]=np.clip(235*intensity[:,None],0,255)
            images[mode]=Image.fromarray(im)
        material=np.full((size,size,3),244,np.uint8)
        material[valid]=pal[top['render_triangle_material'][fid[valid]]]
        images['material']=Image.fromarray(material)
        normal_image=np.full((size,size,3),244,np.uint8)
        normal_image[valid]=np.clip((nn*.5+.5)*255,0,255)
        images['normals']=Image.fromarray(normal_image)
        if vi is not None:
            row,col=divmod(vi,3)
            photo=ref.crop((col*512,row*512,(col+1)*512,(row+1)*512)).crop(box)
            images['source']=photo.resize((size,size),Image.Resampling.LANCZOS)
        else: images['source']=images['normals']
        for mode,im in images.items(): im.save(out/f'{label}-{name}-{mode}.png')
        rows[name.split('-')[0]].append((name,[images[k] for k in ['source','skin','clay','material']]))
        material_counts={str(int(k)):int(n) for k,n in zip(*np.unique(top['render_triangle_material'][fid[valid]],return_counts=True))}
        records.append({'name':name,'camera':c,'photo_view':vi,'source_crop':box,
                        'background_pixels':int((~valid).sum()),'actual_visible_material_pixels':material_counts})
        if include_hits:
            np.savez_compressed(out/f'{label}-{name}-hits.npz',face_id=fid,bary=bary,depth=depth)
    for part,items in rows.items():
        make_sheet(items,out/f'{label}-{part}-diagnosis.jpg',['photo / normals','actual UV skin','actual S2 clay','actual material'])
    record={'version':18,'stage':label,'native_sha256':sha(native_path),'atlas_sha256':sha(atlas_path),
            'uv_sha256':sha(ROOT/'dist/assets/gnm_head_uvs.bin'),'eye_sha256':sha(BASE/'eye-reference-v16.png'),
            'audit_script_sha256':sha(Path(__file__)),'views':records,
            'methods':'Official actual S2 render faces and UV; depth-tested material ownership; shared geometry for skin and white clay; identical fixed cameras and independent opposing lights. No inferred silhouette from dark pixels.',
            'images':{str(p.relative_to(ROOT)):sha(p) for p in sorted(out.glob(label+'-*.png'))}}
    write(out/f'{label}-render-evidence-v18.json',record)
    return record


def global_contacts(v, top, dest):
    tri=top['triangles'];ids=np.flatnonzero(np.all(top['component_id'][tri]==0,axis=1));tri=tri[ids]
    records=np.empty(len(tri),dtype=[('indices','<u4',(3,)),('id','<u4'),('affected','u1')])
    records['indices'],records['id'],records['affected']=tri,ids,1
    inp=dest.with_suffix('.bin')
    with inp.open('wb') as f:
        f.write(struct.pack('<II',len(v),len(tri)));np.asarray(v,'<f8').tofile(f);records.tofile(f)
    subprocess.run([str(ROOT/'.work/refine-v8/triangle-intersections-v8'),str(inp),str(dest)],check=True,capture_output=True)
    inp.unlink();return read(dest)['intersections']


def focused_contacts(v, tri, affected, dest):
    records=np.empty(len(tri),dtype=[('indices','<u4',(3,)),('id','<u4'),('affected','u1')])
    records['indices'],records['id'],records['affected']=tri,np.arange(len(tri)),affected
    inp=dest.with_suffix('.bin')
    with inp.open('wb') as f:
        f.write(struct.pack('<II',len(v),len(tri)));np.asarray(v,'<f8').tofile(f);records.tofile(f)
    subprocess.run([str(ROOT/'.work/refine-v8/triangle-intersections-v8'),str(inp),str(dest)],check=True,capture_output=True)
    inp.unlink();return read(dest)['intersections']


def runtime_surface(folder, name, top):
    positions=mesh(folder/(name+'-head-position.bin'))
    rtv=np.fromfile(folder/'head-render-to-welded.bin','<u4')
    assert np.array_equal(rtv,top['render_to_vertex']), 'Runtime welded mapping differs from official cached topology'
    assert np.array_equal(np.fromfile(folder/'head-indices.bin','<u4').reshape(-1,3),top['render_triangles'])
    v=np.empty((int(rtv.max())+1,3));v[rtv]=positions
    assert np.array_equal(v[rtv],positions), 'Different positions on shared UV seam'
    return v


def lash_clearance(v, top, lashes, roots, bindings):
    faces=top['triangles'];records=[]
    for comp,negative in [(1,False),(2,True)]:
        triangles=faces[np.all(top['component_id'][faces]==comp,axis=1)]
        front=FrontHits(v,triangles)
        ids=np.flatnonzero([b['arc'].startswith('negative')==negative for b in bindings])
        root_values=[];body=[];embedded=[]
        for i in ids:
            root_hit=front.at(roots[i,:2])
            if root_hit is not None:root_values.append((roots[i,2]-root_hit[2])*1000)
            for j,p in enumerate(lashes[i*32:(i+1)*32]):
                hit=front.at(p[:2])
                if hit is not None:
                    (embedded if j<5 or j==30 else body).append((p[2]-hit[2])*1000)
        records.append({'component':comp,'root_front_gap_mm':stats(root_values),'free_body_front_gap_mm':stats(body),
            'embedded_base_front_gap_mm':stats(embedded),'free_body_vertices_behind_globe_front':int(np.sum(np.asarray(body)<-.001)),
            'root_vertices_behind_globe_front':int(np.sum(np.asarray(root_values)<-.001))})
    return records


def eye_visibility(v,top,c,rb,size=512):
    faces=top['render_to_vertex'][top['render_triangles']]
    _,fid,bary=rb.hits(project(v,c),faces,size)
    valid=fid>=0;material=np.full(fid.shape,255,np.uint8)
    material[valid]=top['render_triangle_material'][fid[valid]]
    return material, fid, bary


def globe_interface_probe(v,top,pairs,native,bindings):
    """Locate actual lining/globe contact segments relative to the dry lid rim.

    GNM's pre-existing opaque eye and wet lining meshes meet by intersection;
    moving a whole globe legitimately changes those triangle pair identifiers.
    This probe records that interface and guards the dry rim, while separate
    skin/skin, visibility and lash tests reject an exposed opening or crossing.
    """
    model=np.load(ROOT/'.work/refine-v10/gnm_web_arrays.npz')
    lm=np.sum(native[model['landmark_indices']]*model['landmark_weights'][:,:,None],axis=1)
    curves=[]
    for arc in ['positive_upper','positive_lower']:
        points=np.array([np.asarray(b['weights'])@native[b['indices']] for b in bindings if b['arc']==arc])
        points=np.vstack([lm[[42,45]],points]);curves.append(points[np.argsort(points[:,0])])
    tri=top['triangles'];comp=top['component_id'];points=[];face_ids=[];unresolved=[];wrong_side=[]
    for a,b,kind in pairs:
        ca,cb=int(comp[tri[a,0]]),int(comp[tri[b,0]])
        if ca==0 and cb in [1,2]:skin,globe=a,b
        elif cb==0 and ca in [1,2]:skin,globe=b,a
        else:continue
        segment=intersection_segment(v[tri[skin]],v[tri[globe]])
        if not len(segment):unresolved.append([a,b,kind]);continue
        samples=np.vstack([segment,segment.mean(0)])
        if (samples[:,0].mean()-PLANE)*(1 if comp[tri[globe,0]]==1 else -1)<=0:wrong_side.append([a,b,kind])
        points.extend(samples);face_ids.append(skin)
    points=np.asarray(points).reshape(-1,3)
    if len(points):
        x=PLANE+abs(points[:,0]-PLANE);y,z=points[:,1],points[:,2];u,l=curves
        uy=np.interp(x,u[:,0],u[:,1]);uz=np.interp(x,u[:,0],u[:,2]);ly=np.interp(x,l[:,0],l[:,1]);lz=np.interp(x,l[:,0],l[:,2])
        fraction=np.clip((y-ly)/np.maximum(uy-ly,.0001),0,1)
        setback=(lz*(1-fraction)+uz*fraction-z)*1000
        lateral=(x>=max(u[0,0],l[0,0])-.001)&(x<=min(u[-1,0],l[-1,0])+.001)
    else:setback=np.array([]);lateral=np.array([],bool)
    return {'actual_segment_samples':len(points),'skin_globe_pairs':len(face_ids),'unresolved_segments':unresolved,
        'opposite_eye_crossings':wrong_side,'dry_rim_front_setback_mm':stats(setback),'samples_outside_canthus_endpoints':int((~lateral).sum()),
        'samples_with_less_than_point12mm_dry_rim_setback':int((setback<.12).sum()),
        'definition':'Actual skin/globe intersection-segment endpoints and midpoint; canonical paired dry upper/lower lash roots plus the two canthi define the front rim. Positive setback is behind that dry rim. This measures the existing wet lining/opaque-eye seal and does not claim volumetric collision-free eye tissue.'}


def runtime_audit(baseline,candidate,out,allow_eye_position=False):
    out.mkdir(parents=True,exist_ok=True)
    bm,cm=read(baseline/'manifest.json'),read(candidate/'manifest.json')
    top=dict(np.load(SUB/'topology_l2.npz'));tri=top['triangles'];component=top['component_id']
    before_neutral=runtime_surface(baseline,'neutral',top)
    if allow_eye_position:
        x,y,z=before_neutral.T
        domain=(abs(x-PLANE)>.005)&(abs(x-PLANE)<.068)&(y>.270)&(y<.323)&(z>.070)&(z<.137)&(component==0)
    else:
        domain=anatomical_domains(before_neutral)[0]&(component==0)
    affected=np.any(domain[tri],axis=1)
    # The full official topology is present; only pairs touching the fixed
    # medial-eyelid skin domain are selected. It includes all eyes, not an
    # ellipsoid proxy and not an author-selected subset of nearby faces.
    checks={
        'baseline_runtime_native_is_frozen_v17':bm['inputs']['native']['sha256']==sha(BASE/'fitted-vertices.bin'),
        'baseline_runtime_buffers_match_manifest':all(sha(baseline/n)==r['sha256'] for n,r in bm['files'].items()),
        'candidate_runtime_buffers_match_manifest':all(sha(candidate/n)==r['sha256'] for n,r in cm['files'].items()),
        'candidate_runtime_inputs_current':all(Path(r['path']).exists() and sha(r['path'])==r['sha256'] for r in cm['inputs'].values()),
        'candidate_runtime_modules_current':all(sha(ROOT/n)==h for n,h in cm['moduleSha256'].items()),
        'same_fixed_nine_poses':bm['states']==cm['states'] and len(cm['states'])==9,
        'official_s2_topology_preserved':np.array_equal(np.fromfile(candidate/'head-indices.bin','<u4'),top['render_triangles'].ravel()),
        'lash_topology_and_bindings_preserved':sha(candidate/'lash-indices.bin')==sha(baseline/'lash-indices.bin') and sha(candidate/'lash-root-bindings.json')==sha(baseline/'lash-root-bindings.json'),
    }
    bindings=read(candidate/'lash-root-bindings.json');fit=read(BASE/'fitted.json');rb=RasterBackend()
    tests=[v for v in views(fit) if v[0] in ['canthus-front','canthus-left-front','canthus-left-profile','canthus-medial','canthus-under','canthus-mirror-under']]
    tests += [('eyes-full-front',crop(fit['cameras'][0],[185,180,375,370],512),0,None),
              ('eyes-full-left-front',crop(fit['cameras'][1],[92,175,282,365],512),1,None)]
    state_records=[];source_hashes={};normal_rows=[]
    for state in cm['states']:
        name=state['name'];before=runtime_surface(baseline,name,top);after=runtime_surface(candidate,name,top)
        path0=out/(name+'-baseline-contacts.json');path1=out/(name+'-candidate-contacts.json')
        old_contacts=focused_contacts(before,tri,affected,path0);new_contacts=focused_contacts(after,tri,affected,path1)
        os=set(map(tuple,old_contacts));ns=set(map(tuple,new_contacts));added=sorted(ns-os);removed=sorted(os-ns)
        old_lash=mesh(baseline/(name+'-lash-position.bin'));new_lash=mesh(candidate/(name+'-lash-position.bin'))
        native=mesh(candidate/(name+'-native-ungazed.bin'))
        roots=np.array([np.asarray(b['weights'])@native[b['indices']] for b in bindings])
        roots0_native=mesh(baseline/(name+'-native-ungazed.bin'))
        roots0=np.array([np.asarray(b['weights'])@roots0_native[b['indices']] for b in bindings])
        clearance=lash_clearance(after,top,new_lash,roots,bindings)
        interface=globe_interface_probe(after,top,new_contacts,native,bindings)
        skin_skin_added=[p for p in added if component[tri[p[0],0]]==0 and component[tri[p[1],0]]==0]
        unexpected_added=[p for p in added if sorted([int(component[tri[p[0],0]]),int(component[tri[p[1],0]])]) not in [[0,0],[0,1],[0,2]]]
        eyes=component!=0
        n0=np.cross(before[tri[:,1]]-before[tri[:,0]],before[tri[:,2]]-before[tri[:,0]])
        n1=np.cross(after[tri[:,1]]-after[tri[:,0]],after[tri[:,2]]-after[tri[:,0]])
        turns=np.sum(n0[affected]*n1[affected],axis=1)<=0
        areas=continuous_triangle_area(before,after,tri[affected])['minimum_area_m2']
        visibility=[]
        for vn,c,_,_ in tests:
            m0,_,_=eye_visibility(before,top,c,rb);m1,_,_=eye_visibility(after,top,c,rb)
            eye0=np.isin(m0,[4,5,6]);eye1=np.isin(m1,[4,5,6])
            # Pose visibility is a physical-ownership measurement. It is not
            # asserted that every changed eyelid must preserve eye area exactly.
            visibility.append({'view':vn,'baseline_eye_pixels':int(eye0.sum()),'candidate_eye_pixels':int(eye1.sum()),
                'new_exposed_eye_pixels':int((eye1&~eye0).sum()),'new_covered_eye_pixels':int((eye0&~eye1).sum()),
                'baseline_background_pixels':int((m0==255).sum()),'candidate_background_pixels':int((m1==255).sum())})
        checks[name+'_no_new_skin_skin_contacts']=not bool(skin_skin_added)
        checks[name+'_no_unexpected_component_contacts']=not bool(unexpected_added)
        checks[name+'_wet_globe_interface_behind_dry_rim']=bool(interface['actual_segment_samples']>0 and not interface['unresolved_segments'] and not interface['opposite_eye_crossings'] and interface['samples_outside_canthus_endpoints']==0 and interface['samples_with_less_than_point12mm_dry_rim_setback']==0)
        # A >90-degree normal change between two embeddings is recorded below;
        # it is not a topological flip in 3D. The exact continuous area and
        # contact/visibility checks decide whether the local unfolding is safe.
        checks[name+'_nondegenerate_local_linear_path']=bool(np.all(areas>=5e-13))
        if not allow_eye_position:
            checks[name+'_eye_components_unchanged']=bool(np.array_equal(before[eyes],after[eyes]))
        if not allow_eye_position or name not in ['blinkHalf','blinkFull']:
            checks[name+'_lash_roots_unchanged']=bool(np.linalg.norm(roots-roots0,axis=1).max(initial=0)<2e-7)
        else:
            checks[name+'_finite_closure_bound_roots']=bool(np.isfinite(roots).all())
        if not allow_eye_position:
            checks[name+'_lash_positions_unchanged']=bool(np.linalg.norm(new_lash-old_lash,axis=1).max(initial=0)<2e-7)
        else:
            checks[name+'_finite_bound_lash_positions']=bool(np.isfinite(new_lash).all())
        checks[name+'_free_lashes_clear_globe_front']=all(r['free_body_vertices_behind_globe_front']==0 for r in clearance)
        checks[name+'_dry_roots_retain_point12mm_globe_clearance']=all(r['root_front_gap_mm']['count']>0 and r['root_front_gap_mm']['min']>=.12 for r in clearance)
        if name=='blinkFull':
            checks['full_blink_no_new_reference_view_eye_exposure']=all(r['candidate_eye_pixels']<=r['baseline_eye_pixels'] for r in visibility if r['view'] in ['canthus-front','canthus-left-front','canthus-left-profile','eyes-full-front','eyes-full-left-front'])
            checks['full_blink_no_added_under_or_medial_eye_exposure']=all(r['candidate_eye_pixels']<=r['baseline_eye_pixels'] for r in visibility if r['view'] in ['canthus-medial','canthus-under','canthus-mirror-under'])
        row={'name':name,'baseline_local_contacts':len(old_contacts),'candidate_local_contacts':len(new_contacts),
            'new_contacts':added,'removed_contacts':removed,'local_minimum_linear_path_triangle_area_m2':float(areas.min()),
            'new_local_triangle_turns_over_90_deg':int(turns.sum()),
            'lash_root_change_mm':stats(np.linalg.norm(roots-roots0,axis=1)*1000),
            'lash_body_change_mm':stats(np.linalg.norm(new_lash-old_lash,axis=1)*1000),
            'globe_front_clearance':clearance,'material_visibility':visibility,'wet_lining_globe_interface':interface,
            'new_skin_skin_contacts':skin_skin_added,'unexpected_new_component_contacts':unexpected_added}
        state_records.append(row)
        print('runtime',name,'contacts',len(old_contacts),len(new_contacts),'added',len(added),
            'lash root max mm',row['lash_root_change_mm']['max'],flush=True)
    # Verify the real middle sample against linear closure before using exact
    # path-area extrema to guard the complete blink interpolation.
    blink_path={}
    for stage,folder in [('baseline',baseline),('candidate',candidate)]:
        a=runtime_surface(folder,'neutral',top);b=runtime_surface(folder,'blinkFull',top);half=runtime_surface(folder,'blinkHalf',top)
        middle_error=float(abs(half-.5*(a+b)).max())
        path=continuous_triangle_area(a,b,tri[affected])['minimum_area_m2']
        failed=np.flatnonzero(path<5e-13)
        blink_path[stage]={'maximum_half_sample_linear_error_m':middle_error,'minimum_continuous_area_m2':float(path.min()),'degenerate_domain_triangle_ids':np.flatnonzero(affected)[failed].tolist()}
    checks['actual_half_blink_matches_linear_skin_trajectory']=all(r['maximum_half_sample_linear_error_m']<2e-7 for r in blink_path.values())
    checks['no_new_degenerate_triangles_over_entire_linear_blink']=not bool(set(blink_path['candidate']['degenerate_domain_triangle_ids'])-set(blink_path['baseline']['degenerate_domain_triangle_ids']))
    report={'version':18,'status':'pass' if all(checks.values()) else 'rejected','checks':checks,
        'candidate_native_sha256':cm['inputs']['native']['sha256'],'candidate_bind_sha256':cm['inputs']['bind']['sha256'],
        'candidate_atlas_sha256':cm['inputs']['atlas']['sha256'],'runtime_hashes':cm['moduleSha256'],
        'runtime_inputs':cm['inputs'],
        'candidate_runtime_manifest_sha256':sha(candidate/'manifest.json'),'baseline_runtime_manifest_sha256':sha(baseline/'manifest.json'),
        'audit_script_sha256':sha(Path(__file__)),'states':state_records,'blink_linear_path':blink_path,
        'allowed_eye_position_change':allow_eye_position,
        'contact_domain':'complete bilateral eyelids' if allow_eye_position else 'medial canthi',
        'scope':'Actual production S2 buffers, nine neutral/blink/gaze states. Fixed full-eyelid skin domain tested against all actual mesh triangles. Raw pairs retained: existing wet lining/globe seal intersections may move with rigid globe placement; they must remain behind the dry rim. No new skin/skin or unexpected component contacts. Actual ownership in eight views, including full-eye crops and oblique medial closure. Every default lash tube free-body and dry root tested against exact globe front. Exact blink area path after independently verifying its actual half sample. Not a volumetric tissue simulation or a proof for arbitrary manual sliders or untested mixed expressions.'}
    write(out/'face-detail-runtime-audit-v18.json',report)
    return report


def intersection_segment(a,b):
    points=[]
    for source,target in [(a,b),(b,a)]:
        for i in range(3):
            p,q=source[i],source[(i+1)%3];d=q-p;e1=target[1]-target[0];e2=target[2]-target[0]
            h=np.cross(d,e2);det=np.dot(e1,h)
            if abs(det)<=1e-12*np.linalg.norm(d)*np.linalg.norm(e1)*np.linalg.norm(e2):continue
            s=p-target[0];u=np.dot(s,h)/det;k=np.cross(s,e1);v=np.dot(d,k)/det;t=np.dot(e2,k)/det
            if min(u,v,t)>=-1e-8 and u+v<=1+1e-8 and t<=1+1e-8:
                point=p+t*d
                if all(np.linalg.norm(point-old)>1e-10 for old in points):points.append(point)
    if not points:return np.empty((0,3))
    points=np.asarray(points);D=np.linalg.norm(points[:,None]-points[None,:],axis=2)
    i,j=np.unravel_index(D.argmax(),D.shape)
    return np.stack([points[i],points[j]])


def exact_ray_gaps(v,tri,points,view_specs):
    result={}
    for name,c,*_ in view_specs:
        R=np.asarray(c['R']);p=v@R.T;t=p[tri]
        centers=t[:,:,:2].mean(1);radii=np.linalg.norm(t[:,:,:2]-centers[:,None,:],axis=2).max(1)
        tree=cKDTree(centers);radius=float(radii.max())+1e-10
        samples=np.asarray(points)@R.T;gaps=[]
        for sample in samples:
            ids=np.asarray(tree.query_ball_point(sample[:2],radius),int)
            q=t[ids];e=q[:,1,:2]-q[:,0,:2];f=q[:,2,:2]-q[:,0,:2];d=sample[:2]-q[:,0,:2]
            det=e[:,0]*f[:,1]-e[:,1]*f[:,0];good=abs(det)>1e-20
            u=np.zeros(len(ids));w=np.zeros(len(ids))
            u[good]=(d[good,0]*f[good,1]-d[good,1]*f[good,0])/det[good]
            w[good]=(e[good,0]*d[good,1]-e[good,1]*d[good,0])/det[good]
            good&=(u>=-1e-8)&(w>=-1e-8)&(u+w<=1+1e-8)
            depth=(1-u-w)*q[:,0,2]+u*q[:,1,2]+w*q[:,2,2]
            gaps.append(float((depth[good].max()-sample[2])*1000) if good.any() else 0.)
        result[name]=np.asarray(gaps)
    return result


def diagnose_runtime_contacts(baseline,candidate,out,names=None):
    top=dict(np.load(SUB/'topology_l2.npz'));tri=top['triangles'];component=top['component_id']
    S=load_npz(SUB/'stencil_l2.npz');rep=read(out/'face-detail-runtime-audit-v18.json')
    specs=[v for v in views(read(BASE/'fitted.json')) if v[0].startswith('canthus-')]
    specs+= [('opposite-profile',camera([-1,0,0],[PLANE,.293,.112],512,.032),None,None)]
    rows=[]
    for state in rep['states']:
        name=state['name']
        if names and name not in names:continue
        old,new=runtime_surface(baseline,name,top),runtime_surface(candidate,name,top)
        previous=read(out/(name+'-baseline-contacts.json'))['intersections']
        previous_skin={i for pair in previous for i in pair[:2] if component[tri[i,0]]==0}
        previous_skin_vertices=set(tri[list(previous_skin)].ravel())
        entries=[];samples=[]
        for aa,bb,kind in state['new_contacts']:
            segment=intersection_segment(new[tri[aa]],new[tri[bb]])
            entry={'triangles':[aa,bb],'kind':kind,'components':[int(component[tri[i,0]]) for i in [aa,bb]],
                'overlap':contact_overlap_depth(new[tri[aa]],new[tri[bb]]),
                'skin_native_contributors':sorted(set(np.concatenate([S[tri[i]].indices for i in [aa,bb] if component[tri[i,0]]==0]).tolist())),
                'skin_faces_already_contacted':all(i in previous_skin for i in [aa,bb] if component[tri[i,0]]==0),
                'skin_faces_touch_previous_contact_skin_vertices':all(bool(set(tri[i])&previous_skin_vertices) for i in [aa,bb] if component[tri[i,0]]==0)}
            if len(segment):
                entry['segment_endpoints_mm']=(segment*1000).tolist();entry['segment_length_mm']=float(np.linalg.norm(segment[1]-segment[0])*1000)
                entry['sample_slice']=[len(samples),len(samples)+5];samples.extend(np.linspace(*segment,5))
            entries.append(entry)
        if samples:
            gaps=exact_ray_gaps(new,tri,np.asarray(samples),specs)
            for entry in entries:
                if 'sample_slice' not in entry:continue
                a,b=entry.pop('sample_slice');entry['view_min_occlusion_gap_mm']={n:float(g[a:b].min()) for n,g in gaps.items()}
                entry['minimum_occlusion_gap_mm']=min(entry['view_min_occlusion_gap_mm'].values())
        # A normal turn above 90 degrees is not itself a surface inversion:
        # a triangle can rotate in 3D without losing positive area. Record
        # its path minimum and exact visibility so hidden unrolling is not
        # confused with an exposed inverted fold.
        n0=np.cross(old[tri[:,1]]-old[tri[:,0]],old[tri[:,2]]-old[tri[:,0]])
        n1=np.cross(new[tri[:,1]]-new[tri[:,0]],new[tri[:,2]]-new[tri[:,0]])
        changed=np.any(np.linalg.norm(new-old,axis=1)[tri]>1e-7,axis=1)
        turns=np.flatnonzero((np.sum(n0*n1,axis=1)<=0)&changed)
        turn_entries=[]
        if len(turns):
            triangle_samples=np.concatenate([new[tri[turns]],new[tri[turns]].mean(1)[:,None,:]],axis=1).reshape(-1,3)
            gaps=exact_ray_gaps(new,tri,triangle_samples,specs)
            minimum=continuous_triangle_area(old,new,tri[turns])['minimum_area_m2']
            for j,i in enumerate(turns):
                turn_entries.append({'triangle':int(i),'centroid_mm':(new[tri[i]].mean(0)*1000).tolist(),
                    'native_contributors':sorted(set(S[tri[i]].indices.tolist())),
                    'minimum_linear_path_area_m2':float(minimum[j]),
                    'minimum_occlusion_gap_mm':min(float(g[j*4:j*4+4].min()) for g in gaps.values())})
        row={'name':name,'new_contact_details':entries,'large_normal_turn_details':turn_entries,
            'new_contact_count':len(entries),'new_contact_with_visible_positive_crossing':sum(e.get('minimum_occlusion_gap_mm',0)<.020 and e['overlap']['crossing_depth_mm']>1e-6 for e in entries),
            'new_contact_max_crossing_depth_mm':max([e['overlap']['crossing_depth_mm'] for e in entries],default=0),
            'all_new_skin_contacts_on_existing_skin_faces_or_neighbors':all(e['skin_faces_touch_previous_contact_skin_vertices'] for e in entries),
            'minimum_new_contact_occlusion_mm':min([e.get('minimum_occlusion_gap_mm',0) for e in entries],default=0),
            'large_normal_turn_count':len(turns),'visible_large_normal_turns':sum(e['minimum_occlusion_gap_mm']<.020 for e in turn_entries)}
        rows.append(row);print('contact diagnosis',name,{k:v for k,v in row.items() if not isinstance(v,list)},flush=True)
    report={'version':18,'status':'diagnostic only; raw pair additions retained',
        'candidate_native_sha256':rep['candidate_native_sha256'],'candidate_runtime_manifest_sha256':sha(candidate/'manifest.json'),
        'method':'Exact triangle intersection endpoints, shared-footprint surface-order depth, five samples on each segment, full actual mesh ray tests in seven fixed views. Old/new contact-face neighborhood is reported without relabeling pairs as identical. Large normal turns separately retain continuous nondegenerate area and ray visibility.',
        'states':rows,'audit_script_sha256':sha(Path(__file__))}
    write(out/'runtime-contact-diagnosis-v18.json',report)
    return report


def curvature_probes(old,new,top,moved,out):
    tri=top['triangles'];tri=tri[np.all(top['component_id'][tri]==0,axis=1)]
    edges=np.sort(np.concatenate([tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]]),axis=1)
    owner=np.tile(np.arange(len(tri)),3)
    order=np.lexsort((edges[:,1],edges[:,0]));edges,owner=edges[order],owner[order]
    paired=np.flatnonzero(np.all(edges[1:]==edges[:-1],axis=1))
    edges=edges[paired];a,b=owner[paired],owner[paired+1]
    touched=np.any(moved[tri],axis=1);touched=touched[a]|touched[b]
    face_normal=[]
    for v in [old,new]:
        n=np.cross(v[tri[:,1]]-v[tri[:,0]],v[tri[:,2]]-v[tri[:,0]])
        n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-20)
        face_normal.append(n)
    angle0=np.rad2deg(np.arccos(np.clip(np.sum(face_normal[0][a]*face_normal[0][b],axis=1),-1,1)))
    angle1=np.rad2deg(np.arccos(np.clip(np.sum(face_normal[1][a]*face_normal[1][b],axis=1),-1,1)))
    center=old[edges].mean(1);domains=anatomical_domains(center)
    measurements={}
    for name,domain in zip(['canthus','nose'],domains):
        chosen=domain&touched
        measurements[name]={'affected_edge_count':int(chosen.sum()),'before_dihedral_deg':stats(angle0[chosen]),
            'after_dihedral_deg':stats(angle1[chosen]),'before_edges_over_40deg':int((angle0[chosen]>40).sum()),
            'after_edges_over_40deg':int((angle1[chosen]>40).sum()),
            'new_isolated_severe_crease_edges':int(((angle0<20)&(angle1>65)&chosen).sum())}
    np.savez_compressed(out/'face-detail-curvature-probes-v18.npz',edge=edges[touched],
                        before_dihedral_deg=angle0[touched],after_dihedral_deg=angle1[touched])
    return measurements


def rigid_globe_probe(before,after,ids):
    a,b=before[ids],after[ids];ca,cb=a.mean(0),b.mean(0)
    u,_,vt=np.linalg.svd((a-ca).T@(b-cb));R=u@vt
    if np.linalg.det(R)<0:
        u[:,-1]*=-1;R=u@vt
    residual=(a-ca)@R+cb-b
    angle=np.rad2deg(np.arccos(np.clip((np.trace(R)-1)/2,-1,1)))
    return {'vertices':len(ids),'rotation_matrix_row_vector':R.tolist(),'rotation_degrees':float(angle),
            'center_translation_mm':((cb-ca)*1000).tolist(),'rigid_fit_residual_mm':stats(np.linalg.norm(residual,axis=1)*1000),
            'maximum_vertex_motion_mm':float(np.linalg.norm(b-a,axis=1).max()*1000)}


def nose_cavity_probes(before,after,old,new,top,out):
    source=ROOT/'scripts/data/v15/nostril/final/nostril-support-v15.npz'
    legacy=np.load(source)
    fixed={key:np.asarray(legacy[key],int) for key in ['deep_native','tip_dorsum_native','profile_native','inside_native','rim_native']}
    # The prior v15 profile set includes the subnasal philtral transition,
    # which is itself the authorized double-groove repair in v18. Keep that
    # distinction explicit instead of incorrectly declaring every one of those
    # old profile controls to be the outer nasal body.
    x,y,z=before.T
    root_transition=(abs(x-PLANE)<.0085)&(y>.247)&(y<.255)&(z>.125)&(z<.136)
    outer_profile=fixed['profile_native'][~root_transition[fixed['profile_native']]]
    checks={
        'nasal_tip_and_dorsum_anchors_preserved':bool(np.array_equal(before[fixed['tip_dorsum_native']],after[fixed['tip_dorsum_native']])),
        'nasal_outer_profile_outside_authorized_root_transition_preserved':bool(np.array_equal(before[outer_profile],after[outer_profile])),
        'deep_nostril_vestibule_anchors_preserved':bool(np.array_equal(before[fixed['deep_native']],after[fixed['deep_native']])),
    }
    # The accepted true-cup labels predate this repair. They are carried through
    # the official subdivision; visible cup area is measured by depth ownership,
    # not by thresholding a dark mark in the skin atlas.
    S=load_npz(SUB/'stencil_l2.npz');marker=np.zeros(len(before));marker[fixed['inside_native']]=1
    lifted=S@marker;tri=top['triangles'];inside=(lifted[tri].mean(1)>=.5)
    rb=RasterBackend();fit=read(BASE/'fitted.json');measurements=[]
    for name,c,_,_ in views(fit):
        if name not in ['nose-low60','nose-low-left','nose-low-right']:continue
        for label,v in [('before',old),('after',new)]:
            _,fid,_=rb.hits(project(v,c),tri,512);valid=fid>=0;visible=np.zeros(fid.shape,bool);visible[valid]=inside[fid[valid]]
            count=int(visible.sum());measurements.append({'view':name,'stage':label,'visible_true_cavity_pixels':count,'visible_true_cavity_area_mm2':float(count/c['scale']**2*1e6)})
        checks[name+'_actual_cavity_remains_visible']=measurements[-1]['visible_true_cavity_pixels']>0
    depths=[]
    for sign in [1,-1]:
        rim=fixed['rim_native'];rim=rim[(before[rim,0]-PLANE)*sign>0]
        deep=fixed['deep_native'];deep=deep[(before[deep,0]-PLANE)*sign>0]
        center=before[rim].mean(0);_,_,vh=np.linalg.svd(before[rim]-center,full_matrices=False);axis=vh[-1]
        # Keep the baseline plane normal and exact deep points for both states.
        b=np.abs((before[deep]-before[rim].mean(0))@axis)
        a=np.abs((after[deep]-after[rim].mean(0))@axis)
        depths.append({'side':sign,'rim_controls':len(rim),'deep_controls':len(deep),'baseline_plane_normal':axis.tolist(),
            'before_deep_anchor_distance_to_rim_plane_mm':stats(b*1000),'after_deep_anchor_distance_to_rim_plane_mm':stats(a*1000)})
        checks[('positive' if sign>0 else 'negative')+'_genuine_cavity_depth_retained']=bool(a.max()>=.7*b.max() and a.max()>.001)
    result={'source_fixed_semantic_cup_labels':str(source.relative_to(ROOT)),'source_sha256':sha(source),
        'retained_anchor_counts':{k:len(v) for k,v in fixed.items()},'visible_true_cavity':measurements,'depth_probes':depths,
        'full_legacy_profile_changed_controls':int(np.any(before[fixed['profile_native']]!=after[fixed['profile_native']],axis=1).sum()),
        'protected_outer_nasal_profile_controls':len(outer_profile),
        'authorized_subnasal_profile_change_mm':stats(np.linalg.norm(after[fixed['profile_native']]-before[fixed['profile_native']],axis=1)*1000),
        'limits':'Cup semantic rim is a fixed interior label boundary, not a claim that it equals every apparent outer nostril lip. New nostril rim shape is permitted; nasal outer profile, deep vestibule and tip/dorsum remain protected.'}
    write(out/'nose-cavity-and-outer-shape-probes-v18.json',result)
    return result,checks


def atlas_locality_audit(native_path,atlas_path,out,support_path=None,bake_geometry=None):
    before=rgb(BASE/'skin-reference-v16.png');after=rgb(atlas_path);changed=np.any(before!=after,axis=2)
    top=dict(np.load(SUB/'topology_l2.npz'));S=load_npz(SUB/'stencil_l2.npz');v=S@mesh(native_path)
    faces=top['render_to_vertex'][top['render_triangles']];skin=top['render_triangle_material']==0
    rb=RasterBackend();n=vertex_normals(v,top['triangles'])
    pmap,_,valid=rb.uv_surface(v,n,faces[skin],top['render_uv'],top['render_triangles'][skin],len(before))
    points=pmap[changed];c,nose=anatomical_domains(points)
    checks={'same_atlas_dimensions':before.shape==after.shape,
        'all_actual_changed_texels_have_skin_material_uv_ownership':bool(np.all(valid[changed])),
        'all_actual_changed_texels_map_to_canthus_or_nose':bool(np.all(c|nose)),
    }
    ear=np.load(ROOT/'scripts/data/v13/fairing/ear-scope/ear-scope-v13.npz')['l2'];earmask=np.zeros(len(v),bool);earmask[ear]=True
    eye_domain=anatomical_domains(v)[0]
    mouth=np.load(ROOT/'scripts/data/v13/fairing/lip-rings-final/mouth-ring-grid-v13.npz')['ring_grid'].ravel()
    marker=np.zeros(S.shape[1]);marker[mouth]=1;mouth_domain=(abs(S)@marker)>0
    for name,domain in [('complete_ears_and_root',earmask),('complete_eleven_mouth_rings',mouth_domain),('inner_eye_skin',eye_domain)]:
        mask=rb.uv_mask(top['render_uv'],top['render_triangles'][skin&np.any(domain[faces],axis=1)],len(before))
        checks[name+'_atlas_pixels_preserved']=bool(np.array_equal(before[mask],after[mask]))
    support_record={};mirror_error={'count':0,'min':0.,'mean':0.,'p95':0.,'max':0.}
    if support_path:
        support=np.load(support_path);rows,cols=support['rows'],support['cols'];allowed=np.zeros(changed.shape,bool);allowed[rows,cols]=support['alpha']>0
        declared=np.zeros(changed.shape,bool);declared[support['changed_rows'],support['changed_cols']]=True
        checks['actual_changed_texels_equal_declared_exact_mask']=bool(np.array_equal(changed,declared))
        checks['actual_changes_inside_declared_uv_support']=bool(not np.any(changed&~allowed))
        checks['proposal_rgb_values_match_current_atlas']=bool(np.array_equal(after[rows,cols],support['candidate_rgb']))
        if bake_geometry is None:
            checks['atlas_support_bound_to_actual_geometry']=str(support['geometry_sha256'])==sha(native_path)
        else:
            baked=mesh(bake_geometry);delta=np.asarray(S@(mesh(native_path)-baked));touched=np.zeros(len(v),bool);touched[support['l2_ids']]=True
            touched_tri=skin&np.any(touched[faces],axis=1);all_support_vertices=np.unique(faces[touched_tri])
            same=float(abs(delta[all_support_vertices]).max(initial=0))==0.
            checks['atlas_source_geometry_hash_verified']=str(support['geometry_sha256'])==sha(bake_geometry)
            checks['merged_actual_baked_surface_is_exactly_unchanged']=same
        checks['atlas_support_bound_to_frozen_base_texture']=str(support['baseline_atlas_sha256'])==sha(BASE/'skin-reference-v16.png')
        alpha=np.zeros(len(v));alpha[support['l2_ids']]=support['l2_alpha']
        mapping=np.load(ROOT/'.work/refine-v7/appearance/symmetry/subdivision-mirror-l2.npz')
        chosen=skin&(v[faces,0].mean(1)<PLANE)&np.all(alpha[faces]>.25,axis=1)
        mids=mapping['skin_face_ids'];take=chosen[mids]
        donor=mapping['source_uv_corners'][take];recipient=top['render_uv'][top['render_triangles'][mids[take]]]
        errors=[]
        for w in [[1/3]*3,[.6,.2,.2],[.2,.6,.2],[.2,.2,.6]]:
            a=np.einsum('i,nij->nj',w,donor);b=np.einsum('i,nij->nj',w,recipient)
            errors.append(abs((bilinear_sample(after,a)-bilinear_sample(before,a))-(bilinear_sample(after,b)-bilinear_sample(before,b))))
        mirror_error=stats(np.concatenate(errors))
        checks['bilateral_actual_uv_correction_agrees_with_quantization']=bool(mirror_error['count']>0 and mirror_error['mean']<.5 and mirror_error['p95']<1 and mirror_error['max']<3)
        support_record={'path':str(Path(support_path).relative_to(ROOT)),'sha256':sha(support_path),'surface_vertices':len(support['l2_ids']),'declared_uv_pixels':len(rows)}
    report={'version':18,'status':'pass' if all(checks.values()) else 'rejected','checks':checks,
        'candidate_native_sha256':sha(native_path),'atlas_sha256':sha(atlas_path),'baseline_atlas_sha256':sha(BASE/'skin-reference-v16.png'),
        'changed_skin_texels':int(changed.sum()),'max_rgb_delta':int(abs(after.astype(np.int16)-before.astype(np.int16)).max()),
        'actual_changed_skin_position_bounds_m':{'min':points.min(0).tolist(),'max':points.max(0).tolist()} if len(points) else None,
        'actual_changed_canthus_texels':int(c.sum()),'actual_changed_nose_texels':int(nose.sum()),
        'bilateral_correction_rgb_error':mirror_error,'support':support_record,'audit_script_sha256':sha(Path(__file__)),
        'scope':'Original official material-0 UV inverse mapping on the actual candidate S2 surface, complete oral ring and ear-root UV preservation, exact pixel comparison, and reflected actual UV correction sampling. Eye materials use their separate unchanged atlas. This mechanical report is complemented by independent white-clay/skin visual review.'}
    write(out/'atlas-locality-audit-v18.json',report);return report


def independent_eye_source_measurement(folder,out):
    from refine_eye_position_v14 import uv_point
    observation_path=ROOT/'scripts/data/v18/eye-position/final/source-observations-v18.json'
    observation=read(observation_path)
    assert observation['reference_sha256']==sha(ROOT/'dist/assets/reference.png')
    fit=read(BASE/'fitted.json');top=dict(np.load(SUB/'topology_l2.npz'));S=load_npz(SUB/'stencil_l2.npz')
    before=S@mesh(BASE/'fitted-vertices.bin');after=S@mesh(folder/'fitted-vertices.bin')
    faces=top['render_to_vertex'][top['render_triangles']];rb=RasterBackend();source_rows=np.asarray(observation['profile_iris_rows_y_front_edge_back_edge_px'])
    radius=read(BASE/'eye-appearance-v16.json')['uv_iris_radius'];rows=[]
    specs=[(0,[296,211,350,265]),(1,[198,209,252,263]),(2,[100,207,146,253])]
    data={}
    for stage,v in [('before',before),('after',after)]:
        data[stage]={}
        for vi,box in specs:
            c=crop(fit['cameras'][vi],box,768);scale=768/(box[2]-box[0])
            _,fid,bary=rb.hits(project(v,c),faces,768);valid=fid>=0
            eye=np.zeros(fid.shape,bool);eye[valid]=top['component_id'][faces[fid[valid],0]]==1
            uv=np.zeros((*fid.shape,2));uv[eye]=np.sum(top['render_uv'][top['render_triangles'][fid[eye]]]*bary[eye,:,None],axis=1)
            dist=np.linalg.norm(uv-.5,axis=2)/radius
            samples={}
            for cutoff in [1.,1.03]:
                iris=eye&(dist<=cutoff);ys,xs=np.where(iris);line=[]
                for sy,*_ in source_rows:
                    iy=int(round((sy-box[1])*scale));xx=np.flatnonzero(iris[max(iy-1,0):min(iy+2,768)].any(0))
                    line.append([float(sy),float(box[0]+xx.min()/scale) if len(xx) else None,float(box[0]+xx.max()/scale) if len(xx) else None])
                samples[str(cutoff)]={'visible_iris_rows_px':line,
                    'visible_iris_centroid_px':[float(box[0]+xs.mean()/scale),float(box[1]+ys.mean()/scale)],
                    'visible_iris_area_source_px2':float(iris.sum()/scale**2),'visible_complete_eye_area_source_px2':float(eye.sum()/scale**2)}
            data[stage][str(vi)]=samples
    profile={}
    for cutoff in ['1.0','1.03']:
        a=np.asarray(data['before']['2'][cutoff]['visible_iris_rows_px'],float)
        b=np.asarray(data['after']['2'][cutoff]['visible_iris_rows_px'],float)
        valid0=np.isfinite(a[:,1:]).all(1);valid1=np.isfinite(b[:,1:]).all(1);common=valid0&valid1
        profile[cutoff]={'common_rows_y_px':source_rows[common,0].tolist(),'baseline_missing_rows_y_px':source_rows[~valid0,0].tolist(),
            'before_common_rows_rmse_px':float(np.sqrt(np.mean((a[common,1:]-source_rows[common,1:])**2))),
            'after_common_rows_rmse_px':float(np.sqrt(np.mean((b[common,1:]-source_rows[common,1:])**2))),
            'after_all_visible_rows_rmse_px':float(np.sqrt(np.mean((b[valid1,1:]-source_rows[valid1,1:])**2)))}
    axes0=np.array([uv_point(before,top,i,[.5,.5]) for i in [1,2]])
    axes1=np.array([uv_point(after,top,i,[.5,.5]) for i in [1,2]])
    axis_change=project(axes1,fit['cameras'][0])[:,:2]-project(axes0,fit['cameras'][0])[:,:2]
    target=np.asarray(observation['left_front_original_visible_iris_centre_px'])
    quarter={stage:float(np.linalg.norm(np.asarray(data[stage]['1']['1.03']['visible_iris_centroid_px'])-target)) for stage in ['before','after']}
    checks={'profile_visible_iris_edges_improve_for_both_uv_radius_thresholds':all(v['after_common_rows_rmse_px']<v['before_common_rows_rmse_px'] for v in profile.values()),
        'both_original_front_iris_axes_move_less_than_one_source_pixel':bool(np.linalg.norm(axis_change,axis=1).max()<1.),
        'all_six_original_profile_rows_have_visible_iris_after':all(v[1] is not None for v in data['after']['2']['1.03']['visible_iris_rows_px']),
    }
    result={'version':18,'candidate_native_sha256':sha(folder/'fitted-vertices.bin'),'original_reference_sha256':sha(ROOT/'dist/assets/reference.png'),
        'observation_file':str(observation_path.relative_to(ROOT)),'observation_sha256':sha(observation_path),
        'views':data,'profile_boundary_sensitivity':profile,'front_anatomical_iris_axis_change_px':axis_change.tolist(),
        'left_front_visible_iris_centroid_source_residual_px':quarter,'checks':checks,
        'measurement_policy':'Independent 768px true S2 depth ownership and interpolated official UV, nominal atlas iris radius and 3% limbus sensitivity. Same source rows for before/after; baseline missing row is retained. These are fitting observations with source uncertainty, not held-out or full-photo pixel identity. The fixed-camera complete-globe solution improves profile boundaries while left-front visible-centroid residual increases; this tradeoff is not suppressed.'}
    write(out/'eye-position-independent-source-audit-v18.json',result);return result


def appearance_audit(folder,atlas_path,out,review_path=None):
    data=ROOT/'scripts/data/v18';base=mesh(BASE/'fitted-vertices.bin');base_bind=mesh(BASE/'fitted-displacement.bin')
    expected,expected_bind=base.copy(),base_bind.copy();claimed=np.zeros(len(base),bool);checks={};parts={}
    model=np.load(ROOT/'.work/refine-v10/gnm_web_arrays.npz');c,n=anatomical_domains(base)
    for name in ['canthus','nose','eye-position']:
        proposal=data/name/'final';v=mesh(proposal/'fitted-vertices.bin');b=mesh(proposal/'fitted-displacement.bin')
        support=np.any(v!=base,axis=1)|np.any(b!=base_bind,axis=1)
        allowed=(c&(model['component_id']==0)) if name=='canthus' else (n&(model['component_id']==0)) if name=='nose' else np.isin(model['component_id'],[1,2])
        checks[name+'_actual_support_matches_independent_anatomy']=bool(np.any(support) and not np.any(support&~allowed))
        checks[name+'_actual_native_bind_increment_agree']=bool(abs((v-base)-(b-base_bind)).max()<1e-7)
        checks[name+'_actual_support_disjoint_from_other_proposals']=bool(not np.any(support&claimed))
        expected[support],expected_bind[support]=v[support],b[support];claimed|=support
        parts[name]={'native_sha256':sha(proposal/'fitted-vertices.bin'),'bind_sha256':sha(proposal/'fitted-displacement.bin'),'actual_native_or_bind_controls':int(support.sum())}
    checks['actual_merged_native_equals_three_disjoint_proposals']=bool(np.array_equal(expected,mesh(folder/'fitted-vertices.bin')))
    checks['actual_merged_bind_equals_three_disjoint_proposals']=bool(np.array_equal(expected_bind,mesh(folder/'fitted-displacement.bin')))
    checks['actual_merged_atlas_equals_only_nasal_proposal']=sha(atlas_path)==sha(data/'nose/final/skin-subnasal-v18.png')
    atlas=atlas_locality_audit(folder/'fitted-vertices.bin',atlas_path,out,data/'nose/final/atlas-change-mask-v18.npz',data/'nose/final/fitted-vertices.bin')
    checks.update(atlas['checks'])
    measurement=independent_eye_source_measurement(folder,out);checks.update(measurement['checks'])
    fit=read(folder/'fitted.json');old=read(BASE/'fitted.json')
    for k in ['cameras','identity','expression','referencePolicy','referenceFile']:
        checks['original_'+k+'_preserved']=fit[k]==old[k]
    for k in ['eyeTextureFile','eyeStudioTextureFile','eyeAppearanceFile']:
        checks[k+'_preserved']=fit[k]==old[k] and sha(ROOT/'dist/assets'/fit[k])==sha(BASE/old[k])
    manifest=read(BASE/'manifest.json')
    unchanged={n:h for n,h in manifest['source_inputs'].items() if n!='dist/app.js'}
    checks['original_model_uv_reference_and_runtime_modules_unchanged']=all(sha(ROOT/n)==h for n,h in unchanged.items())
    review=read(review_path) if review_path and review_path.exists() else {}
    image_hashes=review.get('reviewed_images',{})
    checks['independent_neutral_visual_review_bound_to_actual_assets']=bool(review.get('status')=='accepted' and review.get('native_sha256')==sha(folder/'fitted-vertices.bin') and review.get('atlas_sha256')==sha(atlas_path) and image_hashes and all((ROOT/n).exists() and sha(ROOT/n)==h for n,h in image_hashes.items()))
    report={'version':18,'status':'pass' if all(checks.values()) else 'pending_visual_review' if [k for k,v in checks.items() if not v]==['independent_neutral_visual_review_bound_to_actual_assets'] else 'rejected','checks':checks,
        'candidate_native_sha256':sha(folder/'fitted-vertices.bin'),'candidate_bind_sha256':sha(folder/'fitted-displacement.bin'),'atlas_sha256':sha(atlas_path),
        'runtime_hashes':{n:sha(ROOT/n) for n in manifest['source_inputs'] if n.startswith('dist/vendor/') or n=='dist/app.js'},
        'audit_script_sha256':sha(Path(__file__)),'parts':parts,'actual_changed_native_or_bind_controls':int(claimed.sum()),
        'atlas_locality':atlas,'eye_source_measurement':measurement,'visual_review':review,
        'scope':'Independent disjoint native/bind and pixel integration, actual official UV ownership on final merged geometry, preserved oral/ear anatomy, original source calibration and current neutral geometry/skin visual review. Blink/gaze behavior is accepted only by the separately current runtime report. No whole-photo pixel identity claim.'}
    write(out/'face-detail-appearance-review-v18.json',report);return report


def geometry_audit(folder, out, allow_eye_position=False):
    before=mesh(BASE/'fitted-vertices.bin');after=mesh(folder/'fitted-vertices.bin')
    old_bind=mesh(BASE/'fitted-displacement.bin');bind=mesh(folder/'fitted-displacement.bin')
    delta=after-before;changed=np.any(delta!=0,axis=1)
    eye_roi,nose_roi=anatomical_domains(before)
    model=np.load(ROOT/'.work/refine-v10/gnm_web_arrays.npz')
    globes=np.isin(model['component_id'],[1,2])
    allowed=eye_roi|nose_roi;allowed[12466:]=False
    if allow_eye_position:allowed|=globes
    mouth=np.load(ROOT/'scripts/data/v13/fairing/lip-rings-final/mouth-ring-grid-v13.npz')['ring_grid'].ravel()
    ears=np.load(ROOT/'scripts/data/v13/fairing/ear-scope/ear-scope-v13.npz')
    baseline_manifest=read(BASE/'manifest.json')
    checks={
        'frozen_v17_baseline_files_unchanged':all(sha(BASE/n)==h for n,h in baseline_manifest['files'].items()),
        'finite_native_and_bind':bool(np.isfinite(after).all() and np.isfinite(bind).all()),
        'same_native_and_bind_increment':bool(np.max(abs(delta-(bind-old_bind)))<1e-7),
        'nonempty_geometry_repair':bool(changed.any()),
        'changed_only_in_independent_canthus_or_nasal_domain':bool(not np.any(changed&~allowed)),
        'all_eleven_mouth_rings_preserved':bool(np.array_equal(before[mouth],after[mouth])),
        'complete_ears_and_root_preserved':bool(np.array_equal(before[ears['native']],after[ears['native']])),
        'neck_chest_and_chin_below_238mm_preserved':bool(np.array_equal(before[before[:,1]<=.238],after[before[:,1]<=.238])),
    }
    if allow_eye_position:
        protected=np.isin(model['component_id'],[3,4,5])
        checks['all_oral_non_skin_components_preserved']=bool(np.array_equal(before[protected],after[protected]))
    else:
        checks['all_non_skin_components_preserved']=bool(np.array_equal(before[12466:],after[12466:]))
    globe_probes={str(c):rigid_globe_probe(before,after,np.flatnonzero(model['component_id']==c)) for c in [1,2]}
    if allow_eye_position:
        checks['both_complete_globes_are_rigid_transforms']=all(r['rigid_fit_residual_mm']['max']<.0002 for r in globe_probes.values())
        positive=np.flatnonzero(model['component_id']==1);negative=np.flatnonzero(model['component_id']==2)
        reflected=before[positive].copy();reflected[:,0]=2*PLANE-reflected[:,0]
        distances,local=cKDTree(before[negative]).query(reflected)
        assert len(np.unique(local))==len(positive) and distances.max()<2e-7, 'Baseline eye mirror map is not a bijection'
        paired=negative[local];reflected=after[positive].copy();reflected[:,0]=2*PLANE-reflected[:,0]
        eye_error=np.linalg.norm(reflected-after[paired],axis=1)*1000
        checks['complete_both_layer_globes_are_mirrored']=bool(eye_error.max()<.0002)
        globe_probes['mirror']={'fixed_baseline_bijection_vertices':len(positive),'final_error_mm':stats(eye_error)}
    landmark_before=np.sum(before[model['landmark_indices']]*model['landmark_weights'][:,:,None],axis=1)
    landmark_after=np.sum(after[model['landmark_indices']]*model['landmark_weights'][:,:,None],axis=1)
    records={};prior_contacts={}
    for level in range(3):
        S=load_npz(SUB/f'stencil_l{level}.npz');top=dict(np.load(SUB/f'topology_l{level}.npz'))
        old,new=S@before,S@after;tri=top['triangles'];tri=tri[np.all(top['component_id'][tri]==0,axis=1)]
        moved=np.linalg.norm(new-old,axis=1)>1e-10;affected=np.any(moved[tri],axis=1)
        n0=np.cross(old[tri[:,1]]-old[tri[:,0]],old[tri[:,2]]-old[tri[:,0]])
        n1=np.cross(new[tri[:,1]]-new[tri[:,0]],new[tri[:,2]]-new[tri[:,0]])
        areas=continuous_triangle_area(old,new,tri[affected])['minimum_area_m2'] if affected.any() else np.array([1.])
        contacts=global_contacts(new,top,out/f'global-contact-l{level}.json')
        prior_path=ROOT/f'scripts/data/v17/validation/global-contact-l{level}.json'
        prior=read(prior_path)['intersections'];prior_contacts[str(level)]={'path':str(prior_path.relative_to(ROOT)),'sha256':sha(prior_path)}
        flips=np.sum(n0*n1,axis=1)<=0
        ratio=np.linalg.norm(n1,axis=1)/np.maximum(np.linalg.norm(n0,axis=1),1e-30)
        records[str(level)]={'skin_triangles':len(tri),'changed_triangles':int(affected.sum()),
            'minimum_continuous_path_area_m2':float(areas.min()),'degenerate_continuous_path_triangles':int((areas<5e-13).sum()),
            'normal_turns_over_90_degrees':int(flips.sum()),'affected_area_ratio':stats(ratio[affected]),
            'global_nonadjacent_contacts':len(contacts),'same_exact_contact_pairs_as_v17':contacts==prior}
        checks[f'l{level}_global_contacts_match_v17_exact_pairs']=contacts==prior
        checks[f'l{level}_continuous_path_nondegenerate']=bool(np.all(areas>=5e-13))
        checks[f'l{level}_no_reversed_triangles']=bool(not flips.any())
        print('geometry level',level,records[str(level)],flush=True)
    mapping=np.load(ROOT/'.work/refine-v7/appearance/symmetry/subdivision-mirror-l2.npz')
    reflect=new[mapping['vertex_pair']].copy();reflect[:,0]=2*PLANE-reflect[:,0]
    error=np.linalg.norm(new-reflect,axis=1)*1000
    support=(np.asarray(abs(S)@changed.astype(float)).ravel()>0)&(top['component_id']==0)
    checks['entire_changed_support_symmetric']=bool(error[support].max(initial=0)<.0001)
    checks['complete_ears_s2_preserved']=bool(np.array_equal(old[ears['l2']],new[ears['l2']]))
    probes=curvature_probes(old,new,top,support,out)
    checks['no_new_isolated_severe_s2_crease']=all(v['new_isolated_severe_crease_edges']==0 for v in probes.values())
    lm_delta=np.linalg.norm(landmark_after-landmark_before,axis=1)
    checks['both_medial_and_lateral_eye_landmarks_preserved']=bool(lm_delta[[36,39,42,45]].max()<1e-10)
    nose_probes,nose_checks=nose_cavity_probes(before,after,old,new,top,out)
    checks.update(nose_checks)
    report={'version':18,'status':'pass' if all(checks.values()) else 'rejected','checks':checks,
        'baseline_native_sha256':sha(BASE/'fitted-vertices.bin'),'candidate_native_sha256':sha(folder/'fitted-vertices.bin'),
        'candidate_bind_sha256':sha(folder/'fitted-displacement.bin'),'audit_script_sha256':sha(Path(__file__)),
        'runtime_hashes':{p:sha(ROOT/p) for p in baseline_manifest['source_inputs'] if p.startswith('dist/vendor/') or p=='dist/app.js'},
        'changed_native_vertices':int(changed.sum()),'changed_canthus_vertices':int((changed&eye_roi).sum()),
        'changed_nose_vertices':int((changed&nose_roi).sum()),'native_change_mm':stats(np.linalg.norm(delta[changed],axis=1)*1000),
        'landmark_changes_mm':np.linalg.norm(landmark_after-landmark_before,axis=1).__mul__(1000).tolist(),
        'same_native_bind_max_error_m':float(np.max(abs(delta-(bind-old_bind)))),
        's2_changed_support_symmetry_mm':stats(error[support]),'levels':records,
        'local_curvature_probes':probes,'complete_globe_rigid_transform_probes':globe_probes,
        'allowed_eye_position_change':allow_eye_position,
        'nasal_outer_shape_and_cavity_probes':nose_probes,
        'historical_contact_provenance':prior_contacts,
        'scope':'Full neutral skin at L0/S1/S2, complete exact baseline contact-pair comparison, linear-path triangle degeneracy, protected anatomy and symmetric changed support. This report alone does not claim texture correctness, blink, gaze or lash clearance.'}
    write(out/'face-detail-geometry-audit-v18.json',report)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--geometry',type=Path,default=BASE)
    p.add_argument('--atlas',type=Path,default=BASE/'skin-reference-v16.png')
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--label',default='baseline-v17')
    p.add_argument('--render',action='store_true')
    p.add_argument('--geometry-audit',action='store_true')
    p.add_argument('--allow-eye-position',action='store_true')
    p.add_argument('--runtime-baseline',type=Path)
    p.add_argument('--runtime-candidate',type=Path)
    p.add_argument('--diagnose-runtime-contacts',action='store_true')
    p.add_argument('--states',nargs='*')
    p.add_argument('--atlas-audit',action='store_true')
    p.add_argument('--atlas-support',type=Path)
    p.add_argument('--appearance-audit',action='store_true')
    p.add_argument('--visual-review',type=Path)
    p.add_argument('--hits',action='store_true')
    a=p.parse_args();a.out=a.out.resolve();a.geometry=a.geometry.resolve();a.atlas=a.atlas.resolve();a.out.mkdir(parents=True,exist_ok=True)
    if a.render: render_evidence(a.geometry/'fitted-vertices.bin',a.atlas,a.out,a.label,a.hits)
    if a.atlas_audit:
        result=atlas_locality_audit(a.geometry/'fitted-vertices.bin',a.atlas,a.out,a.atlas_support.resolve() if a.atlas_support else None)
        print(json.dumps({'status':result['status'],'checks':len(result['checks']),'failed':[k for k,v in result['checks'].items() if not v]},indent=2))
        if result['status']!='pass':raise SystemExit(1)
    if a.appearance_audit:
        result=appearance_audit(a.geometry,a.atlas,a.out,a.visual_review.resolve() if a.visual_review else None)
        print(json.dumps({'status':result['status'],'checks':len(result['checks']),'failed':[k for k,v in result['checks'].items() if not v]},indent=2))
        if result['status'] not in ['pass','pending_visual_review']:raise SystemExit(1)
    if a.geometry_audit:
        result=geometry_audit(a.geometry,a.out,a.allow_eye_position)
        print(json.dumps({'status':result['status'],'checks':len(result['checks']),'failed':[k for k,v in result['checks'].items() if not v]},indent=2))
        if result['status']!='pass':raise SystemExit(1)
    if a.diagnose_runtime_contacts:
        assert a.runtime_baseline and a.runtime_candidate
        diagnose_runtime_contacts(a.runtime_baseline.resolve(),a.runtime_candidate.resolve(),a.out,a.states)
    elif a.runtime_candidate:
        assert a.runtime_baseline, '--runtime-baseline is required'
        result=runtime_audit(a.runtime_baseline.resolve(),a.runtime_candidate.resolve(),a.out,a.allow_eye_position)
        print(json.dumps({'status':result['status'],'checks':len(result['checks']),'failed':[k for k,v in result['checks'].items() if not v]},indent=2))
        if result['status']!='pass':raise SystemExit(1)


if __name__=='__main__':main()

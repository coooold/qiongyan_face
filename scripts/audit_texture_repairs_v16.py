#!/usr/bin/env python3
"""Independent support, preservation and runtime checks for v16 appearances.

The author reports supply declared regions, not pass/fail results. This audit
rebuilds anatomical protection, official UV coverage and actual pixel changes.
It verifies the merged skin against both disjoint proposals and invokes the
production eye-pixel generator for all pupil styles and lighting modes.
"""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import tempfile

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, gaussian_filter
from scipy.sparse import coo_matrix, load_npz
from scipy.sparse.csgraph import connected_components, dijkstra

from raster_backend import RasterBackend

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'scripts/data/v16'
BASE = DATA/'baseline-v15'
SUB = ROOT/'.work/refine-v2/subdivision'


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def rgb(path):
    return np.asarray(Image.open(path).convert('RGB'))


def stats(values):
    values = np.asarray(values, float)
    return {'count': int(values.size), 'mean': float(values.mean()) if values.size else 0.,
        'rms': float(np.sqrt(np.mean(values*values))) if values.size else 0.,
        'p95': float(np.percentile(values,95)) if values.size else 0.,
        'max': float(values.max()) if values.size else 0.}


def sample(atlas, uv):
    h,w = atlas.shape[:2]
    x = np.clip(uv[:,0]*(w-1), 0, w-1)
    y = np.clip((1-uv[:,1])*(h-1), 0, h-1)
    x0,y0 = np.floor(x).astype(int),np.floor(y).astype(int)
    x1,y1 = np.minimum(x0+1,w-1),np.minimum(y0+1,h-1)
    fx,fy = (x-x0)[:,None],(y-y0)[:,None]
    return (atlas[y0,x0]*(1-fx)*(1-fy)+atlas[y0,x1]*fx*(1-fy)+
            atlas[y1,x0]*(1-fx)*fy+atlas[y1,x1]*fx*fy)


def polygon_mask(points, polygon):
    # Independent crossing-number implementation on the declared ear root.
    x,y = points[:,0],points[:,1]
    crossings = np.zeros(len(points),np.uint16)
    for j in range(len(polygon)):
        p,q = polygon[j],polygon[(j+1)%len(polygon)]
        if p[1] == q[1]:
            continue
        between = (p[1] > y) != (q[1] > y)
        x_at_y = p[0]+(y-p[1])*(q[0]-p[0])/(q[1]-p[1])
        crossings += (between & (x < x_at_y)).astype(np.uint16)
    return crossings % 2 == 1


def visual_attestation(area, required_assets, path, checks):
    evidence = read(path).get(area,{}) if path.exists() else {}
    files = evidence.get('reviewed_assets',{})
    current = all(files.get(str(p.relative_to(ROOT))) == sha(p) for p in required_assets)
    images = evidence.get('reviewed_images',{})
    images_current = bool(images) and all((ROOT/p).exists() and sha(ROOT/p) == value for p,value in images.items())
    checks['independent_final_visual_review_bound_to_current_files'] = bool(evidence.get('status') == 'accepted' and current and images_current)
    return evidence


def baseline_guards(checks):
    manifest = read(BASE/'manifest.json')
    checks['frozen_published_v15_baseline_unchanged'] = all(sha(BASE/name) == value for name,value in manifest['files'].items())
    paths = ['dist/assets/gnm_head_uvs.bin','dist/assets/gnm_head_web.bin.gz','dist/vendor/EyeAppearance.js']
    source = {}
    for name in paths:
        content = subprocess.run(['git','show',manifest['sourceCommit']+':'+name],cwd=ROOT,check=True,capture_output=True).stdout
        source[name] = hashlib.sha256(content).hexdigest()
    checks['official_model_uv_and_eye_generator_unchanged'] = all(sha(ROOT/name) == value for name,value in source.items())
    return source


def skin_proposal(folder, name, support_name, baseline):
    pixels = rgb(folder/name)
    support = np.load(folder/support_name)
    rows,cols = support['rows'].astype(int),support['cols'].astype(int)
    alpha = support['alpha']
    allowed = np.zeros(baseline.shape[:2],bool)
    allowed[rows[alpha>0],cols[alpha>0]] = True
    changed = np.any(pixels != baseline,axis=2)
    return pixels,support,allowed,changed


def audit_scalp(args):
    checks = {}
    inputs = [args.geometry/'fitted-vertices.bin',args.merged_skin,
        args.scalp_dir/'skin-reference-v16.png',args.scalp_dir/'scalp-support-v16.npz',
        args.scalp_dir/'scalp-surface-support-v16.npz',args.eyes_dir/'skin-innerlid-v16.png',args.eyes_dir/'innerlid-support-v16.npz']
    input_hashes = {str(p):sha(p) for p in inputs}
    source_hashes = baseline_guards(checks)
    before_path = BASE/'skin-reference-v15.png'
    before = rgb(before_path)
    after,support,allowed,changed = skin_proposal(args.scalp_dir,'skin-reference-v16.png','scalp-support-v16.npz',before)
    author = read(args.scalp_dir/'scalp-appearance-v16.json')
    surface = np.load(args.scalp_dir/'scalp-surface-support-v16.npz')
    native_path = args.geometry/'fitted-vertices.bin'
    native = np.fromfile(native_path,'<f4').reshape(-1,3)
    stencil = load_npz(SUB/'stencil_l2.npz')
    top,top0 = dict(np.load(SUB/'topology_l2.npz')),dict(np.load(SUB/'topology_l0.npz'))
    vertices = np.asarray(stencil@native,np.float32)
    mapping_path = ROOT/'.work/refine-v7/appearance/symmetry/subdivision-mirror-l2.npz'
    mirror = np.load(mapping_path)
    pairs,npairs = mirror['vertex_pair'],mirror['native_pair']
    face = top['render_to_vertex'][top['render_triangles']]
    skin = top['render_triangle_material'] == 0
    native_uv = np.zeros((len(native),2))
    native_uv[top0['render_to_vertex']] = top0['render_uv']
    native_uv[6128:12256] = native_uv[npairs[6128:12256]]
    canonical_uv = stencil@native_uv
    raw_pinna = polygon_mask(canonical_uv,np.asarray(author['pinna_root_uv'])) & (top['component_id']==0)
    raw_pinna |= raw_pinna[pairs]
    sf = face[skin]
    edges = np.unique(np.sort(np.concatenate([sf[:,[0,1]],sf[:,[1,2]],sf[:,[2,0]]]),axis=1),axis=0)
    lengths = np.linalg.norm(vertices[edges[:,0]]-vertices[edges[:,1]],axis=1)
    graph = coo_matrix((np.r_[lengths,lengths],(np.r_[edges[:,0],edges[:,1]],np.r_[edges[:,1],edges[:,0]])),shape=(len(vertices),len(vertices))).tocsr()
    # A UV crossing test alone admits two small central nape islands caused
    # by native seam-chart averaging. Keep the two anatomical pinna components,
    # identified on the actual connected surface, before any distance dilation.
    inside_edges = edges[np.all(raw_pinna[edges],axis=1)]
    inside_graph = coo_matrix((np.ones(len(inside_edges)*2),(np.r_[inside_edges[:,0],inside_edges[:,1]],np.r_[inside_edges[:,1],inside_edges[:,0]])),shape=(len(vertices),len(vertices))).tocsr()
    _,component = connected_components(inside_graph,directed=False)
    candidates = np.flatnonzero(raw_pinna)
    plane = float(surface['symmetry_plane'])
    selected_components = []
    for side in [-1,1]:
        ids = candidates[(vertices[candidates,0]-plane)*side > .05]
        labels,counts = np.unique(component[ids],return_counts=True)
        selected_components.append(labels[np.argmax(counts)])
    pinna = raw_pinna & np.isin(component,selected_components)
    checks['exactly_two_lateral_anatomical_pinna_components'] = len(set(selected_components))==2 and np.all(np.abs(vertices[pinna,0]-plane)>.05)
    distances = dijkstra(graph,directed=False,indices=np.flatnonzero(pinna),min_only=True)
    distances = np.minimum(distances,distances[pairs])
    protected = pinna | (distances <= .0006000001)
    checks['pinna_core_reconstructed_from_declared_actual_root_uv'] = np.array_equal(np.flatnonzero(pinna),surface['pinna_core_l2'])
    checks['six_tenths_mm_root_protection_reconstructed'] = np.array_equal(np.flatnonzero(protected),surface['protected_pinna_l2'])
    rb = RasterBackend()
    protected_uv = rb.uv_mask(top['render_uv'],top['render_triangles'][skin & np.any(protected[face],axis=1)],len(before))
    checks['reconstructed_entire_pinna_and_root_uv_byte_identical'] = np.array_equal(after[protected_uv],before[protected_uv])
    pr,pc = support['protected_pinna_rows'],support['protected_pinna_cols']
    checks['author_protected_uv_pixels_byte_identical'] = np.array_equal(after[pr,pc],before[pr,pc])
    checks['no_changes_outside_scalp_proposal_support'] = not np.any(changed & ~allowed)
    checks['nonempty_scalp_repair'] = bool(changed.any())
    checks['finite_bounded_scalp_alpha'] = np.isfinite(support['alpha']).all() and np.all((support['alpha']>0)&(support['alpha']<=1.000001))
    checks['final_surface_bake_hash_current'] = author['geometry_sha256'] == sha(native_path)
    checks['baseline_and_scalp_proposal_hashes_current'] = author['baseline_atlas_sha256'] == sha(before_path) and author['output_atlas_sha256'] == sha(args.scalp_dir/'skin-reference-v16.png')
    checks['all_declared_scalp_texels_inside_eighteen_mm'] = np.all(support['geodesic_distance_mm']<=18.00001)
    rows,cols = support['rows'],support['cols']
    rgb_delta = after[rows,cols].astype(float)-before[rows,cols]
    outer = support['geodesic_distance_mm'] >= 17.5
    outer_change = float(np.abs(rgb_delta[outer]).max(initial=0))
    checks['last_half_mm_join_no_visible_rgb_jump'] = outer_change <= 1
    alpha = np.zeros(len(vertices))
    alpha[surface['l2_ids']] = surface['l2_alpha']
    checks['entire_surface_support_mirror_exact'] = float(np.abs(alpha-alpha[pairs]).max()) < 1e-6
    model = np.load(ROOT/'.work/refine-v10/gnm_web_arrays.npz')
    scalp_region = stencil@((model['region_id']==255)&(model['component_id']==0)).astype(float)
    checks['surface_support_excludes_named_facial_regions'] = bool(np.all(scalp_region[surface['l2_ids']]>=.79999) and np.all(top['component_id'][surface['l2_ids']]==0))
    checks['surface_support_excludes_central_nape_uv_alias'] = bool(np.all(np.abs(vertices[surface['l2_ids'],0]-plane)>.04))
    mids = mirror['skin_face_ids']
    # Inspect barycentric samples across the actual supported triangles, using
    # independent bilinear interpolation of the before/after correction.
    negative = vertices[face,0].mean(1) < float(surface['symmetry_plane'])
    selected = skin & negative & np.all(alpha[face]>.25,axis=1)
    take = selected[mids]
    donor_uv = mirror['source_uv_corners'][take]
    recipient_uv = top['render_uv'][top['render_triangles'][mids[take]]]
    errors = []
    for weight in [[1/3]*3,[.6,.2,.2],[.2,.6,.2],[.2,.2,.6]]:
        u = np.einsum('i,nij->nj',weight,donor_uv)
        v = np.einsum('i,nij->nj',weight,recipient_uv)
        errors.append((sample(after,u)-sample(before,u))-(sample(after,v)-sample(before,v)))
    error = np.concatenate(errors) if errors else np.empty((0,3))
    mirror_error = stats(abs(error))
    checks['actual_atlas_bilateral_correction_matches_within_resampling'] = mirror_error['count']>0 and mirror_error['mean']<.5 and mirror_error['p95']<1 and mirror_error['max']<3
    original_gray,new_gray = before.mean(2,dtype=np.float32),after.mean(2,dtype=np.float32)
    old_hp = original_gray-gaussian_filter(original_gray,1.3)
    new_hp = new_gray-gaussian_filter(new_gray,1.3)
    interior = support['alpha']>.6
    old_rms = float(np.sqrt(np.mean(old_hp[rows[interior],cols[interior]]**2)))
    new_rms = float(np.sqrt(np.mean(new_hp[rows[interior],cols[interior]]**2)))
    hp_delta_rms = float(np.sqrt(np.mean((new_hp[rows[interior],cols[interior]]-old_hp[rows[interior],cols[interior]])**2)))
    ratio = new_rms/max(old_rms,1e-8)
    checks['fine_scale_skin_variation_retained'] = .7<ratio<1.35 and hp_delta_rms<.5
    nose = np.load(ROOT/'scripts/data/v15/nostril/final/nostril-appearance-support-v15.npz')
    checks['entire_v15_nostril_support_byte_identical'] = np.array_equal(after[nose['rows'],nose['cols']],before[nose['rows'],nose['cols']])

    lid,lid_support,lid_allowed,lid_changed = skin_proposal(args.eyes_dir,'skin-innerlid-v16.png','innerlid-support-v16.npz',before)
    merged = rgb(args.merged_skin)
    checks['independent_actual_skin_proposal_changes_disjoint'] = not np.any(changed & lid_changed)
    checks['independent_declared_skin_supports_disjoint'] = not np.any(allowed & lid_allowed)
    expected = before.copy()
    expected[changed] = after[changed]
    expected[lid_changed] = lid[lid_changed]
    checks['merged_skin_exactly_equals_both_local_proposals'] = np.array_equal(expected,merged)
    checks['merged_skin_outside_union_byte_identical'] = np.array_equal(merged[~(allowed|lid_allowed)],before[~(allowed|lid_allowed)])
    checks['merged_pinna_and_root_uv_byte_identical'] = np.array_equal(merged[protected_uv],before[protected_uv])
    checks['merged_nostril_support_byte_identical'] = np.array_equal(merged[nose['rows'],nose['cols']],before[nose['rows'],nose['cols']])
    central_nape = ((np.abs(vertices[:,0]-plane)<.04)&(vertices[:,2]<0)&(vertices[:,1]>.19)&(vertices[:,1]<.37))
    nape_uv = rb.uv_mask(top['render_uv'],top['render_triangles'][skin & np.all(central_nape[face],axis=1)],len(before))
    checks['actual_central_nape_uv_pixels_byte_identical'] = np.array_equal(merged[nape_uv],before[nape_uv])
    review = visual_attestation('scalp',[args.scalp_dir/'skin-reference-v16.png',args.scalp_dir/'scalp-support-v16.npz',args.merged_skin],args.visual_review,checks)
    checks['all_inputs_unchanged_during_audit'] = all(sha(Path(path))==value for path,value in input_hashes.items())
    checks = {k:bool(v) for k,v in checks.items()}
    return {'version':16,'status':'pass' if all(checks.values()) else 'rejected','checks':checks,
        'baseline_atlas_sha256':sha(before_path),'output_atlas_sha256':sha(args.merged_skin),
        'scalp_proposal_sha256':sha(args.scalp_dir/'skin-reference-v16.png'),'innerlid_proposal_sha256':sha(args.eyes_dir/'skin-innerlid-v16.png'),
        'geometry_sha256':sha(native_path),'source_hashes':source_hashes,'audit_script_sha256':sha(Path(__file__)),
        'scalp_changed_texels':int(changed.sum()),'innerlid_changed_texels':int(lid_changed.sum()),
        'merged_changed_texels':int(np.any(merged!=before,axis=2).sum()),
        'reconstructed_protected_pinna_root_texels':int(protected_uv.sum()),
        'rejected_central_uv_alias_pinna_nodes':int((raw_pinna & ~pinna).sum()),
        'central_nape_changed_texels':int(np.any(merged[nape_uv]!=before[nape_uv],axis=1).sum()),
        'changed_protected_pinna_root_texels':int(np.any(merged[protected_uv]!=before[protected_uv],axis=1).sum()),
        'scalp_uv_distance_mm':[float(support['geodesic_distance_mm'].min()),float(support['geodesic_distance_mm'].max())],
        'outer_half_mm_max_rgb_delta':outer_change,'bilateral_atlas_correction_error_rgb':mirror_error,
        'fine_detail':{'definition':'Grayscale high-pass with sigma 1.3 atlas pixels inside alpha > 0.6; records quantization effects, not exact grain identity.',
            'before_rms':old_rms,'after_rms':new_rms,'rms_ratio':ratio,'correction_highpass_rms':hp_delta_rms},
        'visual_review':review,'scope':'Independent pinna/root geodesic reconstruction and UV coverage; exact proposal/union pixel checks; original nostril support, bilateral correction and fine-scale skin variation. Local geometry validation is a separate report.'}


NODE_EYE_AUDIT = r'''
import fs from 'node:fs';
import {pathToFileURL} from 'node:url';
import {createHash} from 'node:crypto';
const request=JSON.parse(fs.readFileSync(0,'utf8'));
const {generateEyePixels}=await import(pathToFileURL(request.module));
const metadata=request.metadata,[width,height]=metadata.size;
const pixels=name=>({width,height,data:new Uint8ClampedArray(fs.readFileSync(request.folder+'/'+name+'.rgba'))});
const oldReference=pixels('old-reference'),oldStudio=pixels('old-studio'),newReference=pixels('new-reference'),newStudio=pixels('new-studio');
const sha=x=>createHash('sha256').update(x).digest('hex');
const sources=[oldReference,oldStudio,newReference,newStudio],hashes=sources.map(x=>sha(x.data));
const protectedPixel=new Uint8Array(width*height),scleraPixel=new Uint8Array(width*height);
for(let y=0;y<height;y++)for(let x=0;x<width;x++){
 const rho=Math.hypot((x/(width-1)-metadata.uv_center[0])/metadata.uv_iris_radius,(y/(height-1)-(1-metadata.uv_center[1]))/metadata.uv_iris_radius);
 protectedPixel[y*width+x]=rho<=1.06;scleraPixel[y*width+x]=rho>=1.04;
}
const variants=[];
for(const mode of ['reference','studio'])for(const pupilType of ['reference','round','vertical','horizontal'])
 for(const pupilScale of pupilType==='reference'?[1]:[.6,1,1.6])for(const irisColor of ['reference','#65774f']){
  const oldSource=mode==='reference'?oldReference:oldStudio,newSource=mode==='reference'?newReference:newStudio;
  const options={pupilType,pupilScale,irisColor};
  const before=generateEyePixels(oldSource,options,metadata,oldStudio),after=generateEyePixels(newSource,options,metadata,newStudio);
  let changedProtected=0,changedSclera=0;
  for(let p=0;p<width*height;p++){
   let protectedChanged=false,scleraChanged=false;
   for(let c=0;c<4;c++){
    protectedChanged||=before.data[p*4+c]!==after.data[p*4+c];
    scleraChanged||=after.data[p*4+c]!==newSource.data[p*4+c];
   }
   if(protectedPixel[p]&&protectedChanged)changedProtected++;
   if(scleraPixel[p]&&scleraChanged)changedSclera++;
  }
  variants.push({mode,...options,changed_protected_pixels:changedProtected,changed_sclera_pixels:changedSclera});
 }
const exactDefaultReference=sha(generateEyePixels(newReference,{},metadata,newStudio).data)===sha(newReference.data);
const exactDefaultStudio=sha(generateEyePixels(newStudio,{},metadata,newStudio).data)===sha(newStudio.data);
console.log(JSON.stringify({variants,exactDefaultReference,exactDefaultStudio,sourcePixelsUnmodified:sources.every((x,i)=>sha(x.data)===hashes[i])}));
'''


def audit_innerlid(args, checks):
    folder = args.eyes_dir
    before = rgb(BASE/'skin-reference-v15.png')
    after,support,allowed,changed = skin_proposal(folder,'skin-innerlid-v16.png','innerlid-support-v16.npz',before)
    author = read(folder/'innerlid-appearance-v16.json')
    native = np.fromfile(args.geometry/'fitted-vertices.bin','<f4').reshape(-1,3)
    old_native = np.fromfile(BASE/'fitted-vertices.bin','<f4').reshape(-1,3)
    stencil = load_npz(SUB/'stencil_l2.npz')
    top = dict(np.load(SUB/'topology_l2.npz'))
    model = np.load(ROOT/'.work/refine-v10/gnm_web_arrays.npz')
    vertices = np.asarray(stencil@native,np.float32)
    triangles = top['triangles']
    normals = np.zeros_like(vertices)
    face_normals = np.cross(vertices[triangles[:,1]]-vertices[triangles[:,0]],vertices[triangles[:,2]]-vertices[triangles[:,0]])
    for corner in range(3):
        np.add.at(normals,triangles[:,corner],face_normals)
    normals /= np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-15)
    faces = top['render_to_vertex'][top['render_triangles']]
    skin = top['render_triangle_material']==0
    records_path = ROOT/'.work/v15/lashes/root-bindings.json'
    records = read(records_path)
    canthi = np.sum(native[model['landmark_indices'][[42,45]]]*model['landmark_weights'][[42,45],:,None],axis=1)
    curves = {}
    for name in ['upper','lower']:
        points = np.asarray([np.asarray(row['weights'])@native[row['indices']] for row in records if row['arc']=='positive_'+name])
        points = np.vstack([points,canthi])
        curves[name] = points[np.argsort(points[:,0])]
        checks['innerlid_'+name+'_root_curve_matches_actual_lash_bindings'] = np.max(abs(curves[name]-support[name+'_lash_root_curve']))<1e-9
    plane = read(BASE/'fitted.json')['referencePolicy']['symmetryPlaneXMetres']

    def anatomical_distances(points):
        x = plane+abs(points[:,0]-plane)
        upper,lower = curves['upper'],curves['lower']
        uy,uz = np.interp(x,upper[:,0],upper[:,1]),np.interp(x,upper[:,0],upper[:,2])
        ly,lz = np.interp(x,lower[:,0],lower[:,1]),np.interp(x,lower[:,0],lower[:,2])
        fraction = np.clip((points[:,1]-ly)/np.maximum(uy-ly,.002),0,1)
        setback = lz*(1-fraction)+uz*fraction-points[:,2]
        inward = np.minimum(uy-points[:,1],points[:,1]-ly)
        left,right = max(upper[0,0],lower[0,0]),min(upper[-1,0],lower[-1,0])
        inside_x = (x>left)&(x<right)
        return x,setback,inward,inside_x

    rb = RasterBackend()
    # Reconstruct from ALL actual skin triangles, rather than trusting the
    # proposal's point coordinates or face ownership records.
    points_map,_,valid = rb.uv_surface(vertices,normals,faces[skin],top['render_uv'],top['render_triangles'][skin],len(before))
    rows,cols = support['rows'],support['cols']
    points = points_map[rows,cols].copy()
    del points_map
    checks['innerlid_declared_texels_reconstruct_actual_skin_surface'] = np.all(valid[rows,cols]) and float(np.max(abs(points-support['surface_positions_m'])))<2e-7
    x,setback,inward,inside_x = anatomical_distances(points)
    local = (abs(points[:,1]-.296)<.0180001)&(points[:,2]>.0799999)&(points[:,2]<.1190001)
    checks['innerlid_every_texel_behind_and_inside_real_lash_roots'] = np.all(setback>.0004499) and np.all(inward>.0003499) and np.all(inside_x) and np.all(local)
    checks['innerlid_recorded_distances_independently_reconstructed'] = np.max(abs(setback-support['setback_m']))<2e-7 and np.max(abs(inward-support['interior_distance_m']))<2e-7
    checks['innerlid_only_skin_material_faces'] = np.all(skin[support['actual_skin_face_ids']]) and np.all(skin[support['protected_outer_face_ids']])
    checks['innerlid_finite_nonzero_bounded_alpha'] = np.isfinite(support['alpha']).all() and np.all((support['alpha']>0)&(support['alpha']<=1))
    checks['innerlid_proposal_changes_only_declared_uv_support'] = not np.any(changed&~allowed)
    checks['innerlid_recorded_changes_match_actual_pixels'] = np.array_equal(changed[rows,cols],support['changed'])
    pr,pc = support['protected_outer_rows'],support['protected_outer_cols']
    checks['innerlid_declared_exterior_lid_eyeliner_pixels_byte_identical'] = np.array_equal(after[pr,pc],before[pr,pc])
    # A broader exterior neighborhood independently guards the visible skin
    # and lash-root surface, using the anatomical hard exclusions only.
    vx,vs,vi,vinside = anatomical_distances(vertices)
    exterior_near = (vx>.012)&(vx<.055)&(abs(vertices[:,1]-.296)<.022)&(vertices[:,2]>.09)&(top['component_id']==0)
    exterior = exterior_near & ((vs<=.00045)|(vi<=.00035)|~vinside)
    exterior_uv = rb.uv_mask(top['render_uv'],top['render_triangles'][skin & np.all(exterior[faces],axis=1)],len(before))
    checks['innerlid_independently_rebuilt_outer_surface_byte_identical'] = np.array_equal(after[exterior_uv],before[exterior_uv])
    contributors = support['native_contributors']
    checks['innerlid_all_native_support_unchanged_by_ear_refinement'] = np.array_equal(native[contributors],old_native[contributors])
    reconstructed = vertices[support['all_l2_ids']]
    checks['innerlid_l2_geometry_records_match_current_model'] = np.max(abs(reconstructed-support['l2_positions_m']))<2e-7
    core = support['alpha']>.98
    values = after[rows[core],cols[core]].astype(float)
    checks['innerlid_repaired_core_is_warm_dark_skin_not_sclera'] = len(values)>0 and np.all(values[:,0]>values[:,1]+15) and np.all(values[:,1]>=values[:,2]) and np.max(values)<180 and np.min(values)>40
    checks['innerlid_baseline_and_proposal_hashes_current'] = author['baseline_atlas_sha256']==sha(BASE/'skin-reference-v15.png') and author['output_atlas_sha256']==sha(folder/'skin-innerlid-v16.png')
    checks['innerlid_nonempty_bounded_repair'] = bool(changed.any()) and int(changed.sum())<100000
    return {'baseline_atlas_sha256':sha(BASE/'skin-reference-v15.png'),'output_atlas_sha256':sha(folder/'skin-innerlid-v16.png'),
        'support_sha256':sha(folder/'innerlid-support-v16.npz'),'root_binding_sha256':sha(records_path),
        'changed_texels':int(changed.sum()),'declared_support_texels':int(allowed.sum()),
        'independently_protected_outer_texels':int(exterior_uv.sum()),'protected_outer_changed_texels':int(np.any(after[exterior_uv]!=before[exterior_uv],axis=1).sum()),
        'setback_mm':[float(setback.min()*1000),float(setback.max()*1000)],
        'inside_lash_curve_mm':[float(inward.min()*1000),float(inward.max()*1000)],
        'anatomical_surface_bounds_m':[points.min(0).tolist(),points.max(0).tolist()],
        'complete_repair_rgb_min':values.min(0).tolist(),'complete_repair_rgb_max':values.max(0).tolist()}


def audit_sclera(args):
    checks = {}
    source_hashes = baseline_guards(checks)
    folder = args.eyes_dir
    inputs = [args.geometry/'fitted-vertices.bin']+[folder/name for name in [
        'eye-reference-v16.png','eye-studio-v16.png','eye-appearance-v16.json','sclera-support-v16.npz',
        'skin-innerlid-v16.png','innerlid-support-v16.npz']]
    input_hashes = {str(p):sha(p) for p in inputs}
    meta,old_meta = read(folder/'eye-appearance-v16.json'),read(BASE/'eye-appearance-v14.json')
    support = np.load(folder/'sclera-support-v16.npz')
    author = read(folder/'sclera-appearance-v16.json')
    h,w = meta['size'][1],meta['size'][0]
    gy,gx = np.indices((h,w),dtype=float)
    rho = np.hypot((gx/(w-1)-meta['uv_center'][0])/meta['uv_iris_radius'],(gy/(h-1)-(1-meta['uv_center'][1]))/meta['uv_iris_radius'])
    protected = rho<=1.06
    top = dict(np.load(SUB/'topology_l2.npz'))
    rb = RasterBackend()
    official = rb.uv_mask(top['render_uv'],top['render_triangles'][np.isin(top['render_triangle_material'],[4,5,6])],w)
    padding = binary_dilation(official,iterations=8)&~official
    allowed = (official|padding)&~protected
    core = official&(rho>=1.18)
    checks['atlas_size_matches_metadata'] = h==w==1024
    checks['iris_pupil_limbus_mask_independently_reconstructed'] = np.array_equal(protected,support['protected'])
    checks['official_uv_coverage_independently_reconstructed'] = np.array_equal(official,support['official_eye_uv'])
    checks['eight_pixel_filter_padding_independently_reconstructed'] = np.array_equal(padding,support['filter_padding'])
    checks['entire_sclera_supported_outside_protected_ring'] = np.array_equal(allowed,support['support']) and np.all(support['alpha'][core]>=.999999)
    checks['finite_bounded_alpha_and_correct_radius'] = np.isfinite(support['alpha']).all() and np.all((support['alpha']>=0)&(support['alpha']<=1)) and float(np.max(np.abs(rho-support['rho'])))<1e-6
    keys = ['size','uv_center','uv_iris_radius','source_iris_diameter_px','source_iris_diameter_uncertainty_px',
        'sampled_iris_circles_px','apply_to_gnm_material_ids','eye_component_ids','source_pupil_outer_ratio',
        'procedural_pupil_radius_ratio','pupil_rgb','iris_median_rgb','limbal_ring_rgb','reference_catchlight_components',
        'reference_catchlight','studio_catchlight','color_space','texture_flip_y','vertex_colors','geometry_policy',
        'shared_gaze_shift_uv','iris_radius_scale_from_v4']
    checks['all_calibrated_geometry_iris_and_pupil_parameters_unchanged'] = all(meta[k]==old_meta[k] for k in keys)
    checks['metadata_points_to_current_eye_assets'] = meta['reference_texture']=='eye-reference-v16.png' and meta['studio_texture']=='eye-studio-v16.png' and meta['apply_to_gnm_material_ids']==[4,5,6]
    images,parts = {},{}
    required = [folder/'eye-appearance-v16.json',folder/'sclera-support-v16.npz']
    for mode in ['reference','studio']:
        source_path,target_path = BASE/f'eye-{mode}-v14.png',folder/f'eye-{mode}-v16.png'
        before,after = rgb(source_path),rgb(target_path)
        required.append(target_path)
        changed = np.any(after!=before,axis=2)
        values = after[core].astype(float)
        chroma = values.max(1)-values.min(1)
        luminance = values.mean(1)
        checks[mode+'_protected_iris_pupil_limbus_byte_identical'] = np.array_equal(after[protected],before[protected])
        checks[mode+'_outside_declared_eye_support_byte_identical'] = not np.any(changed&~allowed)
        checks[mode+'_changed_mask_matches_actual_pixels'] = np.array_equal(changed,support['changed_'+mode])
        checks[mode+'_warm_neutral_repaired_sclera_without_colored_bands'] = bool(chroma.max()<=10 and np.all(values[:,0]>=values[:,1]) and np.all(values[:,1]>=values[:,2]))
        # Reference mode contains photographic exposure, while studio is an
        # albedo input for physical lighting: it should not bake deep shadows.
        minimum_variation = 1. if mode=='reference' else .1
        checks[mode+'_retains_low_frequency_shading_without_pure_white_fill'] = float(luminance.std())>minimum_variation and float(luminance.min())>100 and float(luminance.max())<240
        checks[mode+'_report_hashes_match_actual_assets'] = author['guards'][mode]['baseline_sha256']==sha(source_path) and author['guards'][mode]['output_sha256']==sha(target_path)
        parts[mode] = {'baseline_sha256':sha(source_path),'output_sha256':sha(target_path),'changed_texels':int(changed.sum()),
            'protected_pixels':int(protected.sum()),'protected_before_sha256':digest(before[protected]),'protected_after_sha256':digest(after[protected]),
            'repaired_sclera_chroma':stats(chroma),'repaired_sclera_luminance':stats(luminance),'luminance_standard_deviation':float(luminance.std())}
        images['old-'+mode],images['new-'+mode] = before,after
    checks['reference_and_studio_keep_distinct_exposure'] = not np.array_equal(images['new-reference'][core],images['new-studio'][core]) and np.mean(images['new-studio'][core])>np.mean(images['new-reference'][core])+20
    checks['original_reference_studio_catchlight_difference_preserved'] = np.array_equal(images['new-reference'][protected].astype(int)-images['new-studio'][protected].astype(int),images['old-reference'][protected].astype(int)-images['old-studio'][protected].astype(int))
    with tempfile.TemporaryDirectory(prefix='gnm-v16-eye-pixel-audit-') as temporary:
        for name,pixels in images.items():
            rgba = np.dstack([pixels,np.full((h,w),255,np.uint8)])
            rgba.tofile(Path(temporary)/(name+'.rgba'))
        request = {'folder':temporary,'module':str(ROOT/'dist/vendor/EyeAppearance.js'),'metadata':meta}
        result = subprocess.run(['node','--input-type=module','-e',NODE_EYE_AUDIT],input=json.dumps(request),text=True,capture_output=True,check=True)
        runtime = json.loads(result.stdout)
    checks['all_pupil_styles_scales_and_tints_preserve_repaired_sclera'] = all(v['changed_sclera_pixels']==0 for v in runtime['variants'])
    checks['generated_iris_and_pupil_results_match_original_exactly'] = all(v['changed_protected_pixels']==0 for v in runtime['variants'])
    checks['default_reference_and_studio_are_exact_current_atlases'] = runtime['exactDefaultReference'] and runtime['exactDefaultStudio']
    checks['runtime_does_not_mutate_source_pixels'] = runtime['sourcePixelsUnmodified']
    baseline_native = np.fromfile(BASE/'fitted-vertices.bin','<f4').reshape(-1,3)
    native_path = args.geometry/'fitted-vertices.bin'
    final_native = np.fromfile(native_path,'<f4').reshape(-1,3)
    model = np.load(ROOT/'.work/refine-v10/gnm_web_arrays.npz')
    eye_ids = np.isin(model['component_id'],[1,2])
    checks['both_complete_eyeballs_exactly_unchanged_in_final_geometry'] = np.array_equal(final_native[eye_ids],baseline_native[eye_ids])
    innerlid = audit_innerlid(args,checks)
    required += [folder/'skin-innerlid-v16.png',folder/'innerlid-support-v16.npz']
    review = visual_attestation('sclera',required,args.visual_review,checks)
    checks['all_inputs_unchanged_during_audit'] = all(sha(Path(path))==value for path,value in input_hashes.items())
    checks = {k:bool(v) for k,v in checks.items()}
    return {'version':16,'status':'pass' if all(checks.values()) else 'rejected','checks':checks,
        'candidate_native_sha256':sha(native_path),'eye_native_sha256':digest(final_native[eye_ids]),
        'metadata_sha256':sha(folder/'eye-appearance-v16.json'),'source_hashes':source_hashes,'audit_script_sha256':sha(Path(__file__)),
        'asset_hashes':{str(p.name):sha(p) for p in required},'parts':parts,'runtime':runtime,'innerlid':innerlid,
        'visual_review':review,'scope':'Independent official UV/radius/padding reconstruction, exact iris/limbus and high-light preservation, complete sclera field and production pupil generator. Inner-lid skin appearance is recorded separately below; final browser shading and actual exported GLB are integration checks.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scalp-dir',type=Path,default=DATA/'scalp/final')
    parser.add_argument('--eyes-dir',type=Path,default=DATA/'sclera/final')
    parser.add_argument('--geometry',type=Path,default=DATA/'integration/final')
    parser.add_argument('--merged-skin',type=Path,default=DATA/'integration/final/skin-reference-v16.png')
    parser.add_argument('--visual-review',type=Path,default=DATA/'validation/texture-visual-review-v16.json')
    parser.add_argument('--out-dir',type=Path,default=DATA/'validation')
    parser.add_argument('--only',choices=['all','scalp','sclera'],default='all')
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True,exist_ok=True)
    rejected = False
    for name,method in [('scalp',audit_scalp),('sclera',audit_sclera)]:
        if args.only not in ['all',name]:
            continue
        result = method(args)
        path = args.out_dir/(name+'-texture-audit-v16.json')
        path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
        failed = [key for key,value in result['checks'].items() if not value]
        print(json.dumps({'report':str(path),'status':result['status'],'checks':len(result['checks']),'failed':failed}),flush=True)
        rejected |= bool(failed)
    if rejected:
        raise SystemExit(1)


if __name__ == '__main__':
    main()

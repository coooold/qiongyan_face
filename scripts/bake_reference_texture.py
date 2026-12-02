#!/usr/bin/env python3
"""Bake six calibrated reference views into the actual GNM skin UV atlas.

This is a visibility-tested surface texture, never a view-facing image plane.
Camera contract: q = vertices @ R.T; x = q.x * scale + tx;
image y = -q.y * scale + ty; larger q.z is nearer the camera.
UV v is bottom-up. PNG rows are top-down (Three.js Texture.flipY=true).
"""
from pathlib import Path
import argparse
import json
import time
import numpy as np
from PIL import Image
from scipy.ndimage import binary_closing, binary_fill_holes, binary_dilation, label, map_coordinates, distance_transform_edt, gaussian_filter
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def barycentric_pixels(p, width, height):
    lo = np.maximum(np.floor(p.min(axis=0)).astype(int), [0, 0])
    hi = np.minimum(np.ceil(p.max(axis=0)).astype(int), [width - 1, height - 1])
    if np.any(hi < lo):
        return None
    x0, y0 = p[0]; x1, y1 = p[1]; x2, y2 = p[2]
    den = (y1-y2)*(x0-x2)+(x2-x1)*(y0-y2)
    if abs(den) < 1e-10:
        return None
    xx, yy = np.meshgrid(np.arange(lo[0], hi[0]+1), np.arange(lo[1], hi[1]+1))
    w0 = ((y1-y2)*(xx-x2)+(x2-x1)*(yy-y2))/den
    w1 = ((y2-y0)*(xx-x2)+(x0-x2)*(yy-y2))/den
    w2 = 1-w0-w1
    m = (w0 >= -1e-5) & (w1 >= -1e-5) & (w2 >= -1e-5)
    if not m.any():
        return None
    return yy[m], xx[m], np.stack([w0[m],w1[m],w2[m]], axis=1).astype(np.float32)


def vertex_normals(v, faces):
    n = np.zeros_like(v)
    fn = np.cross(v[faces[:,1]]-v[faces[:,0]], v[faces[:,2]]-v[faces[:,0]])
    for i in range(3):
        np.add.at(n, faces[:,i], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def depth_buffer(v, faces, r, s, t, backend=None):
    q = v @ r.T
    pixels = np.stack([q[:,0]*s+t[0], -q[:,1]*s+t[1]], axis=1)
    if backend is not None:
        return backend.depth(np.column_stack([pixels,q[:,2]]),faces,512)
    depth = np.full((512,512), -1e8, dtype=np.float32)
    for f in faces:
        rr = barycentric_pixels(pixels[f],512,512)
        if rr is None: continue
        yy,xx,ww = rr
        zz = ww @ q[f,2]
        depth[yy,xx] = np.maximum(depth[yy,xx],zz)
    return depth


def foreground(image):
    a = image.astype(np.float32)
    m = (a.mean(2)<235)&((a[:,:,0]-a[:,:,2]>4)|(a.mean(2)<200))
    m = binary_fill_holes(binary_closing(m,iterations=2))
    lab,_ = label(m); sizes=np.bincount(lab.ravel());sizes[0]=0
    return lab == sizes.argmax()


def landmark_warp(vertices, r, s, trans, observations, view_index):
    """Small local sampling correction; it does not change model geometry."""
    obs=[o for o in observations if o['view']==view_index and min(o.get('axes',[1,1]))>.5]
    detected=[o for o in obs if o.get('kind')!='manual']
    if len(detected)>=8:
        obs=detected
    if len(obs)<4:
        return None,0
    src=[];dst=[]
    for o in obs:
        p=np.sum(vertices[np.array(o['ids'])]*np.array(o['weights'])[:,None],axis=0)@r.T
        xy=np.array([p[0]*s+trans[0],-p[1]*s+trans[1]])
        delta=np.array(o['target'])-xy
        if not np.isfinite(delta).all() or np.linalg.norm(delta)>35: continue
        # Limit warp magnitude to avoid pulling neighboring regions across seams.
        delta*=min(1,12/max(np.linalg.norm(delta),1e-8))
        src.append(xy);dst.append(delta)
    if len(src)<4: return None,0
    src=np.array(src,dtype=np.float32);dst=np.array(dst,dtype=np.float32)
    sigma=25.0
    d2=np.sum((src[:,None]-src[None,:])**2,axis=2)
    kernel=np.exp(-d2/(2*sigma*sigma))
    coeff=np.linalg.solve(kernel+.32*np.eye(len(src)),dst)
    yy,xx=np.indices((512,512));grid=np.stack([xx.ravel(),yy.ravel()],axis=1).astype(np.float32)
    warp=np.empty((len(grid),2),dtype=np.float32)
    for lo in range(0,len(grid),8192):
        g=grid[lo:lo+8192]
        d2=np.sum((g[:,None]-src[None,:])**2,axis=2)
        warp[lo:lo+8192]=np.exp(-d2/(2*sigma*sigma))@coeff
    return warp.reshape(512,512,2),len(src)


def oral_uv_island(uv,skin_uv_faces):
    """GNM skin includes a distinct inner-mouth UV island; never fill it with scalp."""
    ii=np.concatenate([skin_uv_faces[:,0],skin_uv_faces[:,1],skin_uv_faces[:,2]])
    jj=np.concatenate([skin_uv_faces[:,1],skin_uv_faces[:,2],skin_uv_faces[:,0]])
    graph=coo_matrix((np.ones(len(ii),dtype=np.uint8),(ii,jj)),shape=(len(uv),len(uv))).tocsr()
    _,labels=connected_components(graph,directed=False)
    present=np.unique(skin_uv_faces)
    oral_labels=[]
    for k in np.unique(labels[present]):
        vertices=present[labels[present]==k]
        lo=uv[vertices].min(axis=0);hi=uv[vertices].max(axis=0)
        if lo[0]>.84 and lo[1]>.88 and hi[0]-lo[0]<.2 and hi[1]-lo[1]<.15:
            oral_labels.append(k)
    return np.isin(labels[skin_uv_faces[:,0]],oral_labels)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--fit',required=True)
    ap.add_argument('--model',required=True)
    ap.add_argument('--uv',required=True)
    ap.add_argument('--reference',required=True)
    ap.add_argument('--out',required=True)
    ap.add_argument('--size',type=int,default=2048)
    ap.add_argument('--audit-dir')
    ap.add_argument('--observations',help='Optional fitted feature correspondences for small local texture sampling corrections.')
    ap.add_argument('--audit-surface',action='store_true',help='Write the large per-texel surface audit NPZ in addition to the mask.')
    ap.add_argument('--hide-teeth',action='store_true',help='Match neutral browser visibility: omit tooth material1 from depth tests.')
    args=ap.parse_args()
    t0=time.time(); out=Path(args.out); out.parent.mkdir(parents=True,exist_ok=True)
    fit=np.load(args.fit); model=np.load(args.model); uv=np.load(args.uv)
    vertices=fit['vertices'].astype(np.float32)
    rotations=fit['cameras'].astype(np.float32); scales=fit['scales'].astype(np.float32); translations=fit['translations'].astype(np.float32)
    warp_vertices=fit['control_vertices'].astype(np.float32) if 'control_vertices' in fit.files else vertices
    faces=model['triangles'].astype(np.int32)
    depth_faces=faces
    if args.hide_teeth and 'triangle_material' in model.files:
        depth_faces=faces[model['triangle_material']!=1]
    source=uv['uv_source'].astype(np.int32)
    uvtri=uv['uv_triangles'].astype(np.int32)
    skin=(model['triangle_material']==0) if 'triangle_material' in model.files else (model['component_id'][faces[:,0]]==0)
    # Only skin triangles: eyes, teeth and tongue use separate materials/UVs.
    skin_faces=faces[skin]; skin_uv_faces=uvtri[skin]
    normals=vertex_normals(vertices,faces)
    n=args.size
    backend=None
    try:
        from raster_backend import RasterBackend
        backend=RasterBackend()
    except (ImportError,FileNotFoundError):
        pass
    if backend is not None:
        pmap,nmap,valid=backend.uv_surface(vertices,normals,skin_faces,uv['vertex_uvs'],skin_uv_faces,n)
    else:
        uvpx=uv['vertex_uvs'].copy()*[n-1,-(n-1)]+[0,n-1]
        pmap=np.zeros((n,n,3),dtype=np.float32)
        nmap=np.zeros_like(pmap); valid=np.zeros((n,n),dtype=bool)
        for f,uf in zip(skin_faces,skin_uv_faces):
            rr=barycentric_pixels(uvpx[uf],n,n)
            if rr is None: continue
            yy,xx,ww=rr
            pmap[yy,xx]=ww@vertices[f]
            nmap[yy,xx]=ww@normals[f]
            valid[yy,xx]=True
    iy,ix=np.nonzero(valid)
    points=pmap[iy,ix]; ns=nmap[iy,ix]
    ns/=np.maximum(np.linalg.norm(ns,axis=1,keepdims=True),1e-8)
    del pmap,nmap
    oral_triangles=oral_uv_island(uv['vertex_uvs'],skin_uv_faces)
    oral_map=np.zeros((n,n),dtype=bool)
    if oral_triangles.any():
        if backend is not None:
            oral_map=backend.uv_mask(uv['vertex_uvs'],skin_uv_faces[oral_triangles],n)
        else:
            uvpx=uv['vertex_uvs'].copy()*[n-1,-(n-1)]+[0,n-1]
            for tri in skin_uv_faces[oral_triangles]:
                rr=barycentric_pixels(uvpx[tri],n,n)
                if rr is not None:oral_map[rr[0],rr[1]]=True
    oral_points=oral_map[iy,ix]
    colors=np.zeros((len(iy),3),dtype=np.float32)
    weights=np.zeros(len(iy),dtype=np.float32)
    source_count=np.zeros(len(iy),dtype=np.uint8)
    ref=np.array(Image.open(args.reference).convert('RGB'))
    view_stats=[]
    observations=json.loads(Path(args.observations).read_text()) if args.observations else []
    for j in range(6):
        row,col=divmod(j,3)
        im=ref[row*512:(row+1)*512,col*512:(col+1)*512].astype(np.float32)
        mask=foreground(im)
        r=rotations[j]; s=float(scales[j]); trans=translations[j]
        depth=depth_buffer(vertices,depth_faces,r,s,trans,backend)
        q=points@r.T
        xy=np.stack([q[:,0]*s+trans[0],-q[:,1]*s+trans[1]],axis=1)
        coords=[xy[:,1],xy[:,0]]
        view_cos=ns@r[2]
        # The actual renderer uses two-sided inner lips. Their cavity-facing
        # normals must not exclude a depth-visible reference sample.
        view_cos=np.where(oral_points,np.abs(view_cos),view_cos)
        visibility=map_coordinates(depth,coords,order=0,mode='constant',cval=1e8)
        # Three pixel tolerance absorbs numerical silhouette rasterization.
        ok=(view_cos>.12)&(q[:,2]>=visibility-3.0/s)
        warp,warp_count=landmark_warp(warp_vertices,r,s,trans,observations,j)
        sample_xy=xy.copy()
        if warp is not None:
            sample_xy+=np.stack([map_coordinates(warp[:,:,k],coords,order=1,mode='constant',cval=0) for k in range(2)],axis=1)
        coords=[sample_xy[:,1],sample_xy[:,0]]
        ok&=(sample_xy[:,0]>=1)&(sample_xy[:,0]<511)&(sample_xy[:,1]>=1)&(sample_xy[:,1]<440)
        maskval=map_coordinates(mask.astype(np.float32),coords,order=1,mode='constant',cval=0)
        ok&=maskval>.985
        # Do not imprint anti-aliased white background edges from a profile onto
        # the nose, lips or ear. Favor another visible view farther inside its
        # observed silhouette; this is especially useful after shape refinement.
        silhouette_distance=distance_transform_edt(mask).astype(np.float32)
        edge_distance=map_coordinates(silhouette_distance,coords,order=1,mode='constant',cval=0)
        edge_weight=np.clip((edge_distance-1.5)/3.5,0,1)
        edge_weight=edge_weight*edge_weight*(3-2*edge_weight)
        sampled=np.stack([map_coordinates(im[:,:,k],coords,order=1,mode='constant',cval=0) for k in range(3)],axis=1)
        # Morphological silhouette closing can include a thin white background
        # wedge beneath the chin or between ear folds. Reject its actual RGB.
        # A scalp specular highlight may have little red/blue contrast while
        # still being far darker than the white backdrop. Keep those genuine
        # highlights; reject pale anti-aliased background wedges separately.
        mean_rgb=sampled.mean(axis=1)
        ok&=(mean_rgb<216)|((mean_rgb<225)&((sampled[:,0]-sampled[:,2])>16))
        # Small color-balance adjustment reduces discontinuities between sheets.
        skin_mask=mask&(im.mean(2)>110)&(np.arange(512)[:,None]<430)
        median=np.median(im[skin_mask],axis=0)
        if j==0: anchor=median
        sampled+=.4*(anchor-median)
        w=np.maximum(view_cos,0)**6
        w*=edge_weight
        # Front dominates frontal face to preserve symmetric eyeliner and lips.
        if j==0: w*=1.25
        # Fade neck/shoulder samples before the fabric and discontinuous bust crop.
        w*=np.clip((440-sample_xy[:,1])/22,0,1)
        w*=ok
        colors+=sampled*w[:,None]; weights+=w
        source_count+=w>1e-5
        view_stats.append({'view_index':j,'usable_uv_texels':int((w>1e-5).sum()),'skin_median_rgb':median.tolist(),'texture_warp_correspondences':warp_count})
        print('view',j,'texels',view_stats[-1]['usable_uv_texels'],flush=True)
    observed=weights>1e-6
    colors[observed]/=weights[observed,None]
    atlas=np.full((n,n,3),[193,167,158],dtype=np.float32)
    atlas[iy[observed],ix[observed]]=colors[observed]
    observed_map=np.zeros((n,n),dtype=bool);observed_map[iy[observed],ix[observed]]=True
    # Nearest observed texel fills gaps (nape underside and UV boundaries).
    # Fill outside the UV island as well to prevent mipmap seams.
    nearest=distance_transform_edt(~observed_map,return_distances=False,return_indices=True)
    filled=atlas[nearest[0],nearest[1]]
    atlas[~observed_map]=filled[~observed_map]
    # Smoother synthesis only in genuinely unseen areas; observed face unchanged.
    unseen=valid&~observed_map
    if unseen.any():
        smoothed=gaussian_filter(atlas,sigma=(8*n/2048,8*n/2048,0))
        atlas[unseen]=smoothed[unseen]
    oral_stats=None
    if oral_map.any():
        # Fill each oral texel from oral observations only, never from the
        # neighboring scalp island. Deep unseen cavity uses a measured lip-seam
        # color; this fill is explicitly not a measured interior reconstruction.
        seam=ref[328:334,252:304].reshape(-1,3)
        oral_fill=np.percentile(seam,15,axis=0).astype(np.float32)
        yy,xx=np.nonzero(oral_map);pad=max(4,n//512)
        y0=max(0,yy.min()-pad);y1=min(n,yy.max()+pad+1);x0=max(0,xx.min()-pad);x1=min(n,xx.max()+pad+1)
        local_oral=oral_map[y0:y1,x0:x1];local_obs=observed_map[y0:y1,x0:x1]&local_oral
        local=atlas[y0:y1,x0:x1]
        if local_obs.any():
            dist,near=distance_transform_edt(~local_obs,return_indices=True)
            nearest_color=local[near[0],near[1]]
            mix=np.clip(dist/(.01*n),0,1)[...,None]
            filled=nearest_color*(1-mix)+oral_fill*mix
        else:filled=np.broadcast_to(oral_fill,local.shape)
        replace=local_oral&~local_obs
        local[replace]=filled[replace]
        padding=binary_dilation(local_oral,iterations=pad)&~local_oral&~valid[y0:y1,x0:x1]
        local[padding]=filled[padding]
        oral_stats={'uv_texels':int(local_oral.sum()),'directly_observed_texels':int(local_obs.sum()),'unseen_fill_rgb':oral_fill.tolist(),'method':'Two-sided depth-visible reference sampling for inner lips; unseen UVs filled from oral observations and measured lip-seam color, not neighboring scalp.'}
    # The sheet stops at a clothed bust while GNM extends farther down the neck.
    # Fade that unsupported extension to an even, reference-derived skin color.
    # Lighting at render time supplies its form, without stretched fabric pixels.
    front_y=-(points@rotations[0][1])*float(scales[0])+translations[0,1]
    neck_mix=np.clip((front_y-415)/65,0,1).astype(np.float32)
    neck_rgb=np.array([193,166,158],dtype=np.float32)
    atlas[iy,ix]=atlas[iy,ix]*(1-neck_mix[:,None])+neck_rgb*neck_mix[:,None]
    image=Image.fromarray(np.clip(atlas,0,255).astype(np.uint8))
    if out.suffix.lower() in ('.jpg','.jpeg'):
        image.save(out,quality=95,subsampling=0,optimize=True)
    else: image.save(out,optimize=True)
    stats={'source_image':'reference.png','method':'six-view visibility-tested orthographic projection into official GNM skin UVs','texture_size':[n,n],'skin_uv_texels':int(valid.sum()),'observed_texels':int(observed.sum()),'coverage_fraction':float(observed.sum()/valid.sum()),'unobserved_texels_filled':int(unseen.sum()),'garment_cutoff_y':440,'views':view_stats,'duration_seconds':round(time.time()-t0,2),'color_space':'sRGB','png_rows':'top-down','three_texture_flip_y':True,'texture_alignment':'Local smooth image-coordinate corrections from fitted feature pairs; geometry unchanged. Landmark input shifts capped at12px.','neck_extension_fill':{'front_projected_y_start':415,'front_projected_y_end':480,'rgb':[193,166,158]},'limitations':['Reference images contain baked lighting; this is an approximate albedo.','Unobserved skin uses neighboring colors; unsupported lower neck fades to uniform RGB193/166/158.','Coverage is geometric texture coverage, not an identity or pixel-match accuracy score.']}
    stats['baked_surface_vertex_count']=int(len(vertices))
    stats['baked_surface_triangle_count']=int(len(faces))
    stats['source_resolution_note']='Increasing atlas size improves interpolation and UV boundary sampling; it adds no photographic detail beyond the supplied512px views.'
    stats['inner_mouth_uv']=oral_stats
    stats['neutral_teeth_hidden_for_visibility']=bool(args.hide_teeth)
    stats['source_silhouette_feather_px']=[1.5,5.0]
    out.with_suffix('.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2))
    if args.audit_dir:
        audit=Path(args.audit_dir);audit.mkdir(parents=True,exist_ok=True)
        Image.fromarray((observed_map*255).astype(np.uint8)).save(audit/'uv_observed.png')
        if args.audit_surface:
            np.savez_compressed(audit/'bake_surface.npz',uv_rows=iy,uv_cols=ix,positions=points,normals=ns,colors=colors,observed=observed,weights=weights,source_count=source_count)
    print(json.dumps(stats),flush=True)


if __name__=='__main__':
    main()

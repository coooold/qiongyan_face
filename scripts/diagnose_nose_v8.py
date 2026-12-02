#!/usr/bin/env python3
"""Render the actual L2 nose in fitted reference crops and fixed shape views.

The same image windows/cameras are retained for every candidate. This script
does not infer underside anatomy from painted nostril shadows or modify a mesh.
"""
from pathlib import Path
import argparse,json,hashlib,sys
import numpy as np
from scipy.sparse import load_npz
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from raster_backend import RasterBackend

def normals(v,tri):
    n=np.zeros_like(v);fn=np.cross(v[tri[:,1]]-v[tri[:,0]],v[tri[:,2]]-v[tri[:,0]])
    for k in range(3):np.add.at(n,tri[:,k],fn)
    return n/np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-20)

def shader(projected,faces,n,R,size,backend,mode='neutral'):
    pp=projected.copy();pp[:,:2]+=.5
    _,hit,bary=backend.hits(pp,faces,size);valid=hit>=0;nn=np.sum(n[faces[hit[valid]]]*bary[valid,:,None],axis=1)
    nn/=np.maximum(np.linalg.norm(nn,axis=1,keepdims=True),1e-20)
    nn=nn@np.array(R).T;nn[nn[:,2]<0]*=-1
    if mode=='neutral':value=.24+.76*np.maximum(nn[:,2],0)
    else:
        l=np.array([-.65,.35,.68]);l/=np.linalg.norm(l);r=l.copy();r[0]*=-1
        value=.28+.36*np.maximum(nn@l,0)+.36*np.maximum(nn@r,0)
    rgb=np.full((size,size,3),244,np.uint8);rgb[valid]=np.clip(235*value[:,None],0,255)
    return Image.fromarray(rgb),hit,bary

def montage(images,labels,columns,cell=320):
    header=26;rows=(len(images)+columns-1)//columns
    out=Image.new('RGB',(columns*cell,rows*(cell+header)),'#e9e7e3');d=ImageDraw.Draw(out)
    for i,(image,label)in enumerate(zip(images,labels)):
        row,col=divmod(i,columns);d.text((col*cell+7,row*(cell+header)+7),label,fill='#20272d')
        out.paste(image.resize((cell,cell),Image.Resampling.LANCZOS),(col*cell,row*(cell+header)+header))
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--vertices',default=str(ROOT/'scripts/data/v8/baseline-v7/fitted-vertices.bin'))
    p.add_argument('--out',required=True);p.add_argument('--cameras',help='Frozen diagnostic camera JSON; otherwise define from v7')
    a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    basefile=ROOT/'scripts/data/v8/baseline-v7/fitted-vertices.bin';basecoarse=np.fromfile(basefile,np.float32).reshape(-1,3)
    coarse=np.fromfile(a.vertices,np.float32).reshape(-1,3);S=load_npz(ROOT/'.work/refine-v2/subdivision/stencil_l2.npz')
    top=np.load(ROOT/'.work/refine-v2/subdivision/topology_l2.npz');v=np.asarray(S@coarse,np.float32);base=np.asarray(S@basecoarse,np.float32)
    tri=top['triangles'];faces=top['render_to_vertex'][top['render_triangles']];n=normals(v,tri)
    fit=json.loads((ROOT/'scripts/data/v8/baseline-v7/fitted.json').read_text());backend=RasterBackend()
    reference=Image.open(ROOT/'dist/assets/reference.png').convert('RGB');texture=np.asarray(Image.open(ROOT/'dist/assets/skin-reference-v6.png').convert('RGB'))
    eye=np.asarray(Image.open(ROOT/'dist/assets/eye-reference-v4.png').convert('RGB'))
    size=400
    if a.cameras:camera_data=json.loads(Path(a.cameras).read_text())
    else:
        photos=[]
        # This lower-nose box is selected only on the immutable v7 surface.
        roi=(abs(base[:,0])<.022)&(base[:,1]>.247)&(base[:,1]<.283)&(base[:,2]>.114)&(top['component_id']==0)
        for vi in [0,1,2,4,5]:
            c=fit['cameras'][vi];R=np.array(c['R']);q=base[roi]@R.T;px=q[:,0]*c['scale']+c['tx'];py=-q[:,1]*c['scale']+c['ty']
            center=np.array([.5*(px.min()+px.max()),.5*(py.min()+py.max())]);width=94
            photos.append({'view':vi,'name':c['name'],'crop_xywh':[float(center[0]-width/2),float(center[1]-width/2),width,width],'R':c['R'],'scale':c['scale'],'tx':c['tx'],'ty':c['ty']})
        fixed=[]
        for name,direction in [('front',[0,0,1]),('under-30',[0,-.5,.8660254]),('under-60',[0,-.8660254,.5]),('under-left',[-.5,-.5,.7071068]),('under-right',[.5,-.5,.7071068]),('side',[1,0,0])]:
            z=np.array(direction,float);z/=np.linalg.norm(z);x=np.cross([0,1,0],z);x/=np.linalg.norm(x);y=np.cross(z,x);R=np.stack([x,y,z]);target=np.array([-.0003,.260,.131]);q=R@target;scale=size/.057
            fixed.append({'name':name,'R':R.tolist(),'direction':z.tolist(),'target':target.tolist(),'scale':scale,'tx':size/2-q[0]*scale,'ty':size/2+q[1]*scale})
        camera_data={'size':size,'photos':photos,'fixed':fixed,'scope':'Fixed v7 lower-nose crops; geometry and fitted photograph cameras unchanged. Underside views are shape inspection, not extra photographic observations.'}
    images=[];labels=[];photo_images=[];clay_images=[];skin_images=[]
    for c in camera_data['photos']:
        vi=c['view'];row,col=divmod(vi,3);x,y,w,h=c['crop_xywh'];tile=reference.crop((col*512,row*512,(col+1)*512,(row+1)*512))
        photo_images.append(tile.crop((x,y,x+w,y+h)));scale=size/w;R=np.array(c['R']);q=v@R.T
        pp=np.c_[(q[:,0]*c['scale']+c['tx']-x)*scale,(-q[:,1]*c['scale']+c['ty']-y)*scale,q[:,2]]
        clay,_,_=shader(pp,faces,n,R,size,backend,'balanced');clay_images.append(clay)
        skin,_,_=backend.render(pp,faces,top['render_uv'],top['render_triangles'],top['render_triangle_material'],texture,eye,size)
        skin_images.append(Image.fromarray(skin))
    for group,name in [(photo_images,'reference'),(skin_images,'actual L2 texture'),(clay_images,'actual L2 clay')]:
        images.extend(group);labels.extend([name+' / '+c['name']for c in camera_data['photos']])
    montage(images,labels,5).save(out/'nose-reference-comparison.png')
    free=[];labels=[]
    for c in camera_data['fixed']:
        R=np.array(c['R']);q=v@R.T;pp=np.c_[q[:,0]*c['scale']+c['tx'],-q[:,1]*c['scale']+c['ty'],q[:,2]]
        im,hit,bary=shader(pp,faces,n,R,size,backend,'balanced');im.save(out/('nose-'+c['name']+'.png'));free.append(im);labels.append(c['name'])
    montage(free,labels,3,400).save(out/'nose-white-views.png')
    (out/'nose-cameras.json').write_text(json.dumps(camera_data,indent=2)+'\n')
    report={'vertices':a.vertices,'vertices_sha256':hashlib.sha256(Path(a.vertices).read_bytes()).hexdigest(),'baseline_sha256':hashlib.sha256(basefile.read_bytes()).hexdigest(),'surface':'actual L2, area-weighted welded vertex normals, same UV seam positions','files':['nose-reference-comparison.png','nose-white-views.png'],'photographic_views':[0,1,2,4,5],'renderer_modifies_geometry':False,'fitted_photo_cameras_changed':False}
    (out/'nose-render-report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))

if __name__=='__main__':main()

"""Independent numerical and visual audit for a fitted GNM candidate."""
import argparse,json,pathlib
import numpy as np
from PIL import Image,ImageDraw
from scipy.sparse import load_npz
from scipy.ndimage import binary_fill_holes,binary_closing,binary_erosion,label
from scipy.spatial import cKDTree

def main():
    p=argparse.ArgumentParser()
    for n in ['candidate','baseline','model','reference','subdivision','out']:p.add_argument('--'+n,required=True)
    a=p.parse_args();out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=True);cand=pathlib.Path(a.candidate);old=pathlib.Path(a.baseline);sp=pathlib.Path(a.subdivision);d=np.load(a.model)
    fit=json.load(open(cand/'fitted.json'));oldfit=json.load(open(old/'fitted.json'));v=np.fromfile(cand/'fitted-vertices.bin',np.float32).reshape(-1,3).astype(float);base=np.fromfile(cand/'native-vertices.bin',np.float32).reshape(-1,3).astype(float);oldv=np.fromfile(old/'fitted-vertices.bin',np.float32).reshape(-1,3).astype(float);disp=np.fromfile(cand/'fitted-displacement.bin',np.float32).reshape(-1,3);obs=json.load(open(cand/'observations.json'));image=Image.open(a.reference).convert('RGB');ims=np.array(image).astype(float)
    def project(v,c):q=v@np.array(c['R']).T;return q[:,:2]*[c['scale'],-c['scale']]+[c['tx'],c['ty']]
    trees=[]
    for vi in range(6):
        row,col=divmod(vi,3);im=ims[row*512:(row+1)*512,col*512:(col+1)*512];m=(im.mean(2)<235)&((im[:,:,0]-im[:,:,2]>4)|(im.mean(2)<200));m=binary_fill_holes(binary_closing(m,iterations=1));lab,_=label(m);size=np.bincount(lab.ravel());size[0]=0;m=lab==size.argmax();yy,xx=np.where(m&~binary_erosion(m));k=(yy>=20)&(yy<=435);trees.append(cKDTree(np.c_[xx[k],yy[k]]))
    report={'displacement_mm':{},'levels':{}};length=np.linalg.norm(disp,axis=1)*1000
    report['displacement_mm']={'median':float(np.median(length)),'p95':float(np.percentile(length,95)),'max':float(length.max()),'skin_median':float(np.median(length[:12466]))}
    surfaces={}
    for level in [0,1,2]:
        if level:
            S=load_npz(sp/f'stencil_l{level}.npz');top=np.load(sp/f'topology_l{level}.npz');vv=S@v;bb=S@base;ov=S@oldv;tri=top['triangles'];comp=top['component_id'];material=top['triangle_material']
        else:vv=v;bb=base;ov=oldv;tri=d['triangles'];comp=d['component_id'];material=d['material_id'][tri[:,0]]
        skin=tri[np.all(comp[tri]==0,axis=1)];na=np.cross(bb[skin[:,1]]-bb[skin[:,0]],bb[skin[:,2]]-bb[skin[:,0]]);nb=np.cross(vv[skin[:,1]]-vv[skin[:,0]],vv[skin[:,2]]-vv[skin[:,0]]);aa=np.linalg.norm(na,axis=1);ab=np.linalg.norm(nb,axis=1);dot=np.einsum('ij,ij->i',na,nb);ratio=ab/np.maximum(aa,1e-20)
        metric={'skin_triangles':len(skin),'flipped_vs_native_parameter_surface':int((dot<0).sum()),'degenerate_skin_triangles':int((ab<1e-12).sum()),'area_ratio_min':float(ratio.min()),'area_ratio_p01':float(np.percentile(ratio,1)),'finite':bool(np.isfinite(vv).all())}
        edges=np.unique(np.sort(np.concatenate([skin[:,[0,1]],skin[:,[1,2]],skin[:,[2,0]]]),axis=1),axis=0);contours=[];err=[];old_err=[]
        for vi,c in enumerate(fit['cameras']):
            pp=project(vv,c);ep=pp[edges];op=project(ov,oldfit['cameras'][vi])[edges];points=[];oldpoints=[]
            for yy in range(44,429,2):
                for endpoints,where in [(ep,points),(op,oldpoints)]:
                    q=np.where(((endpoints[:,0,1]<=yy)&(endpoints[:,1,1]>yy))|((endpoints[:,1,1]<=yy)&(endpoints[:,0,1]>yy)))[0]
                    if len(q):
                        t=(yy-endpoints[q,0,1])/(endpoints[q,1,1]-endpoints[q,0,1]);xx=endpoints[q,0,0]+t*(endpoints[q,1,0]-endpoints[q,0,0]);where.extend([[xx.min(),yy],[xx.max(),yy]])
            points=np.array(points);oldpoints=np.array(oldpoints);err.extend(trees[vi].query(points)[0]);old_err.extend(trees[vi].query(oldpoints)[0]);contours.append((points,oldpoints))
        metric['uniform_contour_samples']=len(err);metric['uniform_contour_rmse_px']=float(np.sqrt(np.mean(np.square(err))));metric['baseline_uniform_contour_rmse_px']=float(np.sqrt(np.mean(np.square(old_err))));metric['contour_p95_px']=float(np.percentile(err,95))
        # S1 anchors are explicit weights on native vertices. For S2 evaluate
        # the corresponding original-landmark rows, allowing a direct study of
        # the extra subdivision smoothing (not a refit on changed observations).
        if level in [1,2]:
            e=[]
            for o in obs:
                if 'gnm68' in o:
                    k=o['gnm68'];pt=np.array(d['landmark_weights'][k])@vv[d['landmark_indices'][k]]
                else:
                    # Nonsemantic manual anchors retain their recorded S1
                    # stencil, avoiding a second accidental smoothing.
                    pt=np.array(o['weights'])@v[o['ids']]
                e.append(np.linalg.norm(project(pt[None],fit['cameras'][o['view']])[0]-o['target']))
            metric['landmark_count']=len(e);metric['landmark_rmse_px']=float(np.sqrt(np.mean(np.square(e))))
        report['levels'][str(level)]=metric
        if level==1:surfaces={'vertices':vv,'triangles':tri,'materials':material,'contours':contours}
    (out/'geometry-audit.json').write_text(json.dumps(report,indent=2))
    overlay=image.copy();draw=ImageDraw.Draw(overlay)
    for vi,(points,oldpoints) in enumerate(surfaces['contours']):
        off=np.array([vi%3*512,vi//3*512])
        for pts,color in [(oldpoints,'#ff8b43'),(points,'#00aaff')]:
            for x,y in pts+off:draw.ellipse((x-.8,y-.8,x+.8,y+.8),fill=color)
        for o in obs:
            if o['view']!=vi:continue
            pt=np.array(o['weights'])@v[o['ids']];pix=project(pt[None],fit['cameras'][vi])[0]+off;tar=np.array(o['target'])+off;draw.line([tuple(pix),tuple(tar)],fill='#e3007a',width=1)
    overlay.save(out/'before-after-overlay.png')
    # A clay render independently reveals geometry bumps that a low fitting
    # residual or a projected photograph can conceal.
    canvas=Image.new('RGB',(1536,1024),(244,246,249));dr=ImageDraw.Draw(canvas);vv=surfaces['vertices'];tri=surfaces['triangles'];material=surfaces['materials'];palette=np.array([[188,177,171],[235,229,217],[184,110,106],[177,92,88],[230,230,222],[92,79,55],[28,26,24]],float)
    normal=np.cross(vv[tri[:,1]]-vv[tri[:,0]],vv[tri[:,2]]-vv[tri[:,0]]);normal/=np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-20)
    for vi,c in enumerate(fit['cameras']):
        R=np.array(c['R']);q=vv@R.T;pix=project(vv,c)+[vi%3*512,vi//3*512];nn=normal@R.T;light=np.array([-.35,.55,.76]);light/=np.linalg.norm(light);intensity=.53+.47*np.maximum(nn@light,0);color=np.clip(palette[material]*intensity[:,None],0,255).astype(np.uint8);order=np.argsort(q[tri,2].mean(1))
        for j in order:
            if nn[j,2]<-.03:continue
            pts=pix[tri[j]]
            if pts[:,1].max()<vi//3*512 or pts[:,1].min()>(vi//3+1)*512:continue
            dr.polygon([tuple(x) for x in pts],fill=tuple(color[j]))
    canvas.save(out/'clay-six-views.png')
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()

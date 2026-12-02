import sys,json,hashlib,inspect
from pathlib import Path
import numpy as np
from scipy.sparse import load_npz
from scipy.spatial import cKDTree
sys.path.insert(0,'scripts')
import refine_cheek_perioral as f
from raster_backend import RasterBackend
from refine_neck_chest import ramp
p=Path('scripts/data/neck-fairing/baseline-v30'); out=Path('.work/neck-fairing/candidate');out.mkdir(parents=True,exist_ok=True)
assert hashlib.sha256((p/'fitted-vertices.bin').read_bytes()).hexdigest() == 'e26f379ef937e847751d9e971d68ee956f0bf5f916c98fb3dc105f1b88250c2c'
assert hashlib.sha256((p/'fitted-displacement.bin').read_bytes()).hexdigest() == '9ce97e1f34ee454fa55e9c33d4b79a312bcb9bf0e02f4c4a6936b7f01340d4f6'
fit=json.loads((p/'fitted.json').read_text(encoding='utf8')); base=np.fromfile(p/'fitted-vertices.bin','<f4').reshape(-1,3).astype(float);bind=np.fromfile(p/'fitted-displacement.bin','<f4').reshape(-1,3).astype(float)
plane=json.loads((Path('dist/assets')/fit['faceSymmetryFile']).read_text(encoding='utf8'))['planeXMetres'];pair=np.load(f.PAIR)['native_pair'].copy();pair[pair<0]=np.flatnonzero(pair<0)
s=load_npz(f.SUB/'stencil_l2.npz'); v=s@base;tri=np.load(f.SUB/'topology_l2.npz')['triangles'];top=np.load(f.SUB/'topology_l0.npz');t0=top['triangles'];fixed=np.load(f.FIXED);protected=np.unique(np.concatenate([fixed[k] for k in ('lip_surface_l2','oral_surface_l2','ear_surface_l2','eyelid_surface_l2','non_skin_surface_l2','nose_surface_l2')]));# Hold the calibrated front neck contour below the red-circle repair.
from refine_neck_chest import project
from scipy.ndimage import binary_erosion
qfront=project(v,fit['cameras'][0]);qfront[:,:2]=2*(qfront[:,:2]+.5)
_,hits,_=RasterBackend().hits(qfront,tri,1024);fg=hits>=0;rim=fg & ~binary_erosion(fg,iterations=2);rim[:690]=False;rim[850:]=False
protected=np.union1d(protected,np.unique(tri[hits[rim]]))
locked=np.unique(s[protected].indices);locked=np.union1d(locked,pair[locked]);mm=base*1000;x=abs(mm[:,0]-plane*1000);y=mm[:,1];z=mm[:,2];guard=ramp(cKDTree(mm[locked]).query(mm)[0]/6);skin=top['component_id']==0
q=np.column_stack([(z+100)*4,(410-y)*4,x]);depth=RasterBackend().depth(q,t0,1024);col,row=np.floor(q[:,:2]).astype(int).clip(0,1023).T;visible=abs(x-depth[row,col])<1.5
w=np.maximum(f.ellipse(z,y,-5,213,24,20), .8*f.ellipse(z,y,17,214,55,39))*guard*skin*visible*ramp((x-25)/8);w=np.minimum(w,w[pair]); namespace=f.__dict__.copy();source=inspect.getsource(f.minimize_bending);assert 'limit = .90*weight[ids]' in source;exec(source.replace('limit = .90*weight[ids]','limit = 1.8*weight[ids]'),namespace);d=namespace['minimize_bending'](mm[:,[1,2,0]],w)
new=base.copy();new[:,0]+=(d-d[pair])/2000
# Fair the rear-facing sheet after the lateral solve, preserving a smooth taper.
m2=new*1000; xx=(m2[:,0]-plane*1000); yy=m2[:,1]; zz=m2[:,2]
q2=np.column_stack([512+xx*4,(410-yy)*4,-zz]);backdepth=RasterBackend().depth(q2,t0,1024);col,row=np.floor(q2[:,:2]).astype(int).clip(0,1023).T
backvisible=abs(-zz-backdepth[row,col])<1.5
wb=.65*f.ellipse(xx,yy,0,213,48,35)*guard*skin*backvisible*ramp((-zz+3)/12);wb=np.minimum(wb,wb[pair])
db=namespace['minimize_bending'](m2,wb);new[:,2]+=(db+db[pair])/2000
new=new.astype('<f4');delta=new.astype(float)-base;nb=(bind+delta).astype('<f4');new.tofile(out/'fitted-vertices.bin');nb.tofile(out/'fitted-displacement.bin')
core=(s@(w>.25))[tri].mean(1)>.4; a=s@base;b=s@new
r={'baseline':fit['modelRevision'],'changedControls':int(np.any(delta!=0,axis=1).sum()),'maxDisplacementMm':float(np.linalg.norm(delta,axis=1).max()*1000),'mirrorErrorMm':float(abs(delta-delta[pair]*[-1,1,1]).max()*1000),'bindErrorMm':float(abs(nb.astype(float)-bind-delta).max()*1000),'normalTurnRmsBeforeAfter':[f.turn_rms(a,tri,core),f.turn_rms(b,tri,core)]};(out/'measurement.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))


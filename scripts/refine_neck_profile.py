"""Fit the anterior left-profile silhouette with a broad, smooth throat section."""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.optimize import LinearConstraint, minimize
from scipy.sparse import load_npz

from refine_neck_chest import ASSETS, ROOT, SUB, PHOTO, RasterBackend, images, project, ramp, read, sha, write

DATA = ROOT/'scripts/data/neck-profile'
BASE = DATA/'baseline-v26'
WORK = ROOT/'.work/neck-profile'
REV = '2026-12-03-smooth-neck-profile-v27'


def throat_section(v, surface, faces, plane):
    # Reconstruct the central section from lateral skin 14 and 22 mm from
    # midline. An even quadratic has a horizontal tangent at the symmetry plane.
    q = surface.copy()*1000
    q[:,0] = (q[:,0]-plane*1000)*4+256
    q[:,1] = (q[:,1]-100)*4
    depth = RasterBackend().depth(q,faces)
    a,b = [gaussian_filter1d((depth[:,256+d*4]+depth[:,256-d*4])/2,4) for d in [14,22]]
    x,y,z = v.T*1000
    radius = abs(x-plane*1000)
    iy = np.clip((y-100)*4,0,370)
    za,zb = [map_coordinates(line,[iy],order=1) for line in [a,b]]
    target = za+(zb-za)*(radius**2-14**2)/(22**2-14**2)
    current = map_coordinates(depth,[iy, np.clip((x-plane*1000)*4+256,0,511)],order=1)
    weight = ramp((23-radius)/10)*ramp((y-113)/19)*ramp((195-y)/16)*ramp((z-30)/17)
    return .001*weight*(target-current)


def curve(v, edges, camera, rows, basis=None):
    q = project(v,camera)
    if basis is not None:
        r = np.array(camera['R'])[:2,2]*[camera['scale'],-camera['scale']]
    result, jac = [], []
    low,high = q[edges,1].min(1),q[edges,1].max(1)
    for row in rows:
        a,b = edges[(low<=row)&(high>row)].T
        t = (row-q[a,1])/(q[b,1]-q[a,1])
        x = q[a,0]+t*(q[b,0]-q[a,0])
        k = x.argmin()
        result.append(x[k])
        if basis is not None:
            i,j = a[k],b[k]
            slope = (q[j,0]-q[i,0])/(q[j,1]-q[i,1])
            jac.append((r[0]-slope*r[1])*((1-t[k])*basis[i]+t[k]*basis[j]))
    return np.array(result),np.array(jac)


def build():
    WORK.mkdir(exist_ok=True)
    release = read(ROOT/'scripts/data/neck-chest/release-v26.json')['sha256']
    for path in [BASE/'fitted.json',BASE/'fitted-vertices.bin',BASE/'fitted-displacement.bin',PHOTO]:
        assert sha(path)==release['dist/assets/'+path.name]
    fit = read(BASE/'fitted.json')
    camera = fit['cameras'][2]
    native = np.fromfile(BASE/fit['verticesFile'],'<f4').reshape(-1,3).astype(float)
    bind = np.fromfile(BASE/fit['displacementFile'],'<f4').reshape(-1,3)
    pair = np.load(ROOT/'scripts/data/v10/ears/final/subdivision-mirror-l2.npz')['native_pair']
    plane = read(ASSETS/fit['faceSymmetryFile'])['planeXMetres']
    s = load_npz(SUB/'stencil_l2.npz')
    faces = np.load(SUB/'topology_l2.npz')['triangles']
    surface = s@native
    fair = throat_section(native,surface,faces,plane)
    fair = (fair+fair[pair])/2
    model = native.copy()
    model[:,2] += fair
    # Broad anterior translation allows the chest to turn forward without a
    # narrow central protrusion. Extend the lowest displacement to the bust cut.
    x,y,z = model.T
    support = ramp((.196-y)/.013)*ramp((z+.004)/.050)*ramp((.083-abs(x-plane))/.045)
    heights = np.array([.078,.095,.104,.112,.118,.125,.133,.143,.155,.168,.181,.193])
    basis = .001*support[:,None]*CubicSpline(heights,np.eye(len(heights)),bc_type='clamped')(
        np.clip(y,heights[0],heights[-1]))
    basis = (basis+basis[pair])/2
    assert (pair[(abs(fair)>0)|(abs(basis).sum(1)>0)]>=0).all()
    # Every triangle of the complete mesh can contribute to the outer edge.
    edges = np.vstack([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]])
    q = project(surface,camera)
    edges = edges[(q[edges,1].min(1)<575)&(q[edges,1].max(1)>378)]
    s_basis = s@basis
    base = s@model
    rows = np.arange(390,493)
    lum = images()[2].min(2).astype(float)
    edge = np.argmax(lum[rows]<232,axis=1)
    left,right = lum[rows,edge-1],lum[rows,edge]
    target = edge-1+(left-232)/(left-right)
    train = rows%2==0
    # The photo ends at the upper chest. Continue its final tangent gently
    # into the cropped bust so a second outward bump cannot form below it.
    extra_rows = np.arange(496,563,4)
    extra_x = target[-1]-8*(1-np.exp(-(extra_rows-rows[-1])/11))
    stations = np.r_[rows[train],extra_rows]
    goals = np.r_[target[train],extra_x]
    coeff = np.zeros(len(heights))
    # With fixed X/Y, the dot product of original and deformed face normals
    # is affine in the Z coefficients. Limit rotation even at the chest turn.
    t = np.load(SUB/'topology_l0.npz')['triangles']
    t = t[(abs(basis[t]).sum((1,2))>0)|(abs(fair[t]).sum(1)>0)]
    i,j,k = t.T
    u,w = native[j]-native[i],native[k]-native[i]
    normal = np.cross(u,w)
    norm2 = (normal**2).sum(1)
    left = (-w[:,1]*normal[:,0]+w[:,0]*normal[:,1])/norm2
    right = (u[:,1]*normal[:,0]-u[:,0]*normal[:,1])/norm2
    linear = left[:,None]*(basis[j]-basis[i])+right[:,None]*(basis[k]-basis[i])
    offset = 1+left*(fair[j]-fair[i])+right*(fair[k]-fair[i])
    for _ in range(8):
        v = base.copy()
        v[:,2] += s_basis@coeff
        px,jac = curve(v,edges,camera,stations,s_basis)
        reg = np.eye(len(coeff))*.18
        design = np.vstack([jac,reg])
        rhs = np.r_[goals-px+jac@coeff,np.zeros(len(coeff))]
        hessian, gradient = design.T@design, design.T@rhs
        constraint = LinearConstraint(linear,.12-offset,np.inf)
        solution = minimize(lambda w: .5*w@hessian@w-gradient@w,coeff,
                            jac=lambda w:hessian@w-gradient,method='SLSQP',
                            bounds=[(-55,55)]*len(coeff),constraints=[constraint],
                            options={'ftol':1e-7,'maxiter':100})
        assert solution.success,solution.message
        coeff += .85*(solution.x-coeff)
    new = model.copy()
    new[:,2] += basis@coeff
    new = new.astype('<f4')
    delta = new-native
    new_bind = (bind+delta).astype('<f4')
    assert np.isfinite(new).all() and np.isfinite(new_bind).all()
    assert np.max(abs((new_bind.astype(float)-bind)-delta))<1e-8
    new.tofile(WORK/fit['verticesFile'])
    new_bind.tofile(WORK/fit['displacementFile'])
    metrics = {}
    for name,v in [('v26',surface),('v27',s@new)]:
        px,_ = curve(v,edges,camera,rows)
        metrics[name] = {}
        for region,mask in [('neck_to_chest',~train),('chest_turn',(~train)&(rows>=465))]:
            metrics[name][region] = float(np.sqrt(np.mean((px[mask]-target[mask])**2)))
        q = v.copy()*1000
        q[:,0]=(q[:,0]-plane*1000)*4+256
        q[:,1]=(q[:,1]-100)*4
        front = RasterBackend().depth(q,faces)
        # Largest forward departure of the throat from a chord spanning 16 mm.
        trace = front[:,256]
        mid = np.arange(4*35,4*73)
        metrics[name]['midline_forward_peak_mm'] = float(np.maximum(0,trace[mid]-(trace[mid-32]+trace[mid+32])/2).max())
        metrics[name]['center_to_10mm_depth_at_y148_mm'] = float(trace[192]-front[192,296])
    assert metrics['v27']['neck_to_chest']<4 and metrics['v27']['chest_turn']<7
    assert metrics['v27']['midline_forward_peak_mm'] < .25
    report = dict(revision=REV,baseline=fit['modelRevision'],metrics=metrics,changed_controls=int(np.any(delta,axis=1).sum()),
                  max_displacement_mm=float(abs(delta).max()*1000),native_sha256=sha(WORK/fit['verticesFile']),bind_sha256=sha(WORK/fit['displacementFile']))
    write(WORK/'neck-profile.json',report)
    print(metrics)


if __name__=='__main__':
    build()

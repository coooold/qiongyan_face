import {Matrix4} from './three.module.js';
import {blockerDistance,blockerTaps,filterTaps,shadowDepthSpan} from './PortraitShadow.js';

// Orthographic light-space depth for the live, indexed GNM surface.
// UV copies share positions and can be rasterized using the render indices.
export class SoftwareHeadShadow {
  constructor(light) {
    this.shadow = light.shadow;
    this.size = this.shadow.mapSize.x;
    this.depth = new Float32Array(this.size * this.size);
    this.fromModel = new Matrix4();
    this.fromClip = new Matrix4();
  }

  update(light, head, camera) {
    const shadow = this.shadow;
    shadow.updateMatrices(light);
    this.fromClip.multiplyMatrices(shadow.matrix, camera.matrixWorld).multiply(camera.projectionMatrixInverse);
    const matrix = new Matrix4().multiplyMatrices(shadow.matrix, head.matrixWorld);
    const position = head.geometry.attributes.position;
    if (this.position === position && this.version === position.version && this.fromModel.equals(matrix)) return;
    this.position = position;
    this.version = position.version;
    this.fromModel.copy(matrix);
    const size = this.size, m = matrix.elements, p = position.array;
    if (this.vertices?.length !== p.length) this.vertices = new Float32Array(p.length);
    const v = this.vertices;
    for (let i = 0; i < p.length; i += 3) {
      const x = p[i], y = p[i+1], z = p[i+2];
      v[i] = (m[0]*x + m[4]*y + m[8]*z + m[12])*size - .5;
      v[i+1] = (m[1]*x + m[5]*y + m[9]*z + m[13])*size - .5;
      v[i+2] = m[2]*x + m[6]*y + m[10]*z + m[14];
    }
    this.depth.fill(1);
    const index = head.geometry.index.array;
    for (let t = 0; t < index.length; t += 3) {
      const a = 3*index[t], b = 3*index[t+1], c = 3*index[t+2];
      const ax = v[a], ay = v[a+1], bx = v[b], by = v[b+1], cx = v[c], cy = v[c+1];
      const xmin = Math.max(0, Math.ceil(Math.min(ax,bx,cx))), xmax = Math.min(size-1, Math.floor(Math.max(ax,bx,cx)));
      const ymin = Math.max(0, Math.ceil(Math.min(ay,by,cy))), ymax = Math.min(size-1, Math.floor(Math.max(ay,by,cy)));
      const area = (by-cy)*(ax-cx) + (cx-bx)*(ay-cy);
      if (xmin > xmax || ymin > ymax || Math.abs(area) < 1e-8) continue;
      const du = (by-cy)/area, dv = (cy-ay)/area;
      for (let y = ymin; y <= ymax; y++) {
        let u = du*(xmin-cx) + (cx-bx)*(y-cy)/area;
        let w = dv*(xmin-cx) + (ax-cx)*(y-cy)/area;
        for (let x = xmin, k = y*size+x; x <= xmax; x++, k++, u += du, w += dv) {
          if (u < 0 || w < 0 || u+w > 1) continue;
          const z = v[c+2] + u*(v[a+2]-v[c+2]) + w*(v[b+2]-v[c+2]);
          if (z >= 0 && z < this.depth[k]) this.depth[k] = z;
        }
      }
    }
  }

  gap(x, y, z, sx, sy, radius, tap) {
    const ix = Math.round(x + radius*tap[0]), iy = Math.round(y + radius*tap[1]);
    if (ix < 0 || iy < 0 || ix >= this.size || iy >= this.size) return 0;
    const plane = Math.max(-.002, Math.min(.002, (ix-x)*sx + (iy-y)*sy));
    return z + plane - this.depth[iy*this.size+ix];
  }

  visibility(clipX, clipY, clipZ, incidence, nx, ny, nz) {
    const m = this.fromClip.elements;
    const iw = 1/(m[3]*clipX + m[7]*clipY + m[11]*clipZ + m[15]);
    const scale = iw*this.size;
    const x = (m[0]*clipX + m[4]*clipY + m[8]*clipZ + m[12])*scale - .5;
    const y = (m[1]*clipX + m[5]*clipY + m[9]*clipZ + m[13])*scale - .5;
    const {camera, bias, normalBias, radius:maxRadius} = this.shadow;
    const texel = (camera.right-camera.left)/this.size;
    const axes = camera.matrixWorld.elements;
    const scaleZ = texel / (shadowDepthSpan*Math.max(.03,incidence));
    const limit = 1/this.size;
    const sx = Math.max(-limit, Math.min(limit,(nx*axes[0]+ny*axes[1]+nz*axes[2])*scaleZ));
    const sy = Math.max(-limit, Math.min(limit,(nx*axes[4]+ny*axes[5]+nz*axes[6])*scaleZ));
    const z = (m[2]*clipX + m[6]*clipY + m[10]*clipZ + m[14])*iw + bias - normalBias*incidence/shadowDepthSpan;
    let gap = 0, blockers = 0;
    for (const tap of blockerTaps) {
      const dz = this.gap(x,y,z,sx,sy,maxRadius,tap);
      if (dz > 0) { gap += dz; blockers++; }
    }
    if (!blockers) return 1;
    const radius = Math.max(1, maxRadius*Math.min(1, gap*shadowDepthSpan/(blockers*blockerDistance)));
    let lit = 0;
    for (const tap of filterTaps) {
      if (this.gap(x,y,z,sx,sy,radius,tap) <= 0) lit++;
    }
    return lit/filterTaps.length;
  }
}

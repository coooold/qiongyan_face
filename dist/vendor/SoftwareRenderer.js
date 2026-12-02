/*
 * Canvas CPU renderer for environments without WebGL.
 * Uses the live GNM mesh, depth buffering and interpolated surface attributes.
 * It is intentionally limited to this workbench's opaque head materials.
 */
import * as THREE from './three.module.js';

const clamp = (x, a = 0, b = 1) => Math.max(a, Math.min(b, x));
const srgbToLinear = new Float32Array(256);
for (let i = 0; i < 256; i++) {
  const x = i / 255;
  srgbToLinear[i] = x <= .04045 ? x / 12.92 : Math.pow((x + .055) / 1.055, 2.4);
}
const toSrgb = new Uint8Array(8192);
for (let i = 0; i < toSrgb.length; i++) {
  const x = i / (toSrgb.length - 1);
  toSrgb[i] = Math.round(255 * (x <= .0031308 ? x * 12.92 : 1.055 * Math.pow(x, 1 / 2.4) - .055));
}
function aces(x) { return clamp((x * (2.51 * x + .03)) / (x * (2.43 * x + .59) + .14)); }
function outputByte(x, exposure) {
  return toSrgb[Math.min(8191, (aces(Math.max(0, x) * exposure) * 8191 + .5) | 0)];
}
function outputLinearByte(x) { return toSrgb[Math.min(8191, Math.max(0, Math.round(x * 8191)))]; }

export class CanvasMeshRenderer {
  constructor() {
    this.domElement = document.createElement('canvas');
    this.domElement.style.width = '100%';
    this.domElement.style.height = '100%';
    this.domElement.style.display = 'block';
    this.context = this.domElement.getContext('2d', { alpha: true });
    if (!this.context) throw new Error('此浏览器无法创建 Canvas2D 渲染上下文。');
    this.isSoftwareRenderer = true;
    this.capabilities = { getMaxAnisotropy: () => 1 };
    this.toneMappingExposure = 1;
    this.outputColorSpace = THREE.SRGBColorSpace;
    this.pixelRatio = 1;
    this.clearColor = new THREE.Color(0xecedf0);
    this.clearAlpha = 0;
    this.textureCache = new WeakMap();
    this.mvp = new THREE.Matrix4();
    this.normalMatrix = new THREE.Matrix3();
    this.info = { render: { calls: 0, triangles: 0 }, memory: { geometries: 1, textures: 0 } };
    this.setSize(640, 480, false);
  }

  setPixelRatio(value) { this.pixelRatio = Math.max(.5, Number(value) || 1); }

  setSize(width, height, updateStyle = true) {
    this.logicalWidth = Math.max(1, width);
    this.logicalHeight = Math.max(1, height);
    // Thin eyelash tubes need subpixel coverage in close-up. Render a larger
    // real-mesh depth buffer and let canvas downsampling antialias the fibers.
    const scale = Math.min(this.detailSampling?Math.max(2,this.pixelRatio):this.pixelRatio,
      (this.detailSampling?1800:800) / Math.max(width, height));
    const w = Math.max(1, Math.round(width * scale));
    const h = Math.max(1, Math.round(height * scale));
    if (this.domElement.width !== w || this.domElement.height !== h || !this.frame) {
      this.domElement.width = w;
      this.domElement.height = h;
      this.frame = this.context.createImageData(w, h);
      this.depth = new Float32Array(w * h);
    }
    if (updateStyle) {
      this.domElement.style.width = width + 'px';
      this.domElement.style.height = height + 'px';
    }
  }

  getSize(target) { return target.set(this.logicalWidth, this.logicalHeight); }
  getDrawingBufferSize(target) { return target.set(this.domElement.width, this.domElement.height); }
  setClearColor(color, alpha = 1) { this.clearColor.set(color); this.clearAlpha = alpha; }
  dispose() { this.frame = null; this.depth = null; }

  _texture(texture) {
    if (!texture?.image) return null;
    const old = this.textureCache.get(texture);
    if (old && old.image === texture.image && old.version === texture.version) return old;
    const image = texture.image;
    const iw = image.naturalWidth || image.videoWidth || image.width;
    const ih = image.naturalHeight || image.videoHeight || image.height;
    if (!iw || !ih) return null;
    const scale = Math.min(1, 2048 / Math.max(iw, ih));
    const width = Math.max(1, Math.round(iw * scale));
    const height = Math.max(1, Math.round(ih * scale));
    const canvas = document.createElement('canvas');
    canvas.width = width; canvas.height = height;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    try {
      ctx.drawImage(image, 0, 0, width, height);
      const data = ctx.getImageData(0, 0, width, height).data;
      const value = { image, version: texture.version, width, height, data, flipY: texture.flipY !== false, srgb: texture.colorSpace === THREE.SRGBColorSpace };
      this.textureCache.set(texture, value);
      this.info.memory.textures++;
      return value;
    } catch {
      return null;
    }
  }

  render(scene, camera) {
    if (!this.frame) return;
    const detailSampling=camera.zoom>=1.6;
    if(detailSampling!==this.detailSampling){
      this.detailSampling=detailSampling;
      this.setSize(this.logicalWidth,this.logicalHeight,false);
    }
    scene.updateMatrixWorld(true);
    camera.updateMatrixWorld(true);
    const width = this.domElement.width, height = this.domElement.height;
    const pixels = this.frame.data, depth = this.depth;
    if (this.clearAlpha === 0) pixels.fill(0);
    else {
      const color = this.clearColor.clone().convertLinearToSRGB();
      const r = Math.round(color.r * 255), g = Math.round(color.g * 255), b = Math.round(color.b * 255), a = Math.round(this.clearAlpha * 255);
      for (let p = 0; p < pixels.length; p += 4) { pixels[p] = r; pixels[p + 1] = g; pixels[p + 2] = b; pixels[p + 3] = a; }
    }
    depth.fill(Infinity);
    const ambient = [0, 0, 0], hemi = [], lights = [], objects = [], lines = [];
    const eye = camera.getWorldDirection(new THREE.Vector3()).negate().normalize();
    scene.traverseVisible(obj => {
      if (obj.isAmbientLight) {
        ambient[0] += obj.color.r * obj.intensity * .24;
        ambient[1] += obj.color.g * obj.intensity * .24;
        ambient[2] += obj.color.b * obj.intensity * .24;
      } else if (obj.isHemisphereLight) {
        const direction = obj.getWorldPosition(new THREE.Vector3()).normalize();
        hemi.push({ x: direction.x, y: direction.y, z: direction.z, sky: obj.color, ground: obj.groundColor, intensity: obj.intensity * .34 });
      } else if (obj.isDirectionalLight) {
        obj.target.updateMatrixWorld();
        const direction = obj.getWorldPosition(new THREE.Vector3()).sub(obj.target.getWorldPosition(new THREE.Vector3())).normalize();
        const half = direction.clone().add(eye).normalize();
        lights.push({ x: direction.x, y: direction.y, z: direction.z, hx: half.x, hy: half.y, hz: half.z, r: obj.color.r, g: obj.color.g, b: obj.color.b, intensity: obj.intensity * .43 });
      } else if (obj.isMesh && (obj.name === 'GNM_Reference_Bald_Head' || obj.userData.headAccessory === true)) objects.push(obj);
      else if (obj.isLineSegments) lines.push(obj);
    });
    if (!lights.length && !hemi.length && ambient[0] === 0) ambient.fill(.8);
    this.info.render.calls = 0; this.info.render.triangles = 0;
    for (const object of objects) this._mesh(object, camera, { width, height, pixels, depth, ambient, hemi, lights, eye });
    for (const object of lines) this._lines(object, camera, { width, height, pixels, depth });
    this.context.putImageData(this.frame, 0, 0);
  }

  _project(object, camera) {
    const geometry = object.geometry, p = geometry.attributes.position;
    const n = geometry.attributes.normal;
    const count = p.count;
    if (!this.screen || this.screen.length < count * 4) this.screen = new Float32Array(count * 4);
    if (!this.normals || this.normals.length < count * 3) this.normals = new Float32Array(count * 3);
    this.mvp.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse).multiply(object.matrixWorld);
    this.normalMatrix.getNormalMatrix(object.matrixWorld);
    const m = this.mvp.elements, nm = this.normalMatrix.elements;
    const screen = this.screen, normals = this.normals;
    const width = this.domElement.width, height = this.domElement.height;
    const pa = p.array, na = n?.array;
    for (let i = 0, j = 0, k = 0; i < count; i++, j += 3, k += 4) {
      const x = pa[j], y = pa[j + 1], z = pa[j + 2];
      const invW = 1 / (m[3] * x + m[7] * y + m[11] * z + m[15]);
      screen[k] = ((m[0] * x + m[4] * y + m[8] * z + m[12]) * invW * .5 + .5) * width;
      screen[k + 1] = (.5 - (m[1] * x + m[5] * y + m[9] * z + m[13]) * invW * .5) * height;
      screen[k + 2] = (m[2] * x + m[6] * y + m[10] * z + m[14]) * invW;
      screen[k + 3] = invW;
      if (na) {
        const nx = na[j], ny = na[j + 1], nz = na[j + 2];
        normals[j] = nm[0] * nx + nm[3] * ny + nm[6] * nz;
        normals[j + 1] = nm[1] * nx + nm[4] * ny + nm[7] * nz;
        normals[j + 2] = nm[2] * nx + nm[5] * ny + nm[8] * nz;
      }
    }
    return { screen, normals };
  }

  _mesh(object, camera, frame) {
    const geometry = object.geometry;
    if (!geometry.attributes.normal) geometry.computeVertexNormals();
    const { screen: s, normals: ns } = this._project(object, camera);
    const edges=object.userData.projectFibers?.(object,camera,this.mvp,s,ns,frame.width,frame.height,frame.eye);
    const firstMaterial=Array.isArray(object.material)?object.material[0]:object.material;
    const fiberShader=firstMaterial?.userData?.softwareColors;
    const colors = fiberShader ? fiberShader(object,ns,frame,camera) : geometry.attributes.color?.array;
    const index = geometry.index?.array;
    const indexCount = index ? index.length : geometry.attributes.position.count;
    const isArray = Array.isArray(object.material);
    const groups = isArray && geometry.groups.length ? geometry.groups : [{ start: 0, count: indexCount, materialIndex: 0 }];
    const { width: w, height: h, pixels, depth, ambient, hemi, lights, eye } = frame;
    const exposure = Number(this.toneMappingExposure) || 1;
    for (const group of groups) {
      const mat = isArray ? object.material[group.materialIndex] : object.material;
      if (!mat || mat.visible === false || mat.opacity === 0) continue;
      const uvs=geometry.attributes.uv?.array;
      const texture = uvs ? this._texture(mat.map) : null;
      const useColor = mat.vertexColors && colors;
      const base = mat.color || new THREE.Color(0xffffff);
      const rough = clamp(mat.roughness ?? .65, .1, 1);
      const specPower = 8 + (1 - rough) * 72;
      const specIntensity = (mat.specularIntensity ?? .3) * (1 - rough * .55) * .16;
      const unlit = mat.isMeshBasicMaterial === true || !!fiberShader;
      const encodeUnlit = mat.toneMapped === false ? outputLinearByte : value => outputByte(value, exposure);
      const end = Math.min(indexCount, group.start + group.count);
      this.info.render.calls++;
      for (let face = group.start; face < end; face += 3) {
        const i0 = index ? index[face] : face, i1 = index ? index[face + 1] : face + 1, i2 = index ? index[face + 2] : face + 2;
        const a = i0 * 4, b = i1 * 4, c = i2 * 4;
        const x0 = s[a], y0 = s[a + 1], z0 = s[a + 2], x1 = s[b], y1 = s[b + 1], z1 = s[b + 2], x2 = s[c], y2 = s[c + 1], z2 = s[c + 2];
        if (Math.min(z0, z1, z2) > 1 || Math.max(z0, z1, z2) < -1 || s[a + 3] <= 0 || s[b + 3] <= 0 || s[c + 3] <= 0) continue;
        const area = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2);
        if (Math.abs(area) < .001) continue;
        if (mat.side === THREE.FrontSide && area >= 0) continue;
        if (mat.side === THREE.BackSide && area < 0) continue;
        const minX = Math.max(0, Math.floor(Math.min(x0, x1, x2))), maxX = Math.min(w - 1, Math.ceil(Math.max(x0, x1, x2)));
        const minY = Math.max(0, Math.floor(Math.min(y0, y1, y2))), maxY = Math.min(h - 1, Math.ceil(Math.max(y0, y1, y2)));
        if (minX > maxX || minY > maxY) continue;
        this.info.render.triangles++;
        const inv = 1 / area, dx0 = (y1 - y2) * inv, dy0 = (x2 - x1) * inv, dx1 = (y2 - y0) * inv, dy1 = (x0 - x2) * inv;
        const n0 = i0 * 3, n1 = i1 * 3, n2 = i2 * 3;
        const u0 = i0 * 2, u1 = i1 * 2, u2 = i2 * 2;
        let row0 = ((y1 - y2) * (minX + .5 - x2) + (x2 - x1) * (minY + .5 - y2)) * inv;
        let row1 = ((y2 - y0) * (minX + .5 - x2) + (x0 - x2) * (minY + .5 - y2)) * inv;
        for (let y = minY; y <= maxY; y++, row0 += dy0, row1 += dy1) {
          let b0 = row0, b1 = row1;
          for (let x = minX, pix = y * w + minX; x <= maxX; x++, pix++, b0 += dx0, b1 += dx1) {
            let b2 = 1 - b0 - b1;
            if (b0 < -.00001 || b1 < -.00001 || b2 < -.00001) continue;
            const z = z0 * b0 + z1 * b1 + z2 * b2;
            if (z >= depth[pix] || z < -1 || z > 1) continue;
            let q0 = b0, q1 = b1, q2 = b2;
            if (!camera.isOrthographicCamera) {
              const iw = b0 * s[a + 3] + b1 * s[b + 3] + b2 * s[c + 3];
              q0 = b0 * s[a + 3] / iw; q1 = b1 * s[b + 3] / iw; q2 = b2 * s[c + 3] / iw;
            }
            let nx = ns[n0] * q0 + ns[n1] * q1 + ns[n2] * q2;
            let ny = ns[n0 + 1] * q0 + ns[n1 + 1] * q1 + ns[n2 + 1] * q2;
            let nz = ns[n0 + 2] * q0 + ns[n1 + 2] * q1 + ns[n2 + 2] * q2;
            let nlen = 1 / Math.sqrt(nx * nx + ny * ny + nz * nz);
            if (mat.side === THREE.DoubleSide && nx * eye.x + ny * eye.y + nz * eye.z < 0) nlen = -nlen;
            nx *= nlen; ny *= nlen; nz *= nlen;
            let r = base.r, g = base.g, bcol = base.b;
            if (texture) {
              let u = clamp(uvs[u0] * q0 + uvs[u1] * q1 + uvs[u2] * q2);
              let v = clamp(uvs[u0 + 1] * q0 + uvs[u1 + 1] * q1 + uvs[u2 + 1] * q2);
              if (texture.flipY) v = 1 - v;
              const tx = Math.min(texture.width - 1, (u * (texture.width - 1) + .5) | 0), ty = Math.min(texture.height - 1, (v * (texture.height - 1) + .5) | 0);
              const tp = (ty * texture.width + tx) * 4, data = texture.data;
              if (texture.srgb) { r *= srgbToLinear[data[tp]]; g *= srgbToLinear[data[tp + 1]]; bcol *= srgbToLinear[data[tp + 2]]; }
              else { r *= data[tp] / 255; g *= data[tp + 1] / 255; bcol *= data[tp + 2] / 255; }
            }
            if (useColor) {
              r *= colors[n0] * q0 + colors[n1] * q1 + colors[n2] * q2;
              g *= colors[n0 + 1] * q0 + colors[n1 + 1] * q1 + colors[n2 + 1] * q2;
              bcol *= colors[n0 + 2] * q0 + colors[n1 + 2] * q1 + colors[n2 + 2] * q2;
            }
            if (unlit) {
              const dp = pix * 4;
              if(edges && mat.transparent){
                const signed=q0*edges[i0]+q1*edges[i1]+q2*edges[i2];
                const extent=q0*Math.abs(edges[i0])+q1*Math.abs(edges[i1])+q2*Math.abs(edges[i2]);
                const coverage=clamp(Math.min(2*extent-1,extent-Math.abs(signed)));
                const behind=(1-coverage)*pixels[dp+3]/255,alpha=coverage+behind;
                if(coverage>0){
                  pixels[dp]=(encodeUnlit(r)*coverage+pixels[dp]*behind)/alpha;
                  pixels[dp+1]=(encodeUnlit(g)*coverage+pixels[dp+1]*behind)/alpha;
                  pixels[dp+2]=(encodeUnlit(bcol)*coverage+pixels[dp+2]*behind)/alpha;
                  pixels[dp+3]=255*alpha;
                }
                continue;
              }
              pixels[dp] = encodeUnlit(r); pixels[dp + 1] = encodeUnlit(g); pixels[dp + 2] = encodeUnlit(bcol);
              pixels[dp + 3] = 255; depth[pix] = z;
              continue;
            }
            let lr = ambient[0], lg = ambient[1], lb = ambient[2], sr = 0, sg = 0, sb = 0;
            for (const light of hemi) {
              const f = clamp((nx * light.x + ny * light.y + nz * light.z) * .5 + .5), k = light.intensity;
              lr += ((1 - f) * light.ground.r + f * light.sky.r) * k;
              lg += ((1 - f) * light.ground.g + f * light.sky.g) * k;
              lb += ((1 - f) * light.ground.b + f * light.sky.b) * k;
            }
            for (const light of lights) {
              const diffuse = Math.max(0, nx * light.x + ny * light.y + nz * light.z) * light.intensity;
              lr += diffuse * light.r; lg += diffuse * light.g; lb += diffuse * light.b;
              const spec = Math.pow(Math.max(0, nx * light.hx + ny * light.hy + nz * light.hz), specPower) * specIntensity * light.intensity;
              sr += spec * light.r; sg += spec * light.g; sb += spec * light.b;
            }
            const dp = pix * 4;
            pixels[dp] = outputByte(r * lr + sr, exposure);
            pixels[dp + 1] = outputByte(g * lg + sg, exposure);
            pixels[dp + 2] = outputByte(bcol * lb + sb, exposure);
            pixels[dp + 3] = 255;
            depth[pix] = z;
          }
        }
      }
    }
  }

  _lines(object, camera, frame) {
    const { screen: s } = this._project(object, camera);
    const index = object.geometry.index?.array;
    const count = index ? index.length : object.geometry.attributes.position.count;
    const mat = object.material;
    if (!mat || mat.visible === false) return;
    const color = mat.color.clone().convertLinearToSRGB();
    const alpha = mat.opacity ?? 1, inv = 1 - alpha;
    const cr = color.r * 255, cg = color.g * 255, cb = color.b * 255;
    const { width: w, height: h, pixels, depth } = frame;
    for (let line = 0; line < count; line += 2) {
      const i0 = (index ? index[line] : line) * 4, i1 = (index ? index[line + 1] : line + 1) * 4;
      const x0 = s[i0], y0 = s[i0 + 1], z0 = s[i0 + 2], x1 = s[i1], y1 = s[i1 + 1], z1 = s[i1 + 2];
      const steps = Math.ceil(Math.max(Math.abs(x1 - x0), Math.abs(y1 - y0)));
      if (!steps || steps > Math.max(w, h) * 2) continue;
      for (let step = 0; step <= steps; step++) {
        const t = step / steps, x = Math.round(x0 + (x1 - x0) * t), y = Math.round(y0 + (y1 - y0) * t);
        if (x < 0 || x >= w || y < 0 || y >= h) continue;
        const pix = y * w + x, z = z0 + (z1 - z0) * t;
        if (z > depth[pix] + .00012 || z < -1 || z > 1) continue;
        const p = pix * 4;
        pixels[p] = pixels[p] * inv + cr * alpha;
        pixels[p + 1] = pixels[p + 1] * inv + cg * alpha;
        pixels[p + 2] = pixels[p + 2] * inv + cb * alpha;
        pixels[p + 3] = 255;
      }
    }
  }
}

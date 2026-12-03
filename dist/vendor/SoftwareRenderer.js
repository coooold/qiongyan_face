/*
 * Canvas CPU renderer for environments without WebGL.
 * Uses the live GNM mesh, depth buffering and interpolated surface attributes.
 * It is intentionally limited to this workbench's opaque head materials.
 */
import * as THREE from './three.module.js';
import {SoftwareHeadShadow} from './SoftwareHeadShadow.js';
import {scatterMix, skinWrap} from './SkinMaterial.js';

const clamp = (x, a = 0, b = 1) => Math.max(a, Math.min(b, x));
const wrapGain = skinWrap.map(w => scatterMix / ((1+w)*(1+w)));
const edgeTolerance = .00001;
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

function sampleReflection({width, height, data, flipY}, u, v, rgb) {
  const xx = clamp(u * width - .5, 0, width - 1);
  const yy = clamp((flipY ? 1 - v : v) * height - .5, 0, height - 1);
  const ix = Math.floor(xx), iy = Math.floor(yy), fx = xx - ix, fy = yy - iy;
  const left = (iy * width + ix) * 4;
  const right = left + (ix < width - 1 ? 4 : 0);
  const dy = iy < height - 1 ? width * 4 : 0;
  for (let k = 0; k < 3; k++) {
    rgb[k] = (srgbToLinear[data[left + k]] * (1 - fx) + srgbToLinear[data[right + k]] * fx) * (1 - fy)
      + (srgbToLinear[data[left + k + dy]] * (1 - fx) + srgbToLinear[data[right + k + dy]] * fx) * fy;
  }
}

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
    this.headShadows = new WeakMap();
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
      if (!old) this.info.memory.textures++;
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
    // Match the WebGL Lambert diffuse response for the neutral portrait rigs.
    // Reference mode retains its original calibration for the mouth and clay.
    const linear = this.toneMapping === THREE.LinearToneMapping;
    const ambientGain = linear ? 1 / Math.PI : .24;
    const hemiGain = linear ? 1 / Math.PI : .34;
    const directGain = linear ? 1 / Math.PI : .43;
    const eye = camera.getWorldDirection(new THREE.Vector3()).negate().normalize();
    scene.traverseVisible(obj => {
      if (obj.isAmbientLight) {
        ambient[0] += obj.color.r * obj.intensity * ambientGain;
        ambient[1] += obj.color.g * obj.intensity * ambientGain;
        ambient[2] += obj.color.b * obj.intensity * ambientGain;
      } else if (obj.isHemisphereLight) {
        const direction = obj.getWorldPosition(new THREE.Vector3()).normalize();
        hemi.push({ x: direction.x, y: direction.y, z: direction.z, sky: obj.color, ground: obj.groundColor, intensity: obj.intensity * hemiGain });
      } else if (obj.isDirectionalLight) {
        obj.target.updateMatrixWorld();
        const direction = obj.getWorldPosition(new THREE.Vector3()).sub(obj.target.getWorldPosition(new THREE.Vector3())).normalize();
        const half = direction.clone().add(eye).normalize();
        lights.push({ source: obj, x: direction.x, y: direction.y, z: direction.z, hx: half.x, hy: half.y, hz: half.z, r: obj.color.r, g: obj.color.g, b: obj.color.b, intensity: obj.intensity, surfaceGain: obj.intensity * directGain });
      } else if (obj.isMesh && (obj.name === 'GNM_Reference_Bald_Head' || obj.userData.headAccessory === true)) objects.push(obj);
      else if (obj.isLineSegments) lines.push(obj);
    });
    const head = objects.find(object => object.name === 'GNM_Reference_Bald_Head' && object.castShadow);
    for (const light of lights) {
      if (!head || !light.source.castShadow) continue;
      let map = this.headShadows.get(light.source);
      if (!map) {
        map = new SoftwareHeadShadow(light.source);
        this.headShadows.set(light.source, map);
      }
      map.update(light.source, head, camera);
      light.shadow = map;
    }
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
    const shadow=object.userData.softwareScalpShadow?.();
    if(shadow?.source)this._mesh(shadow,camera,frame);
    const shadowAlpha=object.softwareAlpha?.(frame.lights);
    const geometry = object.geometry;
    if (!geometry.attributes.normal) geometry.computeVertexNormals();
    const { screen: s, normals: ns } = this._project(object, camera);
    const edges=object.userData.projectFibers?.(object,camera,this.mvp,s,ns,frame.width,frame.height,frame.eye);
    const firstMaterial=Array.isArray(object.material)?object.material[0]:object.material;
    const fibers=firstMaterial?.userData?.prepareFiberColors?.(object,ns,frame,camera);
    const colors = fibers?.colors ?? geometry.attributes.color?.array;
    const index = geometry.index?.array;
    const indexCount = index ? index.length : geometry.attributes.position.count;
    const isArray = Array.isArray(object.material);
    const groups = isArray && geometry.groups.length ? geometry.groups : [{ start: 0, count: indexCount, materialIndex: 0 }];
    const { width: w, height: h, pixels, depth, ambient, hemi, lights, eye } = frame;
    const exposure = Number(this.toneMappingExposure) || 1;
    const encodeLit = this.toneMapping === THREE.LinearToneMapping
      ? value => outputLinearByte(value * exposure)
      : value => outputByte(value, exposure);
    const origin=new THREE.Vector3(), edgeU=new THREE.Vector3(), edgeV=new THREE.Vector3();
    const tangent=new THREE.Vector3(), bitangent=new THREE.Vector3();
    for (const group of groups) {
      const mat = isArray ? object.material[group.materialIndex] : object.material;
      if (!mat || mat.visible === false || mat.opacity === 0) continue;
      const uvs=geometry.attributes.uv?.array;
      const texture = uvs ? this._texture(mat.map) : null;
      const normalMap = uvs ? this._texture(mat.normalMap) : null;
      const roughnessMap = uvs ? this._texture(mat.roughnessMap) : null;
      const skin = normalMap && roughnessMap;
      const f0 = skin ? mat.specularIntensity * ((mat.ior-1)/(mat.ior+1))**2 : 0;
      const blink = mat.blinkAppearance;
      const lid = blink?.weight.value > 0 ? blink.texture.image : null;
      const reflection = uvs ? this._texture(mat.eyeCatchlightMap || mat.emissiveMap) : null;
      const emission = mat.emissive;
      const emissionGain = mat.emissiveIntensity ?? 1;
      const reflectionRGB = reflection ? [0, 0, 0] : null;
      const useColor = mat.vertexColors && colors;
      const base = mat.color || new THREE.Color(0xffffff);
      const rough = clamp(mat.roughness ?? .65, .1, 1);
      const specPower = 8 + (1 - rough) * 72;
      const specIntensity = (mat.specularIntensity ?? .3) * (1 - rough * .55) * .16;
      const unlit = mat.isMeshBasicMaterial === true || !!fibers;
      const encodeUnlit = mat.toneMapped === false ? outputLinearByte : encodeLit;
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
        // Sample at pixel centers. Two barycentric weights can each be
        // -edgeTolerance, extending coverage by up to twice that fraction.
        const left = Math.min(x0, x1, x2), right = Math.max(x0, x1, x2);
        const top = Math.min(y0, y1, y2), bottom = Math.max(y0, y1, y2);
        const padX = 2 * edgeTolerance * (right - left), padY = 2 * edgeTolerance * (bottom - top);
        const minX = Math.max(0, Math.ceil(left - padX - .5)), maxX = Math.min(w - 1, Math.floor(right + padX - .5));
        const minY = Math.max(0, Math.ceil(top - padY - .5)), maxY = Math.min(h - 1, Math.floor(bottom + padY - .5));
        if (minX > maxX || minY > maxY) continue;
        this.info.render.triangles++;
        const inv = 1 / area, dx0 = (y1 - y2) * inv, dy0 = (x2 - x1) * inv, dx1 = (y2 - y0) * inv, dy1 = (x0 - x2) * inv;
        const n0 = i0 * 3, n1 = i1 * 3, n2 = i2 * 3;
        const u0 = i0 * 2, u1 = i1 * 2, u2 = i2 * 2;
        let needsFiberColors=!!fibers,detailGain=0;
        if(skin){
          const du1=uvs[u1]-uvs[u0], dv1=uvs[u1+1]-uvs[u0+1];
          const du2=uvs[u2]-uvs[u0], dv2=uvs[u2+1]-uvs[u0+1];
          const determinant=du1*dv2-du2*dv1;
          if(Math.abs(determinant)>1e-12){
            const position=geometry.attributes.position;
            origin.fromBufferAttribute(position,i0);
            edgeU.fromBufferAttribute(position,i1).sub(origin);
            edgeV.fromBufferAttribute(position,i2).sub(origin);
            const sign=Math.sign(determinant);
            tangent.copy(edgeU).multiplyScalar(dv2*sign).addScaledVector(edgeV,-dv1*sign).transformDirection(object.matrixWorld);
            bitangent.copy(edgeV).multiplyScalar(du1*sign).addScaledVector(edgeU,-du2*sign).transformDirection(object.matrixWorld);
            // The CPU sampler has no hardware mipmaps. Fade unresolved pores.
            const texelsPerPixel=normalMap.width*Math.sqrt(Math.abs(determinant/area));
            detailGain=1/Math.max(1,texelsPerPixel);
          }
        }
        let row0 = ((y1 - y2) * (minX + .5 - x2) + (x2 - x1) * (minY + .5 - y2)) * inv;
        let row1 = ((y2 - y0) * (minX + .5 - x2) + (x0 - x2) * (minY + .5 - y2)) * inv;
        for (let y = minY; y <= maxY; y++, row0 += dy0, row1 += dy1) {
          let b0 = row0, b1 = row1;
          for (let x = minX, pix = y * w + minX; x <= maxX; x++, pix++, b0 += dx0, b1 += dx1) {
            let b2 = 1 - b0 - b1;
            if (b0 < -edgeTolerance || b1 < -edgeTolerance || b2 < -edgeTolerance) continue;
            const z = z0 * b0 + z1 * b1 + z2 * b2;
            if(shadowAlpha){
              // Match only the already visible receiving surface at this pixel.
              if(Math.abs(z-depth[pix])<1e-6 && pixels[4*pix+3]){
                const a=1-clamp(b0*shadowAlpha[i0]+b1*shadowAlpha[i1]+b2*shadowAlpha[i2]);
                const dest=pix*4;
                pixels[dest]*=a;pixels[dest+1]*=a;pixels[dest+2]*=a;
              }
              continue;
            }
            if (z >= depth[pix] || z < -1 || z > 1) continue;
            // Many subpixel fibers never cover a visible sample. Evaluate the
            // original vertex lighting once the first sample passes depth.
            if(needsFiberColors){
              fibers.shadeVertex(i0);fibers.shadeVertex(i1);fibers.shadeVertex(i2);
              needsFiberColors=false;
            }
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
            let u = 0, v = 0;
            if (texture || reflection) {
              u = clamp(uvs[u0] * q0 + uvs[u1] * q1 + uvs[u2] * q2);
              v = clamp(uvs[u0 + 1] * q0 + uvs[u1 + 1] * q1 + uvs[u2 + 1] * q2);
            }
            if (texture) {
              const tx = Math.min(texture.width - 1, (u * (texture.width - 1) + .5) | 0), ty = Math.min(texture.height - 1, ((texture.flipY ? 1 - v : v) * (texture.height - 1) + .5) | 0);
              const tp = (ty * texture.width + tx) * 4, data = texture.data;
              if (texture.srgb) { r *= srgbToLinear[data[tp]]; g *= srgbToLinear[data[tp + 1]]; bcol *= srgbToLinear[data[tp + 2]]; }
              else { r *= data[tp] / 255; g *= data[tp + 1] / 255; bcol *= data[tp + 2] / 255; }
            }
            if (lid) {
              const box = blink.rect, lu = (u-box.x)/box.z, lv = (v-box.y)/box.w;
              if (lu >= 0 && lu < 1 && lv >= 0 && lv < 1) {
                const lx = Math.min(lid.width-1, Math.floor(lu*lid.width));
                const ly = Math.min(lid.height-1, Math.floor((1-lv)*lid.height));
                const p = (ly*lid.width+lx)*4, w = blink.weight.value * lid.data[p+3]/255;
                r += w*(base.r*srgbToLinear[lid.data[p]]-r);
                g += w*(base.g*srgbToLinear[lid.data[p+1]]-g);
                bcol += w*(base.b*srgbToLinear[lid.data[p+2]]-bcol);
              }
            }
            if (useColor) {
              r *= colors[n0] * q0 + colors[n1] * q1 + colors[n2] * q2;
              g *= colors[n0 + 1] * q0 + colors[n1 + 1] * q1 + colors[n2 + 1] * q2;
              bcol *= colors[n0 + 2] * q0 + colors[n1 + 2] * q1 + colors[n2 + 2] * q2;
            }
            let er = 0, eg = 0, eb = 0;
            if (reflection) {
              sampleReflection(reflection, u, v, reflectionRGB);
              er = reflectionRGB[0] * (emission?.r ?? 1) * emissionGain;
              eg = reflectionRGB[1] * (emission?.g ?? 1) * emissionGain;
              eb = reflectionRGB[2] * (emission?.b ?? 1) * emissionGain;
            }
            if (unlit) {
              const dp = pix * 4;
              if(edges && mat.transparent){
                const signed=q0*edges[i0]+q1*edges[i1]+q2*edges[i2];
                const extent=q0*Math.abs(edges[i0])+q1*Math.abs(edges[i1])+q2*Math.abs(edges[i2]);
                const roots=geometry.attributes.rootCoverage?.array;
                const opacity=roots?clamp(q0*roots[i0]+q1*roots[i1]+q2*roots[i2]):1;
                const coverage=mat.defines?.HAIR_EDGE?opacity:
                  opacity*clamp(Math.min(2*extent-1,extent-Math.abs(signed)));
                const behind=(1-coverage)*pixels[dp+3]/255,alpha=coverage+behind;
                if(coverage>0){
                  pixels[dp]=(encodeUnlit(r)*coverage+pixels[dp]*behind)/alpha;
                  pixels[dp+1]=(encodeUnlit(g)*coverage+pixels[dp+1]*behind)/alpha;
                  pixels[dp+2]=(encodeUnlit(bcol)*coverage+pixels[dp+2]*behind)/alpha;
                  pixels[dp+3]=255*alpha;
                }
                continue;
              }
              pixels[dp] = encodeUnlit(r + er); pixels[dp + 1] = encodeUnlit(g + eg); pixels[dp + 2] = encodeUnlit(bcol + eb);
              pixels[dp + 3] = 255; depth[pix] = z;
              continue;
            }
            let lr = ambient[0], lg = ambient[1], lb = ambient[2], sr = 0, sg = 0, sb = 0;
            let sx=nx, sy=ny, sz=nz, alpha2=0;
            if(skin){
              const tx=Math.min(normalMap.width-1,Math.floor(u*normalMap.width));
              const ty=Math.min(normalMap.height-1,Math.floor((1-v)*normalMap.height));
              const offset=4*(ty*normalMap.width+tx);
              const du=(normalMap.data[offset]/127.5-1)*detailGain;
              const dv=(normalMap.data[offset+1]/127.5-1)*detailGain;
              sx+=du*tangent.x+dv*bitangent.x;
              sy+=du*tangent.y+dv*bitangent.y;
              sz+=du*tangent.z+dv*bitangent.z;
              const inv=1/Math.hypot(sx,sy,sz);
              sx*=inv; sy*=inv; sz*=inv;
              // Both linear maps were baked together on the same atlas grid.
              alpha2=Math.max(.08,rough*roughnessMap.data[offset+1]/255)**4;
            }
            for (const light of hemi) {
              const f = clamp((nx * light.x + ny * light.y + nz * light.z) * .5 + .5), k = light.intensity;
              lr += ((1 - f) * light.ground.r + f * light.sky.r) * k;
              lg += ((1 - f) * light.ground.g + f * light.sky.g) * k;
              lb += ((1 - f) * light.ground.b + f * light.sky.b) * k;
            }
            for (const light of lights) {
              const signedIncidence = nx * light.x + ny * light.y + nz * light.z;
              const incidence = Math.max(0, signedIncidence);
              const visible = (incidence > 0 || (skin && signedIncidence > -skinWrap[0])) && object.receiveShadow && light.shadow
                ? light.shadow.visibility(2*(x+.5)/w-1, 1-2*(y+.5)/h, z, incidence, nx, ny, nz) : 1;
              const gain = light.surfaceGain * visible;
              if(skin){
                const nl=Math.max(0,sx*light.x+sy*light.y+sz*light.z);
                const nv=Math.max(.001,sx*eye.x+sy*eye.y+sz*eye.z);
                const nh=clamp(sx*light.hx+sy*light.hy+sz*light.hz);
                const vh=clamp(eye.x*light.hx+eye.y*light.hy+eye.z*light.hz);
                const fresnel=f0+(1-f0)*(1-vh)**5;
                const diffuse=(1-scatterMix)*nl, k=gain*(1-fresnel);
                lr+=k*light.r*(diffuse+wrapGain[0]*Math.max(0,signedIncidence+skinWrap[0]));
                lg+=k*light.g*(diffuse+wrapGain[1]*Math.max(0,signedIncidence+skinWrap[1]));
                lb+=k*light.b*(diffuse+wrapGain[2]*Math.max(0,signedIncidence+skinWrap[2]));
                const den=1+(alpha2-1)*nh*nh;
                const visibility=.5/Math.max(.00001,nl*Math.sqrt(alpha2+(1-alpha2)*nv*nv)
                  +nv*Math.sqrt(alpha2+(1-alpha2)*nl*nl));
                const spec=gain*nl*fresnel*visibility*alpha2/(den*den);
                sr+=spec*light.r; sg+=spec*light.g; sb+=spec*light.b;
                continue;
              }
              const diffuse = incidence * gain;
              lr += diffuse * light.r; lg += diffuse * light.g; lb += diffuse * light.b;
              const spec = Math.pow(Math.max(0, nx * light.hx + ny * light.hy + nz * light.hz), specPower) * specIntensity * gain;
              sr += spec * light.r; sg += spec * light.g; sb += spec * light.b;
            }
            const dp = pix * 4;
            pixels[dp] = encodeLit(r * lr + sr + er);
            pixels[dp + 1] = encodeLit(g * lg + sg + eg);
            pixels[dp + 2] = encodeLit(bcol * lb + sb + eb);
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

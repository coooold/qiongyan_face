/**
 * Source-derived GNM eye appearance, independent of the head/eyelid geometry.
 *
 * The shared atlas must be assigned to GNM materials 4 (sclera), 5 (iris), and
 * 6 (pupil): their official UV charts overlap. Changing only material 6 would
 * leave the original photographed pupil underneath a second procedural pupil.
 *
 * generateEyePixels is deterministic and needs no DOM or WebGL. EyeAppearance
 * wraps the pixels in canvas-backed Three textures, so the software renderer
 * and GLTFExporter can use exactly the same atlas as WebGL.
 */
import {
  CanvasTexture, MeshBasicMaterial, MeshPhysicalMaterial, SRGBColorSpace,
  DoubleSide, LinearFilter, LinearMipmapLinearFilter,
} from './three.core.js';
import {EyeCatchlight, EYE_CATCHLIGHT_TYPES, hasProceduralCatchlight} from './EyeCatchlight.js';

export {hasProceduralCatchlight} from './EyeCatchlight.js';
export {EYE_CATCHLIGHT_GLB_POLICY} from './EyeCatchlight.js';

export const DEFAULT_EYE_OPTIONS = Object.freeze({
  pupilType: 'reference', pupilScale: 1, irisColor: 'reference',
  catchlightType: 'reference', catchlightIntensity: 1, catchlightSize: 1,
});
export const EYE_PUPIL_TYPES = Object.freeze(['reference', 'round', 'vertical', 'horizontal']);
export const EYE_PUPIL_SCALE_RANGE = Object.freeze([.6, 1.6]);
export const EYE_MATERIAL_IDS = Object.freeze([4, 5, 6]);

const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
const smooth = (lo, hi, x) => {
  const t = clamp((x - lo) / (hi - lo), 0, 1);
  return t * t * (3 - 2 * t);
};
const toLinear = value => {
  const c = value / 255;
  return c <= .04045 ? c / 12.92 : ((c + .055) / 1.055) ** 2.4;
};
const fromLinear = value => {
  const c = clamp(value, 0, 1);
  return 255 * (c <= .0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - .055);
};
const luminance = rgb => .2126 * rgb[0] + .7152 * rgb[1] + .0722 * rgb[2];
const finiteRange = (value, low, high) => Number.isFinite(value) ? clamp(value, low, high) : 1;
const identityBasis = [1, 0, 0, 0, 1, 0, 0, 0, 1];

export function normalizeEyeOptions(options = {}) {
  const pupilType = EYE_PUPIL_TYPES.includes(options.pupilType) ? options.pupilType : 'reference';
  let irisColor = options.irisColor;
  if (typeof irisColor !== 'string' || !/^#[\da-f]{6}$/i.test(irisColor)) irisColor = 'reference';
  else irisColor = irisColor.toLowerCase();
  return {pupilType, pupilScale: pupilType === 'reference' ? 1 : finiteRange(options.pupilScale, ...EYE_PUPIL_SCALE_RANGE), irisColor,
    catchlightType: EYE_CATCHLIGHT_TYPES.includes(options.catchlightType) ? options.catchlightType : 'reference',
    catchlightIntensity: finiteRange(options.catchlightIntensity, 0, 1.5),
    catchlightSize: finiteRange(options.catchlightSize, .6, 1.6)};
}

function checkPixels(pixels, name) {
  if (!pixels || !Number.isInteger(pixels.width) || !Number.isInteger(pixels.height)
      || pixels.width < 2 || pixels.height < 2 || !ArrayBuffer.isView(pixels.data)
      || pixels.data.length !== pixels.width * pixels.height * 4) {
    throw new TypeError(`${name} must be {data: RGBA typed array, width, height}`);
  }
}

function rgbAt(pixels, x, y, result) {
  x = clamp(x, 0, pixels.width - 1); y = clamp(y, 0, pixels.height - 1);
  const ix = Math.floor(x), iy = Math.floor(y), fx = x - ix, fy = y - iy;
  const jx = Math.min(ix + 1, pixels.width - 1), jy = Math.min(iy + 1, pixels.height - 1);
  const offsets = [(iy * pixels.width + ix) * 4, (iy * pixels.width + jx) * 4,
    (jy * pixels.width + ix) * 4, (jy * pixels.width + jx) * 4];
  const weights = [(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy];
  for (let k = 0; k < 3; k++) {
    result[k] = 0;
    for (let j = 0; j < 4; j++) result[k] += pixels.data[offsets[j] + k] * weights[j];
  }
  return result;
}

function pupilBoundary(type, scale, cosine, sine, baseRadius) {
  if (type === 'round') return baseRadius * scale;
  // A pointed superellipse is a controllable artistic pupil, not a biological
  // species simulation. Its area increases with scale; the limbus stays fixed.
  const longAxis = Math.min(.89, .70 * Math.sqrt(scale));
  const shortAxis = Math.min(.38, .13 * scale ** 1.5);
  const a = type === 'vertical' ? shortAxis : longAxis;
  const b = type === 'vertical' ? longAxis : shortAxis;
  return (Math.abs(cosine / a) ** 1.6 + Math.abs(sine / b) ** 1.6) ** (-1 / 1.6);
}

/**
 * Return a NEW {data:Uint8ClampedArray,width,height}; no input is modified.
 *
 * sourcePixels: the atlas for the selected lighting mode.
 * detailPixels: its highlight-free studio companion. This removes the old
 * pupil before generating a new one, without stretching a catchlight into a
 * second pupil. Positive source-minus-detail light is then restored ONCE in
 * its original atlas position. For studio, pass studioPixels for both.
 *
 * The default appearance returns a byte-for-byte copy. With a custom rig or
 * the light switched off, use the clean studio iris under the photo catchlight.
 */
export function generateEyePixels(sourcePixels, options = {}, metadata = {}, detailPixels = sourcePixels) {
  checkPixels(sourcePixels, 'sourcePixels'); checkPixels(detailPixels, 'detailPixels');
  if (sourcePixels.width !== detailPixels.width || sourcePixels.height !== detailPixels.height) {
    throw new RangeError('The reference and studio eye atlases must have identical dimensions');
  }
  const state = normalizeEyeOptions(options);
  const {width, height} = sourcePixels;
  const data = new Uint8ClampedArray(sourcePixels.data);
  const isReference = state.pupilType === 'reference';
  const retainCatchlight = state.catchlightType === 'reference';
  if (isReference && state.irisColor === 'reference' && retainCatchlight) return {data, width, height};
  const center = metadata.uv_center || [.5, .5];
  const radius = metadata.uv_iris_radius || .161;
  const cx = center[0] * (width - 1), cy = (1 - center[1]) * (height - 1);
  const rx = radius * (width - 1), ry = radius * (height - 1);
  const oldPupilRadius = metadata.source_pupil_outer_ratio || .48;
  const pupilRadius = metadata.procedural_pupil_radius_ratio || .30;
  const pupil = metadata.pupil_rgb || [34, 27, 26];
  const irisMedian = metadata.iris_median_rgb || [107, 87, 72];
  const color = state.irisColor === 'reference' ? null
    : [1, 3, 5].map(start => Number.parseInt(state.irisColor.slice(start, start + 2), 16));
  const linearColor = color?.map(toLinear);
  const sourceLuma = Math.max(luminance(irisMedian.map(toLinear)), .015);
  const sampled = [0, 0, 0];
  const left = Math.max(0, Math.floor(cx - rx * 1.04)), right = Math.min(width - 1, Math.ceil(cx + rx * 1.04));
  const top = Math.max(0, Math.floor(cy - ry * 1.04)), bottom = Math.min(height - 1, Math.ceil(cy + ry * 1.04));
  const antialias = Math.max(.014, 1.15 / Math.min(rx, ry));
  for (let y = top; y <= bottom; y++) for (let x = left; x <= right; x++) {
    const nx = (x - cx) / rx, ny = (y - cy) / ry, r = Math.hypot(nx, ny);
    if (r >= 1.04) continue;
    const offset = (y * width + x) * 4;
    const cosine = r > 1e-9 ? nx / r : 1, sine = r > 1e-9 ? ny / r : 0;
    // The studio companion matches the reference iris beyond the retouched
    // catchlight, while the original atlas carries the distinct photo sclera.
    const source = !retainCatchlight && r < .8 ? detailPixels.data : sourcePixels.data;
    let pupilMix = 0;
    if (isReference) {
      for (let k = 0; k < 3; k++) sampled[k] = detailPixels.data[offset + k];
    } else {
      const boundary = pupilBoundary(state.pupilType, state.pupilScale, cosine, sine, pupilRadius);
      pupilMix = 1 - smooth(boundary - antialias, boundary + antialias, r);
      // Map the observed pupil-free annulus to the new opening. At r=1 the
      // mapping is identity, preserving the calibrated iris edge and limbus.
      const sourceRadius = clamp(oldPupilRadius + (r - boundary) * (1 - oldPupilRadius) / (1 - boundary), oldPupilRadius, 1.04);
      rgbAt(detailPixels, cx + cosine * sourceRadius * rx, cy + sine * sourceRadius * ry, sampled);
    }
    // Color is an artistic tint anchored to the measured median. Retain local
    // luminance variation; do not tint sclera, the dark pupil, or catchlight.
    if (linearColor) {
      const localLuma = luminance(sampled.map(toLinear));
      const detail = clamp(localLuma / sourceLuma, .18, 1.8);
      const highlightStrength = Math.max(...[0, 1, 2].map(k => source[offset + k] - detailPixels.data[offset + k]));
      const tintStrength = (1 - smooth(.84, 1.03, r))
        * (isReference ? smooth(.30, .52, r) : 1) * (1 - smooth(12, 40, highlightStrength));
      for (let k = 0; k < 3; k++) {
        sampled[k] += (fromLinear(linearColor[k] * detail) - sampled[k]) * tintStrength;
      }
    }
    const irisMix = 1 - smooth(.975, 1.035, r);
    for (let k = 0; k < 3; k++) {
      const residual = source[offset + k] - detailPixels.data[offset + k];
      const highlight = isReference ? residual : Math.max(0, residual);
      const base = sampled[k] * (1 - pupilMix) + pupil[k] * pupilMix;
      const output = base + highlight;
      data[offset + k] = isReference ? output
        : output * irisMix + source[offset + k] * (1 - irisMix);
    }
  }
  return {data, width, height};
}

function defaultCanvasFactory(width, height) {
  if (typeof document !== 'undefined') {
    const canvas = document.createElement('canvas'); canvas.width = width; canvas.height = height; return canvas;
  }
  if (typeof OffscreenCanvas !== 'undefined') return new OffscreenCanvas(width, height);
  throw new Error('EyeAppearance requires a canvas factory; generateEyePixels itself works without a DOM');
}

function canvasTexture(canvas, name, anisotropy) {
  const texture = new CanvasTexture(canvas);
  texture.name = name; texture.colorSpace = SRGBColorSpace; texture.flipY = true;
  texture.magFilter = LinearFilter; texture.minFilter = LinearMipmapLinearFilter;
  texture.anisotropy = Math.max(1, Number.isFinite(anisotropy) ? anisotropy : 1);
  return texture;
}

function writePixels(context, {width, height, data}, left = 0, top = 0) {
  const image = context.createImageData(width, height);
  image.data.set(data);
  context.putImageData(image, left, top);
}

function reflectionAt(reflection, u, v, rgb) {
  const {pixels, size, width, height, left, top} = reflection;
  const x = u * size - left - .5, y = v * size - top - .5;
  const ix = Math.floor(x), iy = Math.floor(y);
  if (ix < 0 || ix >= width - 1 || iy < 0 || iy >= height - 1) {
    rgb.fill(0); return;
  }
  const fx = x - ix, fy = y - iy, i = (iy * width + ix) * 4, j = i + width * 4;
  for (let k = 0; k < 3; k++) {
    rgb[k] = (toLinear(pixels[i + k]) * (1 - fx) + toLinear(pixels[i + k + 4]) * fx) * (1 - fy)
      + (toLinear(pixels[j + k]) * (1 - fx) + toLinear(pixels[j + k + 4]) * fx) * fy;
  }
}

function bakeReflection(source, reflection) {
  const {width, height} = source, data = new Uint8ClampedArray(source.data);
  const left = Math.floor(reflection.left * width / reflection.size);
  const top = Math.floor(reflection.top * height / reflection.size);
  const right = Math.ceil((reflection.left + reflection.width) * width / reflection.size);
  const bottom = Math.ceil((reflection.top + reflection.height) * height / reflection.size);
  const rgb = [0, 0, 0];
  for (let y = top; y < bottom; y++) for (let x = left; x < right; x++) {
    reflectionAt(reflection, (x + .5) / width, (y + .5) / height, rgb);
    const offset = (y * width + x) * 4;
    for (let k = 0; k < 3; k++) if (rgb[k]) data[offset + k] = fromLinear(toLinear(data[offset + k]) + rgb[k]);
  }
  return {width, height, data};
}

/** Canvas/Three wrapper. Assign each materials[lighting] to slots 4, 5 and 6. */
export class EyeAppearance {
  constructor({referencePixels, studioPixels = referencePixels, metadata = {}, anisotropy = 1,
    canvasFactory = defaultCanvasFactory} = {}) {
    checkPixels(referencePixels, 'referencePixels'); checkPixels(studioPixels, 'studioPixels');
    if (referencePixels.width !== studioPixels.width || referencePixels.height !== studioPixels.height) {
      throw new RangeError('The reference and studio eye atlases must have identical dimensions');
    }
    this.referencePixels = {data: new Uint8ClampedArray(referencePixels.data), width: referencePixels.width, height: referencePixels.height};
    this.studioPixels = {data: new Uint8ClampedArray(studioPixels.data), width: studioPixels.width, height: studioPixels.height};
    this.metadata = {...metadata}; this.options = {...DEFAULT_EYE_OPTIONS}; this.disposed = false;
    this.canvasFactory = canvasFactory;
    this.canvases = {}; this.textures = {};
    for (const key of ['reference', 'studio']) {
      const canvas = canvasFactory(referencePixels.width, referencePixels.height);
      canvas.width = referencePixels.width; canvas.height = referencePixels.height;
      this.canvases[key] = canvas;
      this.textures[key] = canvasTexture(canvas, `GNM eye ${key}`, anisotropy);
    }
    this.reflection = new EyeCatchlight(this.metadata);
    const size = this.reflection.size;
    const reflectionCanvas = canvasFactory(size, size);
    this.reflectionContext = reflectionCanvas.getContext('2d', {alpha:false});
    this.reflectionTexture = canvasTexture(reflectionCanvas, 'Corneal reflection', anisotropy);
    this.reflectionUniform = {value:this.reflectionTexture};
    this.materials = {
      reference: new MeshBasicMaterial({name: 'Source-photo eye', map: this.textures.reference,
        color: 0xffffff, vertexColors: false, side: DoubleSide, toneMapped: false}),
      studio: new MeshPhysicalMaterial({name: 'Studio eye', map: this.textures.studio,
        color: 0xffffff, vertexColors: false, side: DoubleSide, metalness: 0,
        roughness: .28, specularIntensity: .22, clearcoat: .18, clearcoatRoughness: .24, ior: 1.4}),
    };
    this.materials.reference.onBeforeCompile = shader => {
      shader.uniforms.eyeReflection = this.reflectionUniform;
      shader.fragmentShader = shader.fragmentShader
        .replace('#include <common>', '#include <common>\nuniform sampler2D eyeReflection;')
        .replace('#include <opaque_fragment>', 'outgoingLight += texture2D(eyeReflection, vMapUv).rgb;\n#include <opaque_fragment>');
    };
    this._updateAtlases();
  }

  _updateAtlases() {
    for (const key of ['reference', 'studio']) {
      const source = key === 'reference' ? this.referencePixels : this.studioPixels;
      const pixels = generateEyePixels(source, this.options, this.metadata, this.studioPixels);
      const context = this.canvases[key].getContext('2d');
      if (!context) throw new Error('A 2D canvas context is required for the eye atlas');
      writePixels(context, pixels);
      this.textures[key].needsUpdate = true;
      if (key === 'reference') this.referenceBase = pixels;
    }
  }

  updateCatchlight(basis) {
    const {options, reflection, reflectionContext, reflectionTexture} = this;
    const active = hasProceduralCatchlight(options.catchlightType);
    if (!active || options.catchlightIntensity === 0) {
      if (this.reflectionVisible) {
        reflectionContext.clearRect(reflection.left, reflection.top, reflection.width, reflection.height);
        reflectionTexture.needsUpdate = true;
        this.reflectionVisible = false;
        this.reflectionView = null;
      }
      return;
    }
    if (this.reflectionView?.every((value, i) => Math.abs(basis[i] - value) < .0005)) return;
    reflection.render(options, basis);
    writePixels(reflectionContext, {...reflection, data:reflection.pixels}, reflection.left, reflection.top);
    reflectionTexture.needsUpdate = true;
    this.reflectionVisible = true;
    this.reflectionView = [...basis];
  }

  /** Freeze a separate image for the asynchronous GLB exporter. */
  snapshotCatchlight(lighting, basis) {
    if (!hasProceduralCatchlight(this.options.catchlightType) || !this.options.catchlightIntensity) return null;
    this.reflectionView = null;
    this.updateCatchlight(basis);
    const photo = lighting === 'reference';
    const source = photo ? this.referenceBase : this.reflectionTexture.image;
    const canvas = this.canvasFactory(source.width, source.height);
    const context = canvas.getContext('2d', {alpha:photo});
    if (photo) writePixels(context, bakeReflection(source, this.reflection));
    else context.drawImage(source, 0, 0);
    return canvasTexture(canvas, photo ? 'GNM eye with baked reflection' : 'Baked corneal reflection', this.reflectionTexture.anisotropy);
  }

  drawCatchlightPreviews(buttons) {
    const reflection = new EyeCatchlight(this.metadata);
    const [u, v] = this.metadata.uv_center ?? [.5, .5];
    const radius = (this.metadata.uv_iris_radius ?? .161) * 1.04;
    const clean = generateEyePixels(this.referencePixels, {catchlightType:'off'}, this.metadata, this.studioPixels);
    const base = [0, 0, 0], add = [0, 0, 0];
    for (const button of buttons) {
      const catchlightType = button.dataset.catchlight, canvas = button.querySelector('canvas');
      const context = canvas.getContext('2d'), image = context.createImageData(canvas.width, canvas.height);
      const source = catchlightType === 'reference' ? this.referencePixels : clean;
      reflection.render({...DEFAULT_EYE_OPTIONS, catchlightType}, identityBasis);
      for (let y = 0; y < canvas.height; y++) for (let x = 0; x < canvas.width; x++) {
        const px = u + (2 * (x + .5) / canvas.width - 1) * radius;
        const py = 1 - v + (2 * (y + .5) / canvas.height - 1) * radius;
        const i = (y * canvas.width + x) * 4;
        rgbAt(source, px * (source.width - 1), py * (source.height - 1), base);
        reflectionAt(reflection, px, py, add);
        for (let k = 0; k < 3; k++) image.data[i + k] = fromLinear(toLinear(base[k]) + add[k]);
        image.data[i + 3] = 255;
      }
      context.putImageData(image, 0, 0);
    }
  }

  setOptions(options = {}) {
    if (this.disposed) throw new Error('EyeAppearance has been disposed');
    const next = normalizeEyeOptions({...this.options, ...options});
    if (Object.keys(next).every(key => next[key] === this.options[key])) return this.exportState();
    const before = this.options;
    const defaultLight = next.catchlightType === 'reference';
    const procedural = hasProceduralCatchlight(next.catchlightType);
    this.options = next;
    if (['pupilType', 'pupilScale', 'irisColor'].some(key => next[key] !== before[key])
        || defaultLight !== (before.catchlightType === 'reference')) this._updateAtlases();
    const studio = this.materials.studio;
    studio.specularIntensity = defaultLight ? .22 : 0;
    studio.clearcoat = defaultLight ? .18 : 0;
    const map = procedural && next.catchlightIntensity > 0 ? this.reflectionTexture : null;
    this.materials.reference.eyeCatchlightMap = map;
    if (studio.emissiveMap !== map || defaultLight !== (before.catchlightType === 'reference')) {
      studio.emissiveMap = map;
      studio.emissive.set(map ? 0xffffff : 0x000000);
      studio.needsUpdate = true;
    }
    if (next.catchlightType !== before.catchlightType || next.catchlightSize !== before.catchlightSize
        || next.catchlightIntensity !== before.catchlightIntensity) this.reflectionView = null;
    return this.exportState();
  }

  reset() { return this.setOptions(DEFAULT_EYE_OPTIONS); }
  exportState() { return {...this.options}; }
  dispose() {
    if (this.disposed) return;
    for (const texture of Object.values(this.textures)) texture.dispose();
    this.reflectionTexture.dispose();
    for (const material of Object.values(this.materials)) material.dispose();
    this.disposed = true;
  }
}

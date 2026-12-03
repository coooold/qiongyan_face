const MAP_SIZE = 320;
const CORNEAL_CURVATURE = .60;
const SUPPORT = 1.10;
const encode = new Uint8Array(4097);
for (let i = 0; i < encode.length; i++) {
  const v = i / (encode.length - 1);
  encode[i] = Math.round(255 * (v <= .0031308 ? 12.92 * v : 1.055 * v ** (1 / 2.4) - .055));
}

const white = [1, .96, .90];
const cool = [.78, .89, 1];
// Emitter positions and extents are in the camera rig's angular coordinates.
// Each lobe has its own shape, edge rolloff and linear-light contribution.
const rigs = {
  pin: [
    {shape:'ellipse', x:-.24, y:-.09, w:.16, h:.125, gain:.79, color:white},
  ],
  dual: [
    {shape:'ellipse', x:-.27, y:-.06, w:.185, h:.135, gain:.77, color:white},
    {shape:'ellipse', x:.24, y:-.31, w:.105, h:.085, gain:.42, color:cool},
  ],
  softbox: [
    {shape:'box', x:-.17, y:-.06, w:.29, h:.14, angle:-.29, gain:.56, color:white},
    {shape:'ellipse', x:.24, y:-.35, w:.16, h:.075, angle:-.22, gain:.15, color:cool},
  ],
  window: [
    {shape:'window', x:-.20, y:-.16, w:.265, h:.225, angle:.16, gain:.70, color:cool},
  ],
  ring: [
    {shape:'ring', x:0, y:-.23, w:.41, h:.37, gain:.56, color:cool},
  ],
  star: [
    {shape:'star', x:-.18, y:-.14, w:.32, h:.33, angle:-.12, gain:.88, color:white},
    {shape:'ellipse', x:.25, y:-.31, w:.084, h:.07, gain:.31, color:cool},
  ],
};

export const EYE_CATCHLIGHT_TYPES = Object.freeze(['reference', ...Object.keys(rigs), 'off']);
export const hasProceduralCatchlight = type => Object.hasOwn(rigs, type);
export const EYE_CATCHLIGHT_GLB_POLICY = 'The selected catchlight is baked for the exported view and applied gaze. Live reflection responds to the camera in the studio.';

const clamp01 = value => Math.max(0, Math.min(1, value));
const smooth = (low, high, value) => {
  const t = clamp01((value - low) / (high - low));
  return t * t * (3 - 2 * t);
};

function emitterMask(shape, x, y) {
  const ax = Math.abs(x), ay = Math.abs(y);
  if (ax >= 1.25 || ay >= 1.25) return 0;
  switch (shape) {
    case 'box': {
      const edge = Math.hypot(Math.max(ax - .76, 0), Math.max(ay - .67, 0));
      return (1 - smooth(.06, .29, edge)) * (1 - .21 * smooth(0, 1, ay));
    }
    case 'window': {
      const panes = smooth(.07, .22, ax) * smooth(.08, .23, ay);
      return panes * (1 - smooth(.82, 1.04, Math.max(ax, ay))) * (y > 0 ? 1 : .77);
    }
    case 'ring':
      return (1 - smooth(.045, .22, Math.abs(Math.hypot(x, y) - .80))) * (.60 + .40 * smooth(-.85, .72, y));
    case 'star':
      return 1 - smooth(.63, 1.13, Math.hypot(ax, ay) + 2.2 * Math.sqrt(ax * ay));
    default: {
      const radius = Math.hypot(x, y);
      return .81 * (1 - smooth(.24, .87, radius)) + .19 * (1 - smooth(0, 1.23, radius));
    }
  }
}

/** Bake only the iris neighbourhood into a compact reflection map. Both eye
 * UV charts point up and towards model +X. The basis transforms the curved
 * corneal normals into camera-rig coordinates before reflecting the view ray.
 * The GNM eye surfaces still supply depth, eyelid occlusion and UV projection.
 */
export class EyeCatchlight {
  constructor(metadata = {}) {
    const [u, v] = metadata.uv_center ?? [.5, .5];
    const radius = metadata.uv_iris_radius ?? .161;
    const left = Math.max(0, Math.floor((u - radius * SUPPORT) * MAP_SIZE));
    const right = Math.min(MAP_SIZE, Math.ceil((u + radius * SUPPORT) * MAP_SIZE));
    const top = Math.max(0, Math.floor((1 - v - radius * SUPPORT) * MAP_SIZE));
    const bottom = Math.min(MAP_SIZE, Math.ceil((1 - v + radius * SUPPORT) * MAP_SIZE));
    Object.assign(this, {left, top, width:right - left, height:bottom - top, size:MAP_SIZE});
    this.pixels = new Uint8ClampedArray(this.width * this.height * 4);
    this.normals = new Float32Array(this.pixels.length);
    for (let y = 0; y < this.height; y++) for (let x = 0; x < this.width; x++) {
      const nx = ((left + x + .5) / MAP_SIZE - u) / radius;
      const ny = (1 - (top + y + .5) / MAP_SIZE - v) / radius;
      const r = Math.hypot(nx, ny), i = (y * this.width + x) * 4;
      this.normals[i] = nx * CORNEAL_CURVATURE;
      this.normals[i + 1] = ny * CORNEAL_CURVATURE;
      this.normals[i + 2] = Math.sqrt(Math.max(0, 1 - (r * CORNEAL_CURVATURE) ** 2));
      this.normals[i + 3] = 1 - smooth(.93, SUPPORT, r);
      this.pixels[i + 3] = 255;
    }
  }

  render({catchlightType, catchlightIntensity, catchlightSize}, basis) {
    const {pixels, normals} = this;
    const sources = hasProceduralCatchlight(catchlightType) ? rigs[catchlightType] : [];
    const emitters = sources.map(source => ({...source, invW:1 / (source.w * catchlightSize),
      invH:1 / (source.h * catchlightSize), cos:Math.cos(source.angle || 0), sin:Math.sin(source.angle || 0)}));
    const [xx, xy, xz, yx, yy, yz, zx, zy, zz] = basis;
    for (let i = 0; i < pixels.length; i += 4) {
      const x = normals[i], y = normals[i + 1], z = normals[i + 2];
      const nv = x * zx + y * zy + z * zz;
      const weight = normals[i + 3] * smooth(.71, .86, nv) * catchlightIntensity;
      let red = 0, green = 0, blue = 0;
      if (weight > 0 && emitters.length) {
        const reflectionX = 2 * nv * (x * xx + y * xy + z * xz);
        const reflectionY = 2 * nv * (x * yx + y * yy + z * yz);
        for (const e of emitters) {
          const dx = reflectionX - e.x, dy = reflectionY - e.y;
          const ex = (dx * e.cos + dy * e.sin) * e.invW;
          const ey = (-dx * e.sin + dy * e.cos) * e.invH;
          const light = emitterMask(e.shape, ex, ey) * e.gain * weight;
          red += light * e.color[0]; green += light * e.color[1]; blue += light * e.color[2];
        }
      }
      pixels[i] = encode[Math.round(clamp01(red) * 4096)];
      pixels[i + 1] = encode[Math.round(clamp01(green) * 4096)];
      pixels[i + 2] = encode[Math.round(clamp01(blue) * 4096)];
    }
  }
}

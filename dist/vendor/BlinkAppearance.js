import * as THREE from './three.module.js';

// Both modes sample the same skin UVs. Only this small atlas region changes
// during a blink. The uniform changes per frame, the images are uploaded once.
export async function loadBlinkAppearance(base, resolve) {
  const response = await fetch(resolve('blink-closed-lids.json'));
  if (!response.ok) throw new Error('无法载入闭眼标定数据');
  const {atlasSize, tiles} = await response.json();
  const images = await Promise.all(tiles.map(tile => new THREE.ImageLoader().loadAsync(resolve(tile.file))));
  if (base.image.width !== atlasSize || base.image.height !== atlasSize) throw new Error('闭眼贴图与肤色图尺寸不符');
  const x = Math.min(...tiles.map(tile => tile.x)) - 2;
  const y = Math.min(...tiles.map(tile => tile.y)) - 2;
  const width = Math.max(...tiles.map(tile => tile.x + tile.width)) - x + 2;
  const height = Math.max(...tiles.map(tile => tile.y + tile.height)) - y + 2;
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d', {willReadFrequently:true});
  ctx.drawImage(base.image, x, y, width, height, 0, 0, width, height);
  const neutral = ctx.getImageData(0, 0, width, height);
  tiles.forEach((tile, i) => ctx.drawImage(images[i], tile.x - x, tile.y - y));
  const closed = ctx.getImageData(0, 0, width, height);
  ctx.clearRect(0, 0, width, height);
  tiles.forEach((tile, i) => ctx.drawImage(images[i], tile.x - x, tile.y - y));
  const changed = ctx.getImageData(0, 0, width, height).data;
  const rgba = new Uint8Array(closed.data);
  for (let i = 3; i < rgba.length; i += 4) rgba[i] = changed[i];
  // Retain neutral RGB under zero alpha so mip filtering has a valid gutter.
  const texture = new THREE.DataTexture(rgba, width, height);
  texture.flipY = true;
  texture.generateMipmaps = true;
  texture.magFilter = THREE.LinearFilter;
  texture.minFilter = THREE.LinearMipmapLinearFilter;
  texture.needsUpdate = true;
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = base.anisotropy;
  const rect = new THREE.Vector4(x / atlasSize, 1 - (y + height) / atlasSize, width / atlasSize, height / atlasSize);
  const weight = {value:0};

  function bind(material) {
    material.blinkAppearance = {texture, rect, weight};
    const previous = material.onBeforeCompile;
    const programKey = material.customProgramCacheKey();
    material.customProgramCacheKey = () => programKey + '/calibrated-lids-1';
    material.onBeforeCompile = function(shader, renderer) {
      previous.call(this, shader, renderer);
      Object.assign(shader.uniforms, {closedLids:{value:texture}, lidRect:{value:rect}, blinkMix:weight});
      shader.fragmentShader = shader.fragmentShader.replace('#include <common>', `
        #include <common>
        uniform sampler2D closedLids;
        uniform vec4 lidRect;
        uniform float blinkMix;
      `).replace('#include <map_fragment>', `
        #include <map_fragment>
        vec2 lidUV = (vMapUv - lidRect.xy) / lidRect.zw;
        if (blinkMix > 0.0 && all(greaterThanEqual(lidUV, vec2(0.0))) && all(lessThanEqual(lidUV, vec2(1.0)))) {
          vec4 lid = texture2D(closedLids, lidUV);
          diffuseColor.rgb = mix(diffuseColor.rgb, diffuse * lid.rgb, blinkMix * lid.a);
        }
      `);
    };
  }

  // glTF core has no morph-weight-driven material. Bake the currently selected
  // skin in linear light while keeping the editable lash and head morphs.
  function snapshot() {
    if (weight.value === 0) return null;
    const out = document.createElement('canvas');
    out.width = out.height = atlasSize;
    const context = out.getContext('2d');
    context.drawImage(base.image, 0, 0);
    const patch = new ImageData(new Uint8ClampedArray(closed.data), width, height);
    if (weight.value < 1) {
      const linear = Array.from({length:256}, (_, i) => i <= 10 ? i/3294.6 : ((i/255+.055)/1.055)**2.4);
      const encode = n => 255*(n <= .0031308 ? 12.92*n : 1.055*n**(1/2.4)-.055);
      for (let i = 0; i < patch.data.length; i++) {
        if (i % 4 === 3 || neutral.data[i] === patch.data[i]) continue;
        patch.data[i] = Math.round(encode(THREE.MathUtils.lerp(linear[neutral.data[i]], linear[patch.data[i]], weight.value)));
      }
    }
    context.putImageData(patch, x, y);
    const result = new THREE.CanvasTexture(out);
    result.colorSpace = THREE.SRGBColorSpace;
    return result;
  }
  return {bind, snapshot, weight};
}

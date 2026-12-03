import {ShaderChunk} from './three.module.js';
import {applyPortraitShadow} from './PortraitShadow.js';

// A normalized wrap redistributes some of the diffuse response around the
// terminator. Longer wavelengths travel farther. The supplied light colour
// already includes the shadow test. Surface reflection still uses Three's GGX.
export const skinWrap = [0.30, 0.15, 0.075];
export const scatterMix = 0.46;

export function shadeSkin(shader) {
  applyPortraitShadow(shader);
  const lighting = ShaderChunk.lights_physical_pars_fragment.replace(
    'reflectedLight.directDiffuse += irradiance * BRDF_Lambert',
    `vec3 skinN = normalize(vNormal) * (gl_FrontFacing ? 1.0 : -1.0);
     float incidence = dot(skinN, directLight.direction);
     const vec3 wrap = vec3(${skinWrap.join(', ')});
     vec3 scatter = max(vec3(incidence) + wrap, 0.0) / ((1.0 + wrap) * (1.0 + wrap));
     vec3 skinIrradiance = mix(irradiance, directLight.color * scatter, ${scatterMix});
     reflectedLight.directDiffuse += skinIrradiance * BRDF_Lambert`);
  shader.fragmentShader = shader.fragmentShader.replace('#include <lights_physical_pars_fragment>', lighting);
}

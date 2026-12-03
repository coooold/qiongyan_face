// Radius of the light footprint at a 30 mm caster/receiver separation.
// The light camera spans 1.5 m in depth, so that separation is .02 in its map.
export const shadowDepthSpan = 1.5;
export const blockerDistance = .03;
export const blockerTaps = [[0,0], [.72,0], [-.72,0], [0,.72], [0,-.72]];
export const filterTaps = Array.from({length:16}, (_, i) => {
  const angle = i*Math.PI/4 + (i < 8 ? 0 : Math.PI/8);
  const radius = i < 8 ? .43 : .85;
  return [radius*Math.cos(angle), radius*Math.sin(angle)];
});

const offsets = taps => taps.map(([x,y]) => `vec2(${x.toFixed(5)},${y.toFixed(5)})`).join(',');
const shadowShader = `
#if defined(USE_SHADOWMAP) && NUM_DIR_LIGHT_SHADOWS > 0
float portraitShadow(sampler2D depthMap, vec2 size, float intensity, float bias, float maxRadius, vec4 projected) {
  vec3 p = projected.xyz / projected.w;
  vec3 dx = dFdx(p), dy = dFdy(p);
  float det = dx.x*dy.y - dx.y*dy.x;
  vec2 slope = abs(det) > 1e-10 ? vec2(dx.z*dy.y-dy.z*dx.y, dx.x*dy.z-dy.x*dx.z)/det : vec2(0.);
  slope = clamp(slope, vec2(-1.), vec2(1.));
  if (any(lessThan(p,vec3(0.))) || any(greaterThan(p,vec3(1.)))) return 1.;
  p.z += bias;
  const vec2 search[5] = vec2[5](${offsets(blockerTaps)});
  float gap = 0., count = 0.;
  for (int i=0; i<5; i++) {
    vec2 uv = (floor(p.xy*size + maxRadius*search[i])+.5)/size;
    float dz = p.z + clamp(dot(uv-p.xy,slope),-.002,.002) - texture2D(depthMap,uv).r;
    if (dz > 0.) { gap += dz; count++; }
  }
  if (count == 0.) return 1.;
  float radius = max(1., maxRadius * min(1., gap / (count*${blockerDistance/shadowDepthSpan})));
  const vec2 disk[16] = vec2[16](${offsets(filterTaps)});
  float lit = 0.;
  for (int i=0; i<16; i++) {
    vec2 uv = (floor(p.xy*size + radius*disk[i])+.5)/size;
    float z = p.z + clamp(dot(uv-p.xy,slope),-.002,.002);
    lit += step(z, texture2D(depthMap,uv).r);
  }
  return mix(1., lit/16., intensity);
}
#endif`;

export function applyPortraitShadow(shader) {
  shader.fragmentShader = shader.fragmentShader
    .replace('#include <shadowmap_pars_fragment>', '#include <shadowmap_pars_fragment>\n'+shadowShader)
    .replace('#include <lights_fragment_begin>',
      '#define getShadow portraitShadow\n#include <lights_fragment_begin>\n#undef getShadow');
}

import {referenceArms, referenceStance} from './pose-reference.js';

// SI units. MuJoCo uses X forward, Y left, Z up.
export const timestep = 0.002;
export const duration = 5;
export const sides = ['left', 'right'];
export const armJoints = ['spread', 'swing', 'twist', 'elbow'];
export const armBodies = ['upperarm', 'forearm'];
export const stepPlatform = {halfLength: .42, halfWidth: .175, lateral: .19};
// Crown minus neck joint height in the neutral v36 fit, in metres.
const headHeight = .27975;
export const defaults = {
  height: referenceStance.height, legRatio: .49, torsoShare: .64, width: referenceStance.width,
  stagger: referenceStance.stagger, crouch: 0, turn: referenceStance.turn, ground: 'flat', slope: 8, step: .12, push: 90,
};
export const clamp = (value, min, max) => Math.max(min, Math.min(max, value));
const radians = degrees => degrees * Math.PI / 180;

export function groundHeight(terrain, forward, lateral) {
  const onStep = Math.abs(forward) <= stepPlatform.halfLength &&
    Math.abs(lateral - stepPlatform.lateral) <= stepPlatform.halfWidth;
  return forward * terrain.grade + (onStep ? terrain.rise : 0);
}

export function dimensions(settings) {
  const {height, legRatio, torsoShare, width} = settings;
  const scale = height / defaults.height;
  const sole = .058 * scale;
  const leg = height * legRatio - sole;
  const trunk = height * (1 - legRatio) * torsoShare;
  return {
    scale, headScale: (height * (1 - legRatio) - trunk) / headHeight,
    width, hipWidth: .23 * scale, sole, thigh: leg * .52, shin: leg * .48, trunk,
    arm: [.285 * scale, .245 * scale],
    foot: [.128 * scale, .050 * scale, .026 * scale],
  };
}

export function terrainPose(settings) {
  const pitch = settings.ground === 'ramp' ? -radians(settings.slope) : 0;
  const rise = settings.ground === 'step' ? settings.step : 0;
  return {pitch, grade: -Math.tan(pitch), rise};
}

export function initialPose(settings, d = dimensions(settings)) {
  const ground = terrainPose(settings);
  const ankles = sides.map((side, index) => {
    const x = settings.stagger * (index ? -.5 : .5);
    const y = d.width * (index ? -.5 : .5);
    const z = x * ground.grade + d.sole / Math.cos(ground.pitch) +
      (side === 'left' ? ground.rise : 0) - .0002;
    return {x, y, z, pitch: ground.pitch};
  });
  const targets = {waist_pitch: referenceStance.pitch, waist_yaw: radians(settings.turn), ...referenceArms};
  // Intersect the two reachable ankle-height intervals for a shared pelvis.
  const hipX = referenceStance.pelvisForward * d.scale - .38 * settings.crouch;
  const hipLateral = sides.map((_, i) => d.hipWidth * (i ? -.5 : .5));
  const upper = ankles.map((ankle, i) => ankle.z + Math.sqrt(Math.max(0,
    (d.thigh + d.shin - .002) ** 2 - (ankle.x - hipX) ** 2 - (ankle.y - hipLateral[i]) ** 2)));
  const hipZ = Math.min(...upper) - settings.crouch;
  for (const [i, ankle] of ankles.entries()) {
    const dx = ankle.x - hipX, dy = ankle.y - hipLateral[i], dz = hipZ - ankle.z;
    const legPlane = Math.hypot(dy, dz);
    const distance = Math.hypot(dx, legPlane);
    const knee = Math.acos(clamp((distance ** 2 - d.thigh ** 2 - d.shin ** 2) /
      (2 * d.thigh * d.shin), -1, 1));
    if (dz <= 0 || distance > d.thigh + d.shin || knee > 2.32) {
      return {feasible: false, reason: '固定脚位下，腿部关节无法同时触地。'};
    }
    const abduction = Math.atan2(dy, dz);
    const hip = -Math.atan2(dx, legPlane) - Math.atan2(d.shin * Math.sin(knee), d.thigh + d.shin * Math.cos(knee));
    // Decompose the foot's relative orientation in the ankle's Y-X-Z hinge order.
    // The common leg plane tilts sideways, so a slope also needs a small yaw correction.
    const backRoll = -abduction;
    const anklePitch = Math.atan2(Math.sin(ankle.pitch), Math.cos(backRoll) * Math.cos(ankle.pitch)) - hip - knee;
    const ankleRoll = Math.asin(Math.sin(backRoll) * Math.cos(ankle.pitch));
    const ankleYaw = Math.atan2(Math.sin(backRoll) * Math.sin(ankle.pitch), Math.cos(backRoll));
    if (Math.abs(hip) > 1.7 || Math.abs(abduction) > .55 || Math.abs(anklePitch) > 1.18 ||
        Math.abs(ankleRoll) > .5 || Math.abs(ankleYaw) > .32) {
      return {feasible: false, reason: '固定脚位下，髋关节或踝关节超出活动范围。'};
    }
    Object.assign(targets, {
      [sides[i] + '_abduct']: abduction, [sides[i] + '_hip']: hip, [sides[i] + '_knee']: knee,
      [sides[i] + '_ankle']: anklePitch, [sides[i] + '_roll']: ankleRoll, [sides[i] + '_yaw']: ankleYaw,
    });
  }
  return {feasible: true, hip: [hipX, 0, hipZ], ankles, targets};
}

const gains = {
  hip: [550, 30, 235], knee: [650, 36, 215],
  abduct: [300, 23, 145], ankle: [320, 20, 175], roll: [220, 16, 115], yaw: [200, 13, 60],
  spread: [64, 8, 47], swing: [78, 8, 53], twist: [38, 5, 24], elbow: [43, 5.5, 29],
  waist_pitch: [430, 29, 150], waist_yaw: [300, 25, 125],
};

export function modelXML(settings, d, pose) {
  const {scale, trunk, headScale, hipWidth, sole, thigh, shin, foot, arm: [upper, lower]} = d;
  const {pitch, rise} = terrainPose(settings);
  const {halfLength, halfWidth, lateral} = stepPlatform;
  const footZ = -sole + foot[2];
  const arms = sides.map((side, i) => {
    const sign = i ? -1 : 1;
    return `
      <body name="${side}_upperarm" pos="0 ${sign * .173 * scale} ${.81 * trunk}">
        <joint name="${side}_spread" axis="1 0 0" range="${i ? '-1.35 -.035' : '.035 1.35'}" damping="1.5"/>
        <joint name="${side}_swing" axis="0 1 0" range="-1.35 .82" damping="1.6"/>
        <joint name="${side}_twist" axis="0 0 1" range="-1.5 1.5" damping="1.1"/>
        <geom type="capsule" size="${.043 * scale}" fromto="0 0 -.028 0 0 ${-upper + .045}" density="960"/>
        <body name="${side}_forearm" pos="0 0 ${-upper}">
          <joint name="${side}_elbow" axis="0 -1 0" range=".06 2.18" damping="1.1"/>
          <geom type="capsule" size="${.035 * scale}" fromto="0 0 -.025 0 0 ${-lower + .034}" density="985"/>
          <geom type="ellipsoid" pos="0 0 ${-lower - .054 * scale}" size="${.023 * scale} ${.036 * scale} ${.057 * scale}" density="1010"/>
        </body>
      </body>`;
  }).join('');
  const legs = sides.map((side, i) => `
    <body name="${side}_thigh" pos="0 ${hipWidth * (i ? -.5 : .5)} 0">
      <joint name="${side}_abduct" axis="1 0 0" range="-.55 .55"/>
      <joint name="${side}_hip" axis="0 1 0" range="-1.7 1.25"/>
      <geom type="capsule" fromto="0 0 -.035 0 0 ${-thigh + .065}" size="${.075 * scale}" density="815"/>
      <body name="${side}_shin" pos="0 0 ${-thigh}">
        <joint name="${side}_knee" axis="0 1 0" range="0 2.32"/>
        <geom type="capsule" fromto="0 0 -.04 0 0 ${-shin + .055}" size="${.052 * scale}" density="900"/>
        <body name="${side}_foot" pos="0 0 ${-shin}">
          <joint name="${side}_ankle" axis="0 1 0" range="-1.18 1.18"/>
          <joint name="${side}_roll" axis="1 0 0" range="-.5 .5"/>
          <joint name="${side}_yaw" axis="0 0 1" range="-.32 .32"/>
          <geom name="${side}_sole" type="box" pos="${.052 * scale} 0 ${footZ}" size="${foot.join(' ')}" density="450"/>
        </body>
      </body>
    </body>`).join('');
  return `<mujoco model="fixed-foot standing">
    <compiler angle="radian"/>
    <option timestep="${timestep}" integrator="implicitfast" iterations="50" cone="elliptic"/>
    <default>
      <joint damping="1.2" armature=".014"/>
      <geom friction="1.05 .02 .002" solref=".009 1" solimp=".97 .995 .002" contype="2" conaffinity="1"/>
    </default>
    <worldbody>
      <geom name="ground" type="plane" size="2 2 .1" euler="0 ${pitch} 0" contype="1" conaffinity="2"/>
      ${rise > 0 ? `<geom name="step" type="box" pos="0 ${lateral} ${rise / 2}" size="${halfLength} ${halfWidth} ${rise / 2}" contype="1" conaffinity="2"/>` : ''}
      <body name="pelvis" pos="${pose.hip.join(' ')}">
        <freejoint name="root"/>
        <geom type="ellipsoid" size="${.11 * scale} ${hipWidth / 2 + .07 * scale} ${.095 * scale}" density="700"/>
        <body name="torso" pos="0 0 ${.04 * trunk}">
          <joint name="waist_pitch" axis="0 1 0" range="-.55 .75"/>
          <joint name="waist_yaw" axis="0 0 1" range="-.62 .62"/>
          <geom type="ellipsoid" pos="0 0 ${.49 * trunk}" size="${.123 * scale} ${.197 * scale} ${.48 * trunk}" density="690"/>
          <geom name="head_collider" type="ellipsoid" pos="${.014 * headScale} 0 ${.96 * trunk + (headHeight - .126) * headScale}" size="${.092 * headScale} ${.087 * headScale} ${.126 * headScale}" density="790"/>
          ${arms}
          <site name="neck" pos="0 0 ${.96 * trunk}" size=".007"/>
        </body>
        ${legs}
      </body>
    </worldbody>
    <actuator>
      ${Object.keys(pose.targets).map(name => {
        const [kp, kv, limit] = gains[name] ?? gains[name.split('_')[1]];
        return `<position name="${name}" joint="${name}" kp="${kp}" kv="${kv}" forcerange="${-limit} ${limit}"/>`;
      }).join('')}
    </actuator>
  </mujoco>`;
}

import {armJoints, clamp, sides} from './scene.js';

// A stateless policy. MuJoCo and Three.js are behind the observation and command boundary.
export function balanceController(state) {
  const {centerOfMass, centerTarget, centerVelocity, feet, footOrigins, targets, joints, mass, scale, disturbanceAge} = state;
  const driftX = centerOfMass[0] - centerTarget[0], driftY = centerOfMass[1] - centerTarget[1];
  // Start with the shoulders, then ramp up the active change in foot pressure.
  // Gravity compensation and the stance servos continue to support the body throughout.
  const footGain = disturbanceAge === null ? 1 : clamp((disturbanceAge - .055) / .095, 0, 1);
  const armX = clamp(1.9 * centerVelocity[0] + 2.2 * driftX, -.64, .64);
  const armY = clamp(1.9 * centerVelocity[1] + 2.2 * driftY, -.58, .58);
  const jointTargets = {...targets};
  for (const side of sides) {
    const sign = side === 'left' ? 1 : -1;
    const swing = side + '_swing', spread = side + '_spread', elbow = side + '_elbow';
    // Move the free limb mass with the horizontal drift to limit the torso's
    // early sway. The joint axes are in world coordinates even when turned.
    const armEffect = joint => .4 * (armY * joint.axis[0] - armX * joint.axis[1]);
    jointTargets[swing] = clamp(targets[swing] + armEffect(joints[swing]), -1.33, .80);
    const out = sign * (targets[spread] + armEffect(joints[spread]));
    jointTargets[spread] = sign * clamp(out, .05, 1.32);
    jointTargets[elbow] = clamp(targets[elbow] + .72 * armEffect(joints[elbow]), .08, 2.16);
  }
  // Move the desired pressure center ahead of the COM to brake forward motion.
  const pressureX = centerOfMass[0] + footGain * (.75 * driftX + .34 * centerVelocity[0]);
  const pressureY = centerOfMass[1] + footGain * (.75 * driftY + .30 * centerVelocity[1]);
  const stance = footOrigins.left[1] - footOrigins.right[1];
  const leftLoad = clamp((pressureY - footOrigins.right[1]) / stance, 0, 1);
  // With staggered feet, shift pressure relative to each sole's centre so
  // the load-weighted pressure reaches the intended world-space location.
  const supportCenter = leftLoad * footOrigins.left[0] + (1 - leftLoad) * footOrigins.right[0];
  const soleOffset = clamp(pressureX - supportCenter, -.113 * scale, .113 * scale);
  const torques = {};
  for (const [name, joint] of Object.entries(joints)) {
    const [side, kind] = name.split('_');
    let supportTorque = 0;
    if (!armJoints.includes(kind) && feet[side]?.contacts) {
      const point = footOrigins[side];
      const force = mass * 9.81 * (side === 'left' ? leftLoad : 1 - leftLoad);
      const dx = point[0] + soleOffset - joint.anchor[0];
      const dy = point[1] - joint.anchor[1];
      supportTorque = (dy * joint.axis[0] - dx * joint.axis[1]) * force;
    }
    const limit = armJoints.includes(kind) ? 30 : 170;
    torques[name] = clamp(joint.gravityTorque - supportTorque, -limit, limit);
  }
  return {targets: jointTargets, torques, footGain};
}

export function passiveController() {
  return {};
}

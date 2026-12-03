import {clamp, sides} from './scene.js';

// A stateless policy. MuJoCo and Three.js are behind the observation and command boundary.
export function balanceController(state) {
  const {centerOfMass, centerTarget, centerVelocity, feet, footOrigins, targets, joints, mass, scale} = state;
  // Move the desired pressure center ahead of the COM to brake forward motion.
  const pressureX = centerOfMass[0] + .75 * (centerOfMass[0] - centerTarget[0]) + .34 * centerVelocity[0];
  const pressureY = centerOfMass[1] + .75 * (centerOfMass[1] - centerTarget[1]) + .30 * centerVelocity[1];
  const stance = footOrigins.left[1] - footOrigins.right[1];
  const leftLoad = clamp((pressureY - footOrigins.right[1]) / stance, 0, 1);
  const torques = {};
  for (const [name, joint] of Object.entries(joints)) {
    const side = sides.find(candidate => name.startsWith(candidate));
    let supportTorque = 0;
    if (side && feet[side].contacts) {
      const point = footOrigins[side];
      const force = mass * 9.81 * (side === 'left' ? leftLoad : 1 - leftLoad);
      const dx = clamp(pressureX, point[0] - .113 * scale, point[0] + .113 * scale) - joint.anchor[0];
      const dy = point[1] - joint.anchor[1];
      supportTorque = (dy * joint.axis[0] - dx * joint.axis[1]) * force;
    }
    torques[name] = clamp(joint.gravityTorque - supportTorque, -170, 170);
  }
  return {targets: {...targets}, torques};
}

export function passiveController() {
  return {};
}

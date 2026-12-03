// Manually marked joint centres in reference-pose.png (1536 × 1024).
// Each point stores [front horizontal, side horizontal, mean vertical] in pixels.
const landmarks = {
  neck: [455, 1075, 216],
  left: {
    shoulder: [543, 1087, 255], elbow: [596, 1137, 379], wrist: [516, 1224, 391],
    hip: [513, 1082, 502], knee: [540, 1129, 690], ankle: [521, 1106, 899],
  },
  right: {
    shoulder: [365, 1047, 255], elbow: [307, 1009, 390], wrist: [363, 1093, 469],
    hip: [394, 1049, 503], knee: [375, 1032, 693], ankle: [356, 992, 904],
  },
};

const referenceHeight = 1.74;
const metresPerPixel = referenceHeight / (946 - 75);
const degrees = 180 / Math.PI;
const unit = vector => vector.map(value => value / Math.hypot(...vector));

// The rig uses forward, anatomical left, up. Both image vertical axes run down.
function axis(a, b) {
  return [b[1] - a[1], b[0] - a[0], a[2] - b[2]];
}

function rotateX([x,y,z], angle) {
  return [x, y*Math.cos(angle) - z*Math.sin(angle), y*Math.sin(angle) + z*Math.cos(angle)];
}

function rotateY([x,y,z], angle) {
  return [x*Math.cos(angle) + z*Math.sin(angle), y, -x*Math.sin(angle) + z*Math.cos(angle)];
}

function rotateZ([x,y,z], angle) {
  return [x*Math.cos(angle) - y*Math.sin(angle), x*Math.sin(angle) + y*Math.cos(angle), z];
}

const {left, right, neck} = landmarks;
const [staggerPixels, widthPixels] = axis(right.ankle, left.ankle);
const [shoulderForward, shoulderWidth] = axis(right.shoulder, left.shoulder);
const pelvis = left.hip.map((value,i) => (value + right.hip[i]) / 2);
const ankleForward = (left.ankle[1] + right.ankle[1]) / 2;
const [neckForward, , neckHeight] = axis(pelvis, neck);
const roundCm = metres => Math.round(metres * 100) / 100;

export const referenceStance = {
  height: referenceHeight,
  width: roundCm(widthPixels * metresPerPixel),
  stagger: roundCm(staggerPixels * metresPerPixel),
  pelvisForward: (pelvis[1] - ankleForward) * metresPerPixel,
  pitch: Math.atan2(neckForward, neckHeight),
  turn: Math.round(-Math.atan2(shoulderForward, shoulderWidth) * degrees),
};

function armDirections({shoulder, elbow, wrist}) {
  return {upper:unit(axis(shoulder, elbow)), lower:unit(axis(elbow, wrist))};
}

export const referenceArmDirections = {
  left: armDirections(left),
  right: armDirections(right),
};

function kneeAngle({hip, knee, ankle}) {
  const thigh = unit(axis(hip, knee)), shin = unit(axis(knee, ankle));
  return Math.acos(thigh.reduce((dot, value,i) => dot + value * shin[i], 0));
}

export const referenceKnees = {left:kneeAngle(left), right:kneeAngle(right)};

function fitArm({upper, lower}) {
  // Remove the base chest orientation, then solve the shared shoulder/elbow plane.
  const chest = direction => rotateZ(rotateY(direction, -referenceStance.pitch), -referenceStance.turn / degrees);
  const u = chest(upper), v = chest(lower);
  const swing = -Math.asin(u[0]);
  const spread = Math.atan2(u[1], -u[2]);
  const forearm = rotateY(rotateX(v, -spread), -swing);
  const twist = Math.atan2(forearm[1], forearm[0]);
  const elbow = Math.atan2(Math.hypot(forearm[0], forearm[1]), -forearm[2]);
  return {spread, swing, twist, elbow};
}

export const referenceArms = Object.fromEntries(
  Object.entries(referenceArmDirections).flatMap(([side, direction]) =>
    Object.entries(fitArm(direction)).map(([joint, angle]) => [side + '_' + joint, angle])),
);

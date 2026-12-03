import {Euler, Matrix4, Quaternion, Vector3, MathUtils} from './three.module.js';

// Studio travel, in degrees. Positive yaw points toward screen right in the
// frontal view; positive pitch lifts the chin. Reserve some travel at diagonals.
export const HEAD_LIMITS = {yaw: 50, up: 32, down: 24};

export function pitchLimits(yaw) {
  const scale = 1 - 0.4 * (yaw / HEAD_LIMITS.yaw) ** 2;
  return {min: -Math.round(HEAD_LIMITS.down * scale), max: Math.round(HEAD_LIMITS.up * scale)};
}

export function normalizeHeadPose(pose) {
  const degrees = value => Number.isFinite(value) ? Math.round(value) : 0;
  const yaw = MathUtils.clamp(degrees(pose?.yaw), -HEAD_LIMITS.yaw, HEAD_LIMITS.yaw);
  const {min, max} = pitchLimits(yaw);
  return {yaw, pitch: MathUtils.clamp(degrees(pose?.pitch), min, max)};
}

// Acquisition envelope relative to the fixed bust, before any head rotation.
export const HEAD_CAMERA_LIMITS = Object.freeze({yaw: 84, up: 54, down: 46});

export function cameraHeadTarget(direction) {
  const yaw = Math.atan2(direction.x, direction.z) * 180 / Math.PI;
  const pitch = Math.atan2(direction.y, Math.hypot(direction.x, direction.z)) * 180 / Math.PI;
  const vertical = pitch >= 0 ? HEAD_CAMERA_LIMITS.up : HEAD_CAMERA_LIMITS.down;
  if (direction.z <= 0 || Math.hypot(yaw / HEAD_CAMERA_LIMITS.yaw, pitch / vertical) > 1 + 1e-12)
    return {yaw: 0, pitch: 0, inRange: false};
  // Small glances can be made with the eyes alone. Reserve neck motion for
  // larger excursions, particularly for upward gaze where lid clearance is small.
  const share = (angle, onset, fraction) => Math.sign(angle) * Math.max(0, Math.abs(angle) - onset) * fraction;
  const headYaw = MathUtils.clamp(share(yaw, 4, .78), -HEAD_LIMITS.yaw, HEAD_LIMITS.yaw);
  const {min,max} = pitchLimits(headYaw);
  return {yaw: headYaw, pitch: MathUtils.clamp(share(pitch, pitch > 0 ? 8 : 3, .87), min, max), inRange: true};
}

export class HeadFollowMotion {
  constructor() { this.reset({yaw: 0, pitch: 0}); }
  reset(pose) {
    this.pose = {...pose};
    this.velocity = {yaw: 0, pitch: 0};
    this.start = null;
    this.last = null;
  }
  update(time, target) {
    const dt = this.last === null ? 0 : time - this.last;
    this.last = time;
    if (dt < 0 || dt > 5) {
      this.reset(this.pose);
      return false;
    }
    if (this.start === null) {
      if (Math.hypot(target.yaw-this.pose.yaw, target.pitch-this.pose.pitch) < .04) return false;
      this.start = time + .26;
    }
    if (time <= this.start) return false;
    // Analytical critically damped response, with bounded angular travel.
    // The eye saccade starts before the neck is recruited.
    const step = Math.min(dt, time-this.start), omega = 7, decay = Math.exp(-omega*step);
    let settled = true;
    for (const axis of ['yaw', 'pitch']) {
      const error = this.pose[axis]-target[axis], v = this.velocity[axis];
      const tangent = v + omega*error;
      const next = target[axis] + (error+tangent*step)*decay;
      const delta = next-this.pose[axis], travel = 110*step;
      this.pose[axis] += MathUtils.clamp(delta, -travel, travel);
      this.velocity[axis] = MathUtils.clamp((v-omega*tangent*step)*decay, -110, 110);
      if (Math.abs(this.pose[axis]-target[axis]) < .015 && Math.abs(this.velocity[axis]) < .1) {
        this.pose[axis] = target[axis];
        this.velocity[axis] = 0;
      } else settled = false;
    }
    this.pose.yaw = MathUtils.clamp(this.pose.yaw, -HEAD_LIMITS.yaw, HEAD_LIMITS.yaw);
    const {min,max} = pitchLimits(this.pose.yaw);
    this.pose.pitch = MathUtils.clamp(this.pose.pitch, min, max);
    if (settled) this.start = null;
    return true;
  }
}

export class HeadPoseRig {
  constructor(model, rest, symmetry) {
    const joints = model.jointsWorld, names = model.meta.jointNames;
    const neck = names.indexOf('neck'), head = names.indexOf('head');
    this.base = new Vector3().fromArray(joints, 3 * neck);
    this.upper = new Vector3().fromArray(joints, 3 * head);
    this.base.x = this.upper.x = symmetry?.planeXMetres ?? this.upper.x;
    this.rotation = new Quaternion();
    this.lowerRotation = new Quaternion();
    this.upperRotation = new Quaternion();
    this.frame = new Matrix4();
    this.inverse = new Matrix4();
    const lower = new Float32Array(model.numVertices), upper = new Float32Array(model.numVertices);
    const span = this.upper.y - this.base.y;
    for (let i = 0; i < model.numVertices; i++) {
      if (model.componentId[i] !== 0) {
        lower[i] = upper[i] = 1;
        continue;
      }
      const height = (rest[3*i+1] - this.base.y) / span;
      const lateral = Math.abs(rest[3*i] - this.base.x);
      // Raise the transition beside the neck so the cropped shoulders stay put.
      const shoulder = MathUtils.smoothstep(lateral, .038, .077);
      lower[i] = MathUtils.smoothstep(height - .31 * shoulder, -.06, .68);
      const headWeight = 1 - model.skinningWeights[neck * model.numVertices + i];
      upper[i] = lower[i] * Math.max(MathUtils.smoothstep(headWeight, .025, .86),
        MathUtils.smoothstep(height, 1.03, 1.32));
    }
    // Share weights across the fitted native topology, including the jawline.
    for (let i = 0; i < (symmetry?.donors.length ?? 0); i++) {
      const a = symmetry.donors[i], b = symmetry.recipients[i];
      lower[a] = lower[b] = (lower[a] + lower[b]) / 2;
      upper[a] = upper[b] = (upper[a] + upper[b]) / 2;
    }
    this.lower = lower;
    this.upperWeight = upper;
    this.sources = model.uvSource;
    this.count = model.numVertices;
    this.musclePairs = symmetry?.sternocleidomastoidPairs ?? [];
    this.setPose({yaw: 0, pitch: 0});
  }

  setPose({yaw, pitch}) {
    this.active = Boolean(yaw || pitch);
    const tension = MathUtils.smoothstep(Math.abs(yaw), 0, HEAD_LIMITS.yaw);
    // The side opposite the turn contracts. The lengthened side loses a
    // little of its resting relief. Fields are stored in micrometres.
    this.positiveRelief = tension * (yaw < 0 ? 1 : -.18) * 1e-6;
    this.negativeRelief = tension * (yaw > 0 ? 1 : -.18) * 1e-6;
    const radians = Math.PI / 180;
    const euler = new Euler(-pitch*radians, yaw*radians, 0, 'YXZ');
    this.rotation.setFromEuler(euler);
    // Most axial rotation occurs in the upper neck. Flexion/extension is
    // distributed more broadly through the lower cervical segments.
    this.lowerRotation.setFromEuler(euler.set(euler.x * .65, euler.y * .40, 0));
    this.upperRotation.copy(this.lowerRotation).invert().multiply(this.rotation);
    const origin = new Vector3().sub(this.upper).applyQuaternion(this.upperRotation)
      .add(this.upper).sub(this.base).applyQuaternion(this.lowerRotation).add(this.base);
    this.frame.makeRotationFromQuaternion(this.rotation).setPosition(origin);
    this.inverse.copy(this.frame).invert();
  }

  // Skin in bust space, then express the result in the rigid skull frame.
  // Eyes, lashes, scalp attachments and facial morphs all use that same frame.
  inHeadFrame(source, output) {
    if (!this.active) return source;
    if (source !== output) output.set(source);
    if (this.positiveRelief) {
      for (const [positive, negative, dx, dz] of this.musclePairs) {
        output[3*positive] += dx*this.positiveRelief;
        output[3*positive+2] += dz*this.positiveRelief;
        output[3*negative] -= dx*this.negativeRelief;
        output[3*negative+2] += dz*this.negativeRelief;
      }
    }
    const point = new Vector3(), turn = new Quaternion();
    for (let i = 0; i < this.count; i++) {
      const lo = this.lower[i], hi = this.upperWeight[i];
      if (lo === 1 && hi === 1) continue;
      point.fromArray(output, 3*i);
      if (hi) point.sub(this.upper).applyQuaternion(turn.identity().slerp(this.upperRotation, hi)).add(this.upper);
      if (lo) point.sub(this.base).applyQuaternion(turn.identity().slerp(this.lowerRotation, lo)).add(this.base);
      point.applyMatrix4(this.inverse).toArray(output, 3*i);
    }
    for (let i = this.count; i < output.length / 3; i++) {
      const src = this.sources[i] * 3;
      output[3*i] = output[src];
      output[3*i+1] = output[src+1];
      output[3*i+2] = output[src+2];
    }
    return output;
  }
}

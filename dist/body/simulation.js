import loadMujoco from '../vendor/mujoco/mujoco.js';
import {armBodies, dimensions, initialPose, modelXML, terrainPose, groundHeight, sides, timestep, duration} from './scene.js';
import {LiveRecovery} from './recovery.js';

export const loadPhysics = () => loadMujoco();
const read = (array, item, size) => Array.from(array.subarray(item * size, (item + 1) * size));
const pushTime = .85;
const pushDuration = .16;
const tapDuration = .12;
const traceFrames = 3000;
const airborneLimit = .08;
const slipLimit = .075;

function soleClearance(data, geom, halfSize, ground) {
  const center = geom * 3, matrix = geom * 9;
  let minimum = Infinity;
  for (const x of [-halfSize[0], halfSize[0]]) {
    for (const y of [-halfSize[1], halfSize[1]]) {
      const z = -halfSize[2];
      const axis = row => data.geom_xpos[center + row] + data.geom_xmat[matrix + row*3] * x +
        data.geom_xmat[matrix + row*3+1] * y + data.geom_xmat[matrix + row*3+2] * z;
      minimum = Math.min(minimum, axis(2) - groundHeight(ground, axis(0), axis(1)));
    }
  }
  return minimum;
}

export class StandingSimulation {
  constructor(engine, settings) {
    this.engine = engine;
    this.settings = {...settings};
    this.dimensions = dimensions(settings);
    this.initial = initialPose(settings, this.dimensions);
    if (!this.initial.feasible) return;
    const {mjtObj: types} = engine;
    const model = this.model = engine.MjModel.from_xml_string(modelXML(settings, this.dimensions, this.initial));
    this.data = new engine.MjData(model);
    const id = (type, name) => engine.mj_name2id(model, type.value, name);
    this.pelvis = id(types.mjOBJ_BODY, 'pelvis');
    this.torso = id(types.mjOBJ_BODY, 'torso');
    this.neckMount = read(model.site_pos, id(types.mjOBJ_SITE, 'neck'), 3);
    this.poseBodies = ['pelvis', 'torso', ...sides.flatMap(side => ['thigh', 'shin', 'foot', ...armBodies].map(part => side + '_' + part))]
      .map(name => [name, id(types.mjOBJ_BODY, name)]);
    this.bodyIDs = Object.fromEntries(this.poseBodies);
    this.soles = Object.fromEntries(sides.map(side => [side, id(types.mjOBJ_GEOM, side + '_sole')]));
    this.groundIDs = [id(types.mjOBJ_GEOM, 'ground'), id(types.mjOBJ_GEOM, 'step')].filter(index => index >= 0);
    this.joints = Object.fromEntries(Object.keys(this.initial.targets).map(name => {
      const index = id(types.mjOBJ_JOINT, name);
      return [name, {index, q: model.jnt_qposadr[index], v: model.jnt_dofadr[index], actuator: id(types.mjOBJ_ACTUATOR, name)}];
    }));
    this.mass = model.body_mass.reduce((sum, mass) => sum + mass, 0);
    this.reset();
  }

  reset(mode = 'comparison') {
    const {engine, model, data, initial} = this;
    engine.mj_resetData(model, data);
    model.opt.disableactuator = 1;
    for (const [name, {q}] of Object.entries(this.joints)) data.qpos[q] = initial.targets[name];
    engine.mj_forward(model, data);
    this.footOrigins = Object.fromEntries(sides.map(side => [side, read(data.geom_xpos, this.soles[side], 3)]));
    this.centerTarget = read(data.subtree_com, this.pelvis, 3);
    this.maxSlip = {left: 0, right: 0};
    this.lowestPelvis = data.qpos[2];
    this.airborne = 0;
    this.longestAirborne = 0;
    this.frames = [];
    this.impacts = [];
    this.tapCount = 0;
    this.activeImpact = null;
    this.lastDisturbance = null;
    this.mode = mode;
    this.recovery = mode === 'live' ? new LiveRecovery(this.dimensions, initial) : null;
    this.steps = 0;
    this.result = 'running';
    this.state = this.observe();
  }

  observe() {
    const {engine, data, settings} = this;
    const terrain = terrainPose(settings);
    engine.mj_subtreeVel(this.model, data);
    const feet = Object.fromEntries(sides.map((side, index) => {
      const [x, y, z] = read(data.geom_xpos, this.soles[side], 3);
      const [ox, oy, oz] = this.footOrigins[side];
      const slip = Math.hypot((x - ox) * Math.cos(terrain.pitch) -
        (z - oz) * Math.sin(terrain.pitch), y - oy);
      const target = this.initial.ankles[index];
      return [side, {position: [x, y, z], target: [target.x, target.y, target.z], slip, contacts: 0,
        points: [], clearance: soleClearance(data, this.soles[side], this.dimensions.foot, terrain), minDistance: null}];
    }));
    let bodyContact = false;
    const contacts = data.contact;
    for (let i = 0; i < data.ncon; i++) {
      const contact = contacts.get(i);
      const {geom1, geom2, dist, efc_address: constraint} = contact;
      const geom = this.groundIDs.includes(geom1) ? geom2 : this.groundIDs.includes(geom2) ? geom1 : -1;
      if (geom >= 0 && constraint >= 0) {
        const side = sides.find(side => this.soles[side] === geom);
        if (side) {
          const foot = feet[side];
          foot.contacts++;
          foot.points.push(Array.from(contact.pos));
          foot.minDistance = Math.min(foot.minDistance ?? dist, dist);
        } else bodyContact = true;
      }
      contact.delete();
    }
    contacts.delete();
    return {
      time: this.steps * timestep,
      centerOfMass: read(data.subtree_com, this.pelvis, 3), centerVelocity: read(data.subtree_linvel, this.pelvis, 3),
      root: read(data.qpos, 0, 7), rootVelocity: read(data.qvel, 0, 6),
      joints: Object.fromEntries(Object.entries(this.joints).map(([name, {q, v, index}]) =>
        [name, {position: data.qpos[q], velocity: data.qvel[v], gravityTorque: data.qfrc_bias[v],
          anchor: read(data.xanchor, index, 3), axis: read(data.xaxis, index, 3)}])),
      targets: {...this.initial.targets}, feet, bodyContact, mass: this.mass, scale: this.dimensions.scale,
      centerTarget: this.centerTarget.slice(), footOrigins: {...this.footOrigins},
      terrain, disturbanceAge: this.lastDisturbance === null ? null : this.steps * timestep - this.lastDisturbance,
    };
  }

  tap(body, point, direction, magnitude = this.settings.push) {
    if (this.mode !== 'live' || this.result !== 'running' || this.activeImpact || !(magnitude > 0)) return false;
    const id = this.bodyIDs[body];
    if (id === undefined) return false;
    const time = this.steps * timestep;
    const impact = {body, time, seconds: tapDuration, point: [...point], force: direction.map(v => v * magnitude)};
    this.activeImpact = impact;
    this.tapCount++;
    this.impacts.push(impact);
    if (this.impacts.length > 256) this.impacts.shift();
    return true;
  }

  applyForce(elapsed) {
    this.data.xfrc_applied.fill(0);
    if (this.activeImpact && elapsed >= this.activeImpact.time + this.activeImpact.seconds - 1e-9) this.activeImpact = null;
    const impact = this.activeImpact;
    const scheduled = this.mode === 'comparison' && elapsed >= pushTime && elapsed < pushTime + pushDuration;
    if (!impact && (!scheduled || !this.settings.push)) return null;
    const id = impact ? this.bodyIDs[impact.body] : this.torso;
    const force = impact?.force ?? [this.settings.push,0,0];
    const center = read(this.data.xipos, id, 3);
    const [dx,dy,dz] = impact ? impact.point.map((v,i) => v - center[i]) : [0,0,0];
    const [x,y,z] = force;
    const torque = [dy*z-dz*y, dz*x-dx*z, dx*y-dy*x];
    this.data.xfrc_applied.set([...force, ...torque], id * 6);
    this.lastDisturbance = impact?.time ?? pushTime;
    return {body: impact?.body ?? 'torso', force, torque};
  }

  step(controller) {
    if (this.result !== 'running') return;
    const {engine, model, data} = this;
    const control = this.recovery ? this.recovery.control(this.state,controller) : controller(this.state);
    model.opt.disableactuator = control.targets ? 0 : 1;
    for (const [name, {v, actuator}] of Object.entries(this.joints)) {
      data.ctrl[actuator] = control.targets?.[name] ?? this.state.joints[name].position;
      data.qfrc_applied[v] = control.torques?.[name] ?? 0;
    }
    const elapsed = this.steps * timestep;
    const wrench = this.applyForce(elapsed);
    control.rootAssist?.forEach((value,i) => { data.xfrc_applied[6*this.pelvis+i] += value; });
    engine.mj_step(model, data);
    if (this.steps % 10 === 0) {
      const appliedTorques = Object.fromEntries(Object.entries(this.joints).map(([name, {actuator, v}]) =>
        [name, data.actuator_force[actuator] + data.qfrc_applied[v]]));
      this.frames.push({state: this.state, control, appliedTorques, push: this.mode === 'comparison' ? wrench?.force[0] ?? 0 : 0, wrench});
      if (this.frames.length > traceFrames) this.frames.splice(0, 50);
    }
    this.steps++;
    engine.mj_forward(model, data);
    this.state = this.observe();
    const {root, feet, bodyContact} = this.state;
    this.lowestPelvis = Math.min(this.lowestPelvis, root[2]);
    for (const side of sides) this.maxSlip[side] = Math.max(this.maxSlip[side], feet[side].slip);
    this.airborne = sides.some(side => feet[side].contacts) ? 0 : this.airborne + timestep;
    this.longestAirborne = Math.max(this.longestAirborne, this.airborne);
    if (this.recovery) return;
    if (bodyContact || root[2] < this.initial.hip[2] - .22) this.result = 'fallen';
    else if (Math.max(...Object.values(this.maxSlip)) > slipLimit || this.airborne > airborneLimit) this.result = 'moved';
    else if (this.mode === 'comparison' && this.steps >= Math.round(duration / timestep)) {
      this.result = sides.every(side => feet[side].contacts) ? 'standing' : 'moved';
    }
  }

  transforms() {
    return Object.fromEntries(this.poseBodies.map(([name, id]) =>
      [name, {position: read(this.data.xpos, id, 3), quaternion: read(this.data.xquat, id, 4)}]));
  }

  report() {
    const recovery = this.recovery && {
      phase:this.recovery.phase, steps:this.recovery.steps, landings:this.recovery.landings, falls:this.recovery.falls,
      getups:this.recovery.getups, events:this.recovery.events,
    };
    return {
      result: this.initial.feasible ? this.result : 'unreachable', settings: this.settings, mode: this.mode,
      initial: this.initial, dimensions: this.dimensions, mass: this.mass,
      maxSlip: this.maxSlip, lowestPelvis: this.lowestPelvis, longestAirborne: this.longestAirborne,
      finalState: this.state, frames: this.frames ?? [], impacts: this.impacts ?? [], tapCount: this.tapCount ?? 0, recovery,
    };
  }

  dispose() {
    this.data?.delete();
    this.model?.delete();
  }
}

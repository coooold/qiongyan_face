import assert from 'node:assert/strict';
import {armJoints, defaults, duration, sides} from '../dist/body/scene.js';
import {StandingSimulation, loadPhysics} from '../dist/body/simulation.js';
import {balanceController, passiveController} from '../dist/body/controller.js';
import {referenceArmDirections, referenceKnees, referenceStance} from '../dist/body/pose-reference.js';

const engine = await loadPhysics();
const cases = [
  ['standard flat', {}],
  ['standard uphill', {ground:'ramp'}],
  ['standard step', {ground:'step'}],
  ['compact step', {height:1.58, legRatio:.46, ground:'step'}],
  ['tall uphill with turn and crouch', {
    height:1.91, legRatio:.54, torsoShare:.62, ground:'ramp', stagger:.12, crouch:.13, turn:20,
  }],
  ['downhill with stagger', {ground:'ramp', slope:-15, stagger:.13, turn:25, crouch:.12}],
  ['high step with stagger', {ground:'step', step:.25, stagger:.20, turn:-25, crouch:.15}],
  ['wide stance uphill', {ground:'ramp', slope:12, width:.40, stagger:.09}],
];
const records = [];
const close = (value, expected, tolerance) => assert(Math.abs(value - expected) < tolerance, value);
function run(sim, controller) {
  let minClearance = 0;
  while (sim.result === 'running') {
    sim.step(controller);
    minClearance = Math.min(minClearance, ...sides.map(side => sim.state.feet[side].clearance));
  }
  return minClearance;
}
for (const [name, overrides] of cases) {
  const settings = {...defaults, ...overrides};
  const sim = new StandingSimulation(engine, settings);
  const off = new StandingSimulation(engine, settings);
  try {
    assert(sim.initial.feasible, name);
    assert.equal(sim.model.nq - sim.model.nv, 1, 'free pelvis quaternion');
    assert.equal(sim.model.neq, 0, 'no equality constraints fixing the feet or root');
    assert.deepEqual(sim.state, off.state, 'both policies begin with exactly the same observation');
    for (const side of sides) {
      assert.equal(sim.state.feet[side].contacts, 4, name);
      close(sim.state.feet[side].clearance, 0, .0003);
    }
    const start = sim.state, minimumClearance = run(sim, balanceController);
    assert.equal(sim.result, 'standing', name);
    assert.equal(sim.state.time, duration);
    assert(sim.state.feet.left.contacts > 0 && sim.state.feet.right.contacts > 0);
    assert(minimumClearance > -.004, name + ': sole penetration exceeds 4 mm');
    assert(Math.max(...Object.values(sim.maxSlip)) < .035, name + ': excessive foot drift');
    assert(sim.frames.find(frame => frame.push === settings.push && frame.state.time >= .85));
    assert(sim.frames.some(frame => Object.values(frame.appliedTorques).some(torque => Math.abs(torque) > 1)));
    assert(sim.frames.every(frame => Object.values(frame.appliedTorques).every(Number.isFinite)));
    assert.notDeepEqual(sim.state.root, start.root, 'pelvis moved through physical integration');
    run(off, passiveController);
    assert.equal(off.result, 'fallen', name);
    assert(off.state.time < duration);
    assert(off.frames.every(frame => Object.values(frame.appliedTorques).every(torque => torque === 0)));
    records.push({name, massKg:sim.mass, onSeconds:sim.state.time, offSeconds:off.state.time,
      maximumSlipMm:1000*Math.max(...Object.values(sim.maxSlip)), minimumClearanceMm:1000*minimumClearance});
    if (name === 'standard flat') {
      const previous = sim.report();
      sim.reset();
      assert.deepEqual(sim.state, start);
      run(sim, balanceController);
      assert.deepEqual(sim.report(), previous, 'reset reproduces the recorded trace');
    }
  } finally {
    sim.dispose();
    off.dispose();
  }
}
const flat = new StandingSimulation(engine, defaults);
const compact = new StandingSimulation(engine, {...defaults, height:1.58, legRatio:.46});
const wide = new StandingSimulation(engine, {...defaults, width:.40});
try {
  close(flat.initial.ankles[0].y-flat.initial.ankles[1].y, referenceStance.width, 1e-8);
  close(flat.initial.ankles[0].x-flat.initial.ankles[1].x, referenceStance.stagger, 1e-8);
  for (const side of sides) {
    close(flat.initial.targets[side+'_knee'], referenceKnees[side], 6*Math.PI/180);
    for (const [type, part] of [['upper', 'upperarm'], ['lower', 'forearm']]) {
      const body = flat.bodyIDs[side+'_'+part];
      const direction = [2,5,8].map(index => -flat.data.xmat[body*9+index]);
      const expected = referenceArmDirections[side][type];
      direction.forEach((value, index) => close(value, expected[index], 1e-7));
    }
  }
  assert.notEqual(flat.mass, compact.mass);
  assert.notDeepEqual([...flat.model.body_inertia], [...compact.model.body_inertia]);
  assert.notDeepEqual([...flat.model.geom_size], [...compact.model.geom_size]);
  assert.notDeepEqual([...flat.model.body_pos], [...compact.model.body_pos]);
  assert.notDeepEqual(flat.initial.targets, compact.initial.targets);
  assert.notEqual(flat.initial.hip[2], compact.initial.hip[2]);
  assert.equal(flat.mass, wide.mass, 'stance width does not scale the hip bones or pelvis');
  assert.notDeepEqual(flat.initial.targets, wide.initial.targets);
} finally {
  flat.dispose();
  compact.dispose();
  wide.dispose();
}
const unreachable = new StandingSimulation(engine, {
  ...defaults, height:1.52, legRatio:.44, ground:'step', step:.30, stagger:.4, crouch:.30,
});
assert.equal(unreachable.report().result, 'unreachable');
const highForce = new StandingSimulation(engine, {...defaults, ground:'ramp', slope:20, push:260});
try {
  run(highForce, balanceController);
  assert(['moved', 'fallen'].includes(highForce.result), 'excessive disturbance requires a step');
  assert(highForce.state.time < duration);
} finally {
  highForce.dispose();
}
const live = new StandingSimulation(engine, defaults);
const fixed = new StandingSimulation(engine, defaults);
let liveResult;
const fixedArms = state => {
  const control = balanceController(state);
  for (const name of Object.keys(control.targets)) {
    if (armJoints.includes(name.split('_')[1])) control.targets[name] = state.targets[name];
  }
  return control;
};
function torsoUp(sim) {
  const [w,x,y,z] = sim.transforms().torso.quaternion;
  return [2*(x*z+w*y), 2*(y*z-w*x), 1-2*(x*x+y*y)];
}
const torsoTilt = (sim, before) => Math.acos(Math.min(1,
  torsoUp(sim).reduce((dot, value,i) => dot + value * before[i], 0)));
try {
  live.reset('live');
  fixed.reset('live');
  for (let i = 0; i < 500; i++) {
    live.step(balanceController);
    fixed.step(fixedArms);
  }
  const torsoPosition = live.transforms().torso.position;
  const point = [torsoPosition[0] + .12,torsoPosition[1],torsoPosition[2] + .30];
  const wrenchDirection = [-.8,-.6,0];
  const start = live.state.time;
  const initialShoulder = live.state.joints.left_swing.position;
  const activeUp = torsoUp(live), fixedUp = torsoUp(fixed);
  assert(live.tap('torso', point, wrenchDirection));
  assert(fixed.tap('torso', point, wrenchDirection));
  assert(!live.tap('torso', point, wrenchDirection), 'one push per active pulse');
  let activeTilt = 0, fixedTilt = 0;
  for (let i = 0; i < 250; i++) {
    live.step(balanceController);
    fixed.step(fixedArms);
    if (i < 100) {
      activeTilt = Math.max(activeTilt, torsoTilt(live, activeUp));
      fixedTilt = Math.max(fixedTilt, torsoTilt(fixed, fixedUp));
    }
  }
  assert(activeTilt < fixedTilt, 'arm response limits early torso sway for the reference shove');
  assert(!live.activeImpact);
  assert.equal(live.tapCount, 1);
  const forceFrames = live.frames.filter(frame => frame.wrench);
  assert.equal(forceFrames.length, 6, 'six 50 Hz samples during a 120 ms pulse');
  const magnitude = Math.hypot(...forceFrames[0].wrench.force);
  close(magnitude, defaults.push, 1e-7);
  assert(forceFrames.some(frame => Math.hypot(...frame.wrench.torque) > 1));
  const early = live.frames.find(frame => frame.state.time >= start + .04);
  assert.equal(early.control.footGain, 0);
  assert(Math.abs(early.control.targets.left_swing - live.initial.targets.left_swing) > .018);
  const deflection = Math.max(...live.frames
    .filter(frame => frame.state.time >= start)
    .map(frame => Math.abs(frame.state.joints.left_swing.position - initialShoulder)));
  assert(deflection > .035, 'shoulder moved through dynamics');
  for (let i = 0; i < 4250; i++) live.step(balanceController);
  assert.equal(live.result, 'running');
  assert.equal(live.state.time, 10);
  assert(sides.every(side => live.state.feet[side].contacts >= 2));
  assert(Math.max(...Object.values(live.maxSlip)) < .02);
  liveResult = {seconds:live.state.time, taps:live.tapCount, shoulderDegrees:deflection*180/Math.PI,
    torsoWithArmDegrees:activeTilt*180/Math.PI, torsoWithFixedArmDegrees:fixedTilt*180/Math.PI,
    maximumSlipMm:1000*Math.max(...Object.values(live.maxSlip))};
} finally {
  live.dispose();
  fixed.dispose();
}

const recoveries = [];
for (const [ground, force, direction, expectFall] of [
  ['flat',350,[-.8,-.6,0],false],
  ['flat',800,[-.8,-.6,0],true],
  ['ramp',800,[-1,0,0],true],
  ['step',700,[-1,0,0],true],
]) {
  const sim = new StandingSimulation(engine,{...defaults,ground});
  try {
    sim.reset('live');
    for (let i = 0; i < 500; i++) sim.step(balanceController);
    const [x,y,z] = sim.transforms().torso.position;
    assert(sim.tap('torso',[x+.12,y,z+.30],direction,force));
    let swingClearance = 0;
    for (let i = 0; i < 6500; i++) {
      const previous = sim.state.root.slice(0,3);
      sim.step(balanceController);
      const displacement = Math.hypot(...sim.state.root.slice(0,3).map((value,j) => value-previous[j]));
      assert(displacement < .04, 'root pose advances continuously through physics');
      if (sim.recovery.phase === 'step') {
        const foot = sim.state.feet[sim.recovery.swing.side];
        swingClearance = Math.max(swingClearance,foot.clearance);
      }
    }
    const {recovery} = sim.report();
    close(sim.data.time,14,1e-5);
    assert.equal(sim.state.time,14);
    assert.equal(sim.result,'running');
    assert.equal(recovery.phase,'balance',ground + ' returned to standing balance');
    assert(sides.every(side => sim.state.feet[side].contacts));
    if (expectFall) {
      assert(recovery.falls > 0 && recovery.getups > 0, ground);
      assert(recovery.events.some(event => event.phase === 'fallen'));
      assert(recovery.events.some(event => event.phase === 'getup'));
      assert(sim.frames.some(frame => frame.control.rootAssist?.[2] > 0));
      assert.equal(sim.frames.at(-1).control.rootAssist,undefined);
      assert(sim.tap('torso',sim.transforms().torso.position,[0,1,0],90), 'can take another push after a get-up');
    } else {
      assert.equal(recovery.falls,0);
      assert(recovery.landings >= 1, 'a relocated foot landed');
      assert(swingClearance > .035, 'the stepping foot cleared the ground');
      assert(sim.frames.every(frame => !frame.control.rootAssist));
    }
    recoveries.push({ground,force,steps:recovery.steps,landings:recovery.landings,falls:recovery.falls,
      getups:recovery.getups,events:recovery.events,swingClearance});
  } finally {
    sim.dispose();
  }
}
console.log(JSON.stringify({scenarios:records, unreachable:unreachable.initial.reason,
  highForce:{result:highForce.result, seconds:highForce.state.time}, live:liveResult, recoveries}, null, 2));

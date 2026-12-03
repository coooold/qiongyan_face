import assert from 'node:assert/strict';
import {defaults, duration, sides} from '../dist/body/scene.js';
import {StandingSimulation, loadPhysics} from '../dist/body/simulation.js';
import {balanceController, passiveController} from '../dist/body/controller.js';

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
    assert(Math.max(...Object.values(sim.maxSlip)) < .025, name + ': excessive foot drift');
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
  assert.equal(highForce.result, 'moved');
  assert(highForce.state.time < duration);
} finally {
  highForce.dispose();
}
console.log(JSON.stringify({scenarios:records, unreachable:unreachable.initial.reason, highForce:highForce.state.time}, null, 2));

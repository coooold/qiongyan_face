import {defaults, duration, timestep} from './scene.js';
import {loadPhysics, StandingSimulation} from './simulation.js';
import {balanceController, passiveController} from './controller.js';
import {createView} from './view.js';
import {blinkWeightAt} from './head.js';

const byId = id => document.getElementById(id);
const form = byId('settings');
const balance = byId('balance');
const indicators = byId('indicators');
const notice = byId('notice');
const summary = byId('summary');
const compare = byId('compare');
const liveButton = byId('live');
const exportButton = byId('export');
const charge = byId('charge');
const forceMeter = byId('force-meter');
const chargedForce = milliseconds => Math.round(90 + (forceMeter.max-90)*Math.min(1, milliseconds/1250));
const phases = {balance:'实时平衡', step:'迈步回稳', fallen:'倒地', getup:'正在起身'};
const presets = {
  default: {height: 1.74, legRatio: .49, torsoShare: .64},
  compact: {height: 1.58, legRatio: .46, torsoShare: .64},
  tall: {height: 1.91, legRatio: .54, torsoShare: .62},
};
const labels = {idle:'待运行', running:'进行中', standing:'站稳 5 秒', fallen:'失稳 · 需要移脚',
  moved:'脚位失守 · 需要移脚', unreachable:'需要移脚'};
const centimeters = metres => (100 * metres).toFixed(1) + ' cm';
const direction = (value, positive, negative) =>
  centimeters(Math.abs(value)) + (Math.abs(value) < .0005 ? '' : ' ' + (value > 0 ? positive : negative));
const roundedCm = metres => Math.round(100 * metres) + ' cm';
const formats = {height:roundedCm, legRatio:v=>Math.round(v*100)+'%', torsoShare:v=>Math.round(v*100)+'%',
  width:roundedCm, stagger:roundedCm, crouch:roundedCm, turn:v=>v+'°', slope:v=>v+'°', step:roundedCm, push:v=>v+' N',
  yaw:v=>v+'°', pitch:v=>v+'°', smile:v=>v+'%'};
const entries = Object.keys(defaults);
let engine, view, trials, live, mode = 'live', comparing = false;
let blinkStart = null, lastFrame = 0, budget = 0, framePending = false;
const outputs = Object.fromEntries([...document.querySelectorAll('[data-value]')].map(element => [element.dataset.value, element]));
const display = input => {
  if (formats[input.name]) outputs[input.name].value = formats[input.name](Number(input.value));
};
const selected = () => balance.checked ? trials?.on : trials?.off;
const animating = () => mode === 'live' ? live?.result === 'running' : comparing;

function settingsFromForm() {
  return Object.fromEntries(entries.map(key => {
    const value = form.elements[key].value;
    return [key, key === 'ground' ? value : Number(value)];
  }));
}

function updateSettingsUI(settings) {
  for (const key of entries) display(form.elements[key]);
  byId('slope-field').hidden = settings.ground !== 'ramp';
  byId('step-field').hidden = settings.ground !== 'step';
  for (const button of form.querySelectorAll('[data-preset]')) {
    const match = Object.entries(presets[button.dataset.preset]).every(([name, value]) => settings[name] === value);
    button.setAttribute('aria-pressed', String(match));
  }
}

function rebuild() {
  const settings = settingsFromForm();
  updateSettingsUI(settings);
  if (trials) Object.values(trials).forEach(trial => trial.sim.dispose());
  live?.dispose();
  live = new StandingSimulation(engine, settings);
  const on = new StandingSimulation(engine, settings);
  const off = new StandingSimulation(engine, settings);
  trials = {on:{sim:on, controller:balanceController}, off:{sim:off, controller:passiveController}};
  const feasible = on.initial.feasible;
  notice.hidden = feasible;
  notice.textContent = feasible ? '' : '需要移脚。' + on.initial.reason;
  view.configure(live);
  startLive();
}

function refresh() {
  const current = mode === 'live' ? live : selected().sim;
  for (const [mode, {sim}] of Object.entries(trials)) {
    const row = byId(mode);
    const result = !sim.initial.feasible ? 'unreachable' : sim.steps ? sim.result : 'idle';
    row.dataset.active = String(current === sim);
    row.dataset.result = result;
    row.cells[1].textContent = labels[result];
    row.cells[2].textContent = sim.steps ? sim.state.time.toFixed(2) + ' s' : '—';
    row.cells[3].textContent = sim.steps ? centimeters(Math.max(...Object.values(sim.maxSlip))) : '—';
  }
  const sim = current;
  const state = sim.state;
  const status = !sim.initial.feasible ? 'unreachable' : sim.steps ? sim.result : 'idle';
  const title = mode === 'live' ? phases[sim.recovery?.phase ?? 'balance'] : (balance.checked ? '介入开启' : '介入关闭');
  const elapsed = state ? state.time.toFixed(1) + (mode === 'live' ? ' s' : ' / 5.0 s') : '';
  const pulse = sim.activeImpact ? ' · 受力中' : mode === 'live' && sim.tapCount ? ` · 推力 ${sim.tapCount} 次` : '';
  const stageStatus = byId('stage-status');
  stageStatus.dataset.phase = sim.recovery?.phase ?? '';
  stageStatus.textContent = title + ' · ' + (status === 'running' ? elapsed + pulse : labels[status]);
  const record = byId('recovery-stats');
  record.hidden = mode !== 'live' || !sim.recovery;
  if (!record.hidden) byId('recovery-count').textContent = `${sim.recovery.landings} 次迈步 · ${sim.recovery.getups} 次起身`;
  byId('com').textContent = state ?
    `${direction(state.centerOfMass[0], '前', '后')} / ${direction(state.centerOfMass[1], '左', '右')}` : '—';
  byId('contacts').textContent = state ? `${state.feet.left.contacts} / ${state.feet.right.contacts}` : '—';
  byId('slip-label').textContent = mode === 'live' ? '左 / 右脚离初始位' : '左 / 右脚滑移';
  byId('slip').textContent = state ? `${centimeters(state.feet.left.slip)} / ${centimeters(state.feet.right.slip)}` : '—';
  if (state) view.update(sim, indicators.checked);
  view.render();
}

function schedule() {
  if (framePending) return;
  framePending = true;
  requestAnimationFrame(frame);
}

function frame(now) {
  framePending = false;
  if (animating()) {
    budget += lastFrame ? Math.min(.12, (now - lastFrame) / 1000) : 0;
    lastFrame = now;
    while (budget >= timestep && animating()) {
      if (mode === 'live') live.step(balanceController);
      else {
        for (const {sim, controller} of Object.values(trials)) sim.step(controller);
        comparing = Object.values(trials).some(({sim}) => sim.result === 'running');
      }
      budget -= timestep;
    }
    if (mode === 'comparison' && !comparing) {
      compare.disabled = false;
      exportButton.disabled = false;
      summary.textContent = '对照结束。两组使用相同初始关节状态和推力设定。';
    }
  }
  const elapsed = blinkStart === null ? 0 : Math.max(0, now - blinkStart);
  if (elapsed >= 1440) blinkStart = null;
  view.updateHead({yaw:+byId('yaw').value, pitch:+byId('pitch').value,
    smileWeight:+byId('smile').value/100, blink:blinkStart === null ? 0 : blinkWeightAt(elapsed)});
  view.updateCharge(now);
  refresh();
  if (animating() || blinkStart !== null) schedule();
}

function run() {
  if (!trials?.on.sim.initial.feasible) return;
  Object.values(trials).forEach(({sim}) => sim.reset());
  view.cancelCharge();
  mode = 'comparison';
  budget = lastFrame = 0;
  comparing = true;
  compare.disabled = exportButton.disabled = true;
  liveButton.setAttribute('aria-pressed', 'false');
  byId('balance-field').hidden = false;
  byId('stage-hint').textContent = '对照按时施加推力 · 拖动旋转';
  summary.textContent = '正在同步运行开启、关闭两组。切换「平衡介入」可查看另一组。';
  schedule();
}

function startLive() {
  mode = 'live';
  comparing = false;
  budget = lastFrame = 0;
  const feasible = live.initial.feasible;
  if (feasible && (live.mode !== 'live' || live.result !== 'running')) live.reset('live');
  compare.disabled = liveButton.disabled = !feasible;
  exportButton.disabled = false;
  liveButton.setAttribute('aria-pressed', 'true');
  byId('balance-field').hidden = true;
  byId('stage-hint').textContent = '按住蓄力 · 松开施力 · 拖动旋转';
  summary.textContent = feasible ? '实时平衡中。按住人物或空格蓄力，松开施力。' : live.initial.reason;
  refresh();
  if (animating()) schedule();
}

function showCharge(milliseconds) {
  const visible = milliseconds !== null && mode === 'live' && live?.result === 'running' && !live.activeImpact;
  charge.hidden = !visible;
  if (visible) {
    const force = chargedForce(milliseconds);
    forceMeter.value = force;
    byId('force-value').textContent = force + ' N';
  }
  return visible;
}

function pushModel(body, point, direction, milliseconds) {
  if (mode !== 'live' || !live?.tap(body, point, direction, chargedForce(milliseconds))) return;
  view.pulse(point, live.state.time);
  summary.textContent = '已施加第 ' + live.tapCount + ' 次推力。';
  refresh();
}

form.addEventListener('input', event => display(event.target));
form.addEventListener('change', rebuild);
form.addEventListener('click', event => {
  const preset = presets[event.target.dataset.preset];
  if (!preset) return;
  for (const [name, value] of Object.entries(preset)) form.elements[name].value = value;
  rebuild();
});
byId('reference-reset').addEventListener('click', () => {
  for (const name of ['width','stagger','crouch','turn']) form.elements[name].value = defaults[name];
  rebuild();
});
compare.addEventListener('click', run);
liveButton.addEventListener('click', startLive);
byId('reset').addEventListener('click', rebuild);
balance.addEventListener('change', refresh);
indicators.addEventListener('change', refresh);
for (const name of ['yaw','pitch','smile']) {
  byId(name).addEventListener('input', event => {
    outputs[name].value = formats[name](Number(event.target.value));
    schedule();
  });
}
byId('blink').addEventListener('click', () => {
  // Reuse the reference blink's closure and reopening, without its initial hold.
  blinkStart = performance.now() - 1090;
  schedule();
});
const views = ['full','front','side','close-up'];
for (const id of views) {
  byId(id).addEventListener('click', () => {
    for (const name of views) byId(name).setAttribute('aria-pressed', String(name === id));
    view.setCamera(id);
  });
}
exportButton.addEventListener('click', () => {
  const result = {schema: 2, headRevision: view.revision, timestep, mode,
    ...(mode === 'live' ? {live:live.report()} :
      {duration, enabled:trials.on.sim.report(), disabled:trials.off.sim.report()})};
  const url = URL.createObjectURL(new Blob([JSON.stringify(result)], {type:'application/json'}));
  const link = document.createElement('a');
  link.href = url;
  link.download = 'body-balance.json';
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});
for (const [name,value] of Object.entries(defaults)) form.elements[name].value = value;
updateSettingsUI(settingsFromForm());
try {
  [engine, view] = await Promise.all([loadPhysics(), createView(byId('viewport'), pushModel, showCharge)]);
  rebuild();
  document.querySelectorAll('fieldset, #reset, #balance, #indicators, .view-controls button, .face-controls button, .face-controls input')
    .forEach(element => { element.disabled = false; });
} catch (error) {
  console.error(error);
  notice.hidden = false;
  notice.textContent = '无法启动实验：' + error.message;
}

import * as THREE from '../vendor/three.module.js';
import {OrbitControls} from '../vendor/OrbitControls.js';
import {buildHead} from './head.js';
import {terrainPose, stepPlatform, groundHeight, sides} from './scene.js';

const vector = ([x,y,z]) => new THREE.Vector3(y,z,x);
const physical = ({x,y,z}) => [z,x,y];
const basis = new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().set(
  0,1,0,0, 0,0,1,0, 1,0,0,0, 0,0,0,1));
const inverseBasis = basis.clone().invert();
const material = (color, options) => new THREE.MeshStandardMaterial({color, roughness: .83, ...options});
const unitSphere = new THREE.SphereGeometry(1, 24, 16);
const colors = {
  top: material(0x324153, {side: THREE.DoubleSide}), detail: material(0x182533, {side:THREE.DoubleSide}),
  seam: material(0xa08560, {side:THREE.DoubleSide}), sash: material(0x62413c),
  pants: material(0x303440), shoe: material(0x303036), sole: material(0x25262b),
  skin: material(0xbb9988),
};

function mesh(group, geometry, surface, x = 0, y = 0, z = 0) {
  const object = new THREE.Mesh(geometry, surface);
  object.position.set(x, y, z);
  // The portrait Canvas renderer's mesh opt-in also supports this scene.
  object.userData.headAccessory = true;
  group.add(object);
  return object;
}

function ellipsoid(group, surface, center, size) {
  const object = mesh(group, unitSphere, surface, ...center);
  object.scale.set(...size);
  return object;
}

function limb(group, surface, length, profile, depth = 1) {
  const geometry = new THREE.LatheGeometry(profile.map(([radius, fraction]) =>
    new THREE.Vector2(radius, -length * fraction)).reverse(), 24);
  const object = mesh(group, geometry, surface);
  object.scale.z = depth;
  return object;
}

function cuffs(group, surface, radius, length, offset, depth = 1) {
  const cuff = mesh(group, new THREE.CylinderGeometry(radius, radius*.95, length, 24), surface,0,offset,0);
  cuff.scale.z = depth;
}

function wrapJacket(torso, d) {
  const {scale, trunk} = d;
  const left = [[-.091,.81,.094],[-.075,.67,.122],[-.039,.53,.134],[.019,.40,.131],
    [.050,.30,.123],[.075,.17,.114]];
  const right = [[.091,.81,.094],[.077,.66,.120],[.046,.52,.136],[.016,.405,.132]];
  for (const path of [left,right]) {
    const points = path.map(([x,y,z]) => new THREE.Vector3(x*scale,y*trunk,z*scale));
    const curve = new THREE.CatmullRomCurve3(points);
    const vertices = [], indices = [];
    for (let i = 0; i <= 22; i++) {
      const point = curve.getPoint(i / 22), tangent = curve.getTangent(i / 22);
      const edge = new THREE.Vector3(tangent.y, -tangent.x, 0).normalize().multiplyScalar(.010 * scale);
      vertices.push(...point.clone().add(edge), ...point.sub(edge));
      const k = 2*i;
      if (i) indices.push(k-2,k-1,k, k-1,k+1,k);
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.Float32BufferAttribute(vertices,3));
    geometry.setIndex(indices);
    geometry.computeVertexNormals();
    mesh(torso, geometry, colors.seam);
  }
  const sash = mesh(torso, new THREE.CylinderGeometry(.169*scale,.172*scale,.069*scale,32),
    colors.sash,0,.157*trunk,0);
  sash.scale.z = .72;
  cuffs(torso, colors.detail, .172*scale, .011*scale, .157*trunk + .022*scale, .73);
  const buckle = mesh(torso, new THREE.BoxGeometry(.040*scale,.025*scale,.012*scale), colors.seam,
    .031*scale,.157*trunk,.121*scale);
  buckle.rotation.z = .11;
}

function arms(parts, side, dimensions) {
  const [upper, lower] = dimensions.arm;
  const {scale} = dimensions;
  const arm = parts[side+'_upperarm'], forearm = parts[side+'_forearm'];
  ellipsoid(arm, colors.top, [0,-.015*scale,0], [.061*scale,.078*scale,.063*scale]);
  limb(arm, colors.top, upper, [[.054*scale,0],[.059*scale,.33],[.048*scale,.91],[.044*scale,1.02]], 1.08);
  ellipsoid(forearm, colors.top, [0,-.010*scale,0], [.048*scale,.053*scale,.051*scale]);
  limb(forearm, colors.top, lower, [[.045*scale,0],[.044*scale,.43],[.034*scale,.84],[.029*scale,1]], 1.10);
  cuffs(forearm, colors.detail, .034*scale, .065*scale, -lower+.034*scale, 1.1);
  cuffs(forearm, colors.seam, .033*scale, .011*scale, -lower+.060*scale, 1.12);
  const hand = new THREE.Group();
  hand.position.y = -lower;
  hand.rotation.y = side === 'left' ? -.28 : .28;
  forearm.add(hand);
  ellipsoid(hand, colors.skin, [0,-.041*scale,0], [.032*scale,.044*scale,.019*scale]);
  for (const [i, length] of [.032,.037,.035,.026].entries()) {
    const finger = ellipsoid(hand, colors.skin, [(i-1.5)*.014*scale,-.072*scale,.008*scale],
      [.009*scale,length*scale,.009*scale]);
    finger.rotation.x = -.39;
    finger.rotation.z = (i - 1.5) * .05;
  }
  const thumb = ellipsoid(hand, colors.skin, [(side === 'left' ? -1 : 1)*.027*scale,-.046*scale,.012*scale],
    [.011*scale,.026*scale,.011*scale]);
  thumb.rotation.z = side === 'left' ? -.48 : .48;
}

function shirt(torso, head, d) {
  const {trunk, scale, hipWidth, headScale} = d;
  const joint = head.neck.position;
  const points = head.rimPoints;
  const count = points.length;
  const indices = [];
  const positions = new Float32Array(count * 5 * 3);
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3).setUsage(THREE.DynamicDrawUsage));
  for (let ring = 0; ring < 4; ring++) {
    for (let i = 0; i < count; i++) {
      const a = ring*count+i, b = ring*count+(i+1)%count;
      indices.push(a, b, a+count, b, b+count, a+count);
    }
  }
  geometry.setIndex(indices);
  geometry.addGroup(0, 6*count, 0);
  geometry.addGroup(6*count, 18*count, 1);
  const object = mesh(torso, geometry, [colors.detail, colors.top]);
  object.frustumCulled = false;
  const forward = points.reduce((best, point, i) => point.z > points[best].z ? i : best, 0);
  const direction = Math.sign(points.reduce((sum, p, i) => {
    const q = points[(i+1)%count];
    return sum + p.z*q.x - p.x*q.z;
  }, 0));
  let perimeter = 0;
  const angles = points.map((_, i) => {
    const p = points[(forward+i)%count], q = points[(forward+i+1)%count];
    const distance = perimeter;
    perimeter += p.distanceTo(q);
    return distance;
  }).map(distance => distance * 2 * Math.PI * direction / perimeter);

  function update() {
    angles.forEach((angle, i) => {
      const index = (forward+i)%count;
      const p = points[index], sin = Math.sin(angle), cos = Math.cos(angle);
      positions.set([joint.x + p.x*headScale, joint.y + p.y*headScale, joint.z + p.z*headScale], index*3);
      const rings = [
        [joint.x + p.x*headScale*1.11, joint.y + p.y*headScale - .016*scale, joint.z + p.z*headScale*1.10],
        [.189 * scale * sin, .74*trunk + .09*trunk*Math.abs(sin), .123 * scale * cos],
        [.157 * scale * sin, .35*trunk, .114 * scale * cos],
        [(hipWidth / 2 + .05*scale) * sin, -.018 * scale, .110 * scale * cos],
      ];
      rings.forEach((point, ring) => positions.set(point, 3*((ring+1)*count+index)));
    });
    geometry.attributes.position.needsUpdate = true;
    geometry.computeVertexNormals();
  }
  update();
  return update;
}

function groundMesh(stage, settings) {
  const {pitch, rise} = terrainPose(settings);
  const floor = new THREE.Group();
  floor.rotation.x = pitch;
  stage.add(floor);
  const extent = 4;
  mesh(floor, new THREE.BoxGeometry(2*extent, .055, 2*extent), material(0xd9e3e1), 0, -.028, 0);
  const lines = [];
  for (let i = -extent*10; i <= extent*10; i++) {
    const value = i/10;
    lines.push(-extent,.001,value, extent,.001,value, value,.001,-extent, value,.001,extent);
  }
  const grid = new THREE.BufferGeometry();
  grid.setAttribute('position', new THREE.Float32BufferAttribute(lines, 3));
  floor.add(new THREE.LineSegments(grid, new THREE.LineBasicMaterial({color:0xa3b8ba, opacity:.56, transparent:true})));
  if (rise) {
    const {halfLength, halfWidth, lateral} = stepPlatform;
    mesh(stage, new THREE.BoxGeometry(2*halfWidth, rise, 2*halfLength), material(0xa3b7b5), lateral, rise/2, 0);
  }
}

export async function createView(container, onTap, onCharge) {
  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({alpha:true, antialias:true});
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.6));
  } catch {
    const {CanvasMeshRenderer} = await import('../vendor/SoftwareRenderer.js');
    renderer = new CanvasMeshRenderer();
    renderer.setPixelRatio(.8);
  }
  const head = await buildHead(renderer.isSoftwareRenderer ? 0 : 1);
  head.neck.traverse(object => { if (object.isMesh) object.userData.headAccessory = true; });
  container.append(renderer.domElement);
  const scene = new THREE.Scene();
  const camera = new THREE.OrthographicCamera(-1,1,1,-1,.03,25);
  const orbit = new OrbitControls(camera, renderer.domElement);
  orbit.enablePan = false;
  orbit.minZoom = .74;
  orbit.maxZoom = 5;
  orbit.maxPolarAngle = Math.PI * .52;
  scene.add(new THREE.HemisphereLight(0xf4fcff, 0x8a8a83, 2.05));
  const key = new THREE.DirectionalLight(0xfff4e5, 2.22);
  key.position.set(3,5,4);
  scene.add(key);
  const fill = new THREE.DirectionalLight(0xd9f5ff, .9);
  fill.position.set(-4,3,-3);
  scene.add(fill);
  let stage, parts, seam, dimensions, terrain, viewMode = 'full';
  const canvas = renderer.domElement;
  canvas.tabIndex = 0;
  canvas.setAttribute('aria-label', '三维数字人。按住人物或按住空格蓄力，松开施力');
  const raycaster = new THREE.Raycaster();
  let pointer = null;
  const forward = new THREE.Vector3();
  let pulseUntil = 0;
  const impactDot = ellipsoid(scene, new THREE.MeshBasicMaterial({color:0xba5334, depthTest:false}), [0,0,0], [.034,.034,.034]);
  impactDot.renderOrder = 3;
  impactDot.visible = false;
  function release(gesture) {
    const elapsed = performance.now() - gesture.started;
    cancelCharge();
    const point = gesture.target.localToWorld(gesture.point);
    camera.getWorldDirection(forward);
    forward.y = 0;
    if (forward.lengthSq() < 1e-5) return;
    onTap(gesture.target.userData.body, physical(point), physical(forward.normalize()), elapsed);
  }
  function cancelCharge() {
    pointer = null;
    onCharge(null);
  }
  canvas.addEventListener('pointerdown', event => {
    if (!parts || !event.isPrimary || event.button !== 0 || pointer) return;
    const bounds = canvas.getBoundingClientRect();
    raycaster.setFromCamera(new THREE.Vector2(
      2*(event.clientX-bounds.left)/bounds.width-1, 1-2*(event.clientY-bounds.top)/bounds.height), camera);
    const [hit] = raycaster.intersectObjects(Object.values(parts));
    if (!hit) return;
    let target = hit.object;
    while (target && !target.userData.body) target = target.parent;
    if (target && onCharge(0)) {
      pointer = {id:event.pointerId, x:event.clientX, y:event.clientY, started:performance.now(),
        target, point:target.worldToLocal(hit.point)};
    }
  });
  const moved = event => Math.hypot(event.clientX-pointer.x,event.clientY-pointer.y) > 6;
  canvas.addEventListener('pointermove', event => {
    if (pointer?.id === event.pointerId && moved(event)) cancelCharge();
  });
  canvas.addEventListener('pointercancel', cancelCharge);
  canvas.addEventListener('lostpointercapture', event => {
    if (pointer?.id === event.pointerId) cancelCharge();
  });
  canvas.addEventListener('pointerup', event => {
    if (pointer?.id !== event.pointerId) return;
    if (moved(event)) cancelCharge();
    else release(pointer);
  });
  canvas.addEventListener('keydown', event => {
    if (event.code !== 'Space' || !parts) return;
    event.preventDefault();
    if (event.repeat || pointer || !onCharge(0)) return;
    pointer = {id:'keyboard', started:performance.now(), target:parts.torso,
      point:new THREE.Vector3(0,.52*dimensions.trunk,.12*dimensions.scale)};
  });
  canvas.addEventListener('keyup', event => {
    if (event.code === 'Space' && pointer?.id === 'keyboard') release(pointer);
  });
  canvas.addEventListener('blur', cancelCharge);
  const worldCenter = new THREE.Vector3();
  const worldNeck = new THREE.Vector3();
  const nextNeck = new THREE.Vector3();
  const markers = new THREE.Group();
  scene.add(markers);
  const amber = new THREE.MeshBasicMaterial({color:0xec993c, depthTest:false});
  const green = new THREE.MeshBasicMaterial({color:0x159d83});
  const dot = ellipsoid(markers, amber, [0,0,0], [.026,.026,.026]);
  dot.renderOrder = 2;
  const projected = ellipsoid(markers, amber, [0,0,0], [.017,.008,.017]);
  const contacts = Array.from({length:8}, () => ellipsoid(markers, green, [0,0,0], [.013,.009,.013]));
  const projection = new THREE.BufferGeometry();
  projection.setAttribute('position', new THREE.BufferAttribute(new Float32Array(6), 3));
  const trace = new THREE.LineSegments(projection, new THREE.LineBasicMaterial({color:0xe49845, depthTest:false}));
  trace.frustumCulled = false;
  trace.renderOrder = 2;
  markers.add(trace);
  markers.visible = false;

  function resize() {
    const {clientWidth: width, clientHeight: height} = container;
    if (!width || !height) return;
    const half = Math.max(1.06, 1.06 * height / width);
    camera.left = -half * width/height;
    camera.right = -camera.left;
    camera.top = half;
    camera.bottom = -half;
    camera.updateProjectionMatrix();
    renderer.setSize(width, height, false);
    render();
  }

  function render() {
    renderer.render(scene, camera);
  }
  orbit.addEventListener('change', render);
  new ResizeObserver(resize).observe(container);

  function setCamera(mode = viewMode) {
    viewMode = mode;
    const closeUp = mode === 'close-up';
    const height = dimensions?.height ?? 1.74;
    orbit.target.set(parts?.pelvis.position.x ?? 0, height*.5, parts?.pelvis.position.z ?? 0);
    if (closeUp && parts?.torso) {
      head.neck.getWorldPosition(worldNeck);
      orbit.target.copy(worldNeck);
      orbit.target.y += .13*dimensions.headScale;
      orbit.target.z += .027;
    }
    const side = terrain?.rise ? -1.94 : 1.94;
    const offsets = {full:[side,.96,4], front:[0,0,4], side:[-4,0,0], 'close-up':[.55,.18,4]};
    camera.position.copy(orbit.target).add(new THREE.Vector3(...offsets[mode]));
    camera.zoom = closeUp ? 3.35 : 1;
    camera.updateProjectionMatrix();
    orbit.update();
    render();
  }

  function configure(simulation) {
    cancelCharge();
    head.neck.removeFromParent();
    if (stage) {
      scene.remove(stage);
      const disposed = new Set();
      const shared = Object.values(colors);
      stage.traverse(object => {
        if (object.geometry && object.geometry !== unitSphere && !disposed.has(object.geometry)) {
          object.geometry.dispose();
          disposed.add(object.geometry);
        }
        for (const entry of (Array.isArray(object.material) ? object.material : [object.material])) {
          if (entry && !shared.includes(entry) && !disposed.has(entry)) {
            entry.dispose();
            disposed.add(entry);
          }
        }
      });
    }
    stage = new THREE.Group();
    scene.add(stage);
    parts = null;
    seam = null;
    markers.visible = false;
    impactDot.visible = false;
    pulseUntil = 0;
    terrain = terrainPose(simulation.settings);
    dimensions = {...simulation.dimensions, height: simulation.settings.height};
    groundMesh(stage, simulation.settings);
    if (!simulation.initial.feasible) {
      setCamera();
      return;
    }
    parts = Object.fromEntries(simulation.poseBodies.map(([name]) => {
      const group = new THREE.Group();
      group.userData.body = name;
      stage.add(group);
      return [name, group];
    }));
    const {scale, thigh, shin, trunk, foot, sole, hipWidth, headScale} = dimensions;
    ellipsoid(parts.pelvis, colors.pants, [0,0,0], [hipWidth/2+.07*scale,.098*scale,.119*scale]);
    parts.torso.add(head.neck);
    head.neck.position.copy(vector(simulation.neckMount));
    head.neck.scale.setScalar(headScale);
    seam = shirt(parts.torso, head, dimensions);
    wrapJacket(parts.torso, dimensions);
    for (const side of sides) {
      arms(parts, side, dimensions);
      limb(parts[side+'_thigh'], colors.pants, thigh, [[.072*scale,-.14],[.085*scale,.12],[.077*scale,.53],[.061*scale,.96],[.045*scale,1.09]], 1.10);
      ellipsoid(parts[side+'_shin'], colors.pants, [0,-.014,0], [.060*scale,.065*scale,.062*scale]);
      limb(parts[side+'_shin'], colors.pants, shin, [[.054*scale,0],[.059*scale,.26],[.047*scale,.64],[.034*scale,1]], 1.09);
      cuffs(parts[side+'_shin'], colors.detail, .040*scale, .107*scale, -shin+.056*scale);
      mesh(parts[side+'_foot'], new THREE.BoxGeometry(2*foot[1], .018*scale, 2*foot[0]),
        colors.sole,0,-sole+.009*scale,.052*scale);
      ellipsoid(parts[side+'_foot'], colors.shoe, [0,-sole+.028*scale,.052*scale], [foot[1],.038*scale,foot[0]]);
    }
    update(simulation, true);
    setCamera();
  }

  function update(simulation, diagnostics) {
    if (!parts || !simulation.state) return;
    for (const [name, {position, quaternion: [w,x,y,z]}] of Object.entries(simulation.transforms())) {
      parts[name].position.copy(vector(position));
      parts[name].quaternion.copy(basis).multiply(new THREE.Quaternion(x,y,z,w)).multiply(inverseBasis);
    }
    markers.visible = diagnostics;
    impactDot.visible = simulation.mode === 'live' && simulation.state.time < pulseUntil;
    const {centerOfMass, feet} = simulation.state;
    worldCenter.copy(vector(centerOfMass));
    dot.position.copy(worldCenter);
    const [forward, lateral] = centerOfMass;
    projected.position.set(lateral,groundHeight(terrain, forward, lateral)+.01,forward);
    const points = projection.attributes.position;
    points.setXYZ(0,...worldCenter);
    points.setXYZ(1,...projected.position);
    points.needsUpdate = true;
    const activeContacts = sides.flatMap(side => feet[side].points);
    contacts.forEach((item,i) => {
      item.visible = Boolean(activeContacts[i]);
      if (item.visible) {
        item.position.copy(vector(activeContacts[i]));
        item.position.y += .007;
      }
    });
    if (viewMode === 'close-up') {
      head.neck.getWorldPosition(nextNeck);
      worldNeck.sub(nextNeck);
      orbit.target.sub(worldNeck);
      camera.position.sub(worldNeck);
      worldNeck.copy(nextNeck);
    } else {
      const {x,z} = parts.pelvis.position;
      const dx = x - orbit.target.x, dz = z - orbit.target.z;
      if (Math.hypot(dx,dz) > .32) {
        orbit.target.x += .09*dx;
        orbit.target.z += .09*dz;
        camera.position.x += .09*dx;
        camera.position.z += .09*dz;
      }
    }
  }

  resize();
  setCamera();
  return {
    configure, update, render, setCamera, cancelCharge, revision: head.revision,
    updateCharge(now) {
      if (pointer && !onCharge(Math.max(0,now-pointer.started))) cancelCharge();
    },
    pulse(point, time) {
      impactDot.position.copy(vector(point));
      pulseUntil = time + .33;
    },
    updateHead(frame) { if (head.update(frame)) seam?.(); },
  };
}

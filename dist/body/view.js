import * as THREE from '../vendor/three.module.js';
import {OrbitControls} from '../vendor/OrbitControls.js';
import {buildHead} from './head.js';
import {terrainPose, stepPlatform, groundHeight, sides} from './scene.js';

const vector = ([x,y,z]) => new THREE.Vector3(y,z,x);
const basis = new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().set(
  0,1,0,0, 0,0,1,0, 1,0,0,0, 0,0,0,1));
const inverseBasis = basis.clone().invert();
const material = (color, options) => new THREE.MeshStandardMaterial({color, roughness: .83, ...options});
const unitSphere = new THREE.SphereGeometry(1, 24, 16);
const colors = {
  top: material(0x2d5356, {side: THREE.DoubleSide}), detail: material(0x182e34),
  pants: material(0x303b47), shoe: material(0xc5cfd0), sole: material(0x536469),
  skin: material(0xbb8f7d),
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
  mesh(floor, new THREE.BoxGeometry(2.5, .055, 2.65), material(0xd9e3e1), 0, -.028, 0);
  const lines = [];
  for (let i = -12; i <= 12; i++) {
    const value = i/10;
    lines.push(-1.25,.001,value, 1.25,.001,value, value,.001,-1.325, value,.001,1.325);
  }
  const grid = new THREE.BufferGeometry();
  grid.setAttribute('position', new THREE.Float32BufferAttribute(lines, 3));
  floor.add(new THREE.LineSegments(grid, new THREE.LineBasicMaterial({color:0xa3b8ba, opacity:.56, transparent:true})));
  if (rise) {
    const {halfLength, halfWidth, lateral} = stepPlatform;
    mesh(stage, new THREE.BoxGeometry(2*halfWidth, rise, 2*halfLength), material(0xa3b7b5), lateral, rise/2, 0);
  }
}

export async function createView(container) {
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
  let stage, parts, seam, dimensions, terrain, zoomFace = false;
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

  function setCamera(closeUp = false) {
    zoomFace = closeUp;
    const height = dimensions?.height ?? 1.74;
    orbit.target.set(0, height*.5, 0);
    if (closeUp && parts?.torso) {
      head.neck.getWorldPosition(worldNeck);
      orbit.target.copy(worldNeck);
      orbit.target.y += .13*dimensions.headScale;
      orbit.target.z += .027;
    }
    const side = terrain?.rise ? -1.94 : 1.94;
    camera.position.copy(orbit.target).add(new THREE.Vector3(closeUp ? .55 : side, closeUp ? .18 : .96, 4));
    camera.zoom = closeUp ? 3.35 : 1;
    camera.updateProjectionMatrix();
    orbit.update();
    render();
  }

  function configure(simulation) {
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
    terrain = terrainPose(simulation.settings);
    dimensions = {...simulation.dimensions, height: simulation.settings.height};
    groundMesh(stage, simulation.settings);
    if (!simulation.initial.feasible) {
      setCamera(false);
      return;
    }
    parts = Object.fromEntries(simulation.poseBodies.map(([name]) => {
      const group = new THREE.Group();
      stage.add(group);
      return [name, group];
    }));
    const {scale, thigh, shin, trunk, foot, sole, hipWidth, headScale} = dimensions;
    ellipsoid(parts.pelvis, colors.pants, [0,0,0], [hipWidth/2+.07*scale,.098*scale,.119*scale]);
    parts.torso.add(head.neck);
    head.neck.position.copy(vector(simulation.neckMount));
    head.neck.scale.setScalar(headScale);
    seam = shirt(parts.torso, head, dimensions);
    for (const [i, side] of sides.entries()) {
      const sign = i ? -1 : 1;
      const arm = new THREE.Group();
      arm.position.set(sign * .168 * scale, .78*trunk, .005);
      arm.rotation.z = sign * .20;
      parts.torso.add(arm);
      ellipsoid(arm, colors.top, [0,-.015*scale,0], [.062*scale,.081*scale,.068*scale]);
      limb(arm, colors.top, .37*trunk, [[.056*scale,0],[.052*scale,.75],[.046*scale,1]]);
      const forearm = new THREE.Group();
      forearm.position.y = -.36*trunk;
      forearm.rotation.x = -.13;
      arm.add(forearm);
      limb(forearm, colors.skin, .36*trunk, [[.043*scale,0],[.039*scale,.36],[.026*scale,1]]);
      ellipsoid(forearm, colors.skin, [0,-.40*trunk,0], [.035*scale,.059*scale,.021*scale]);
      limb(parts[side+'_thigh'], colors.pants, thigh, [[.072*scale,-.14],[.085*scale,.12],[.077*scale,.53],[.061*scale,.96],[.045*scale,1.09]], 1.10);
      ellipsoid(parts[side+'_shin'], colors.pants, [0,-.014,0], [.060*scale,.065*scale,.062*scale]);
      limb(parts[side+'_shin'], colors.pants, shin, [[.054*scale,0],[.059*scale,.26],[.047*scale,.64],[.034*scale,1]], 1.09);
      mesh(parts[side+'_foot'], new THREE.BoxGeometry(2*foot[1], .018*scale, 2*foot[0]),
        colors.sole,0,-sole+.009*scale,.052*scale);
      ellipsoid(parts[side+'_foot'], colors.shoe, [0,-sole+.028*scale,.052*scale], [foot[1],.038*scale,foot[0]]);
    }
    update(simulation, true);
    setCamera(zoomFace);
  }

  function update(simulation, diagnostics) {
    if (!parts || !simulation.state) return;
    for (const [name, {position, quaternion: [w,x,y,z]}] of Object.entries(simulation.transforms())) {
      parts[name].position.copy(vector(position));
      parts[name].quaternion.copy(basis).multiply(new THREE.Quaternion(x,y,z,w)).multiply(inverseBasis);
    }
    markers.visible = diagnostics;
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
    if (zoomFace) {
      head.neck.getWorldPosition(nextNeck);
      worldNeck.sub(nextNeck);
      orbit.target.sub(worldNeck);
      camera.position.sub(worldNeck);
      worldNeck.copy(nextNeck);
    }
  }

  resize();
  setCamera();
  return {
    configure, update, render, setCamera, revision: head.revision,
    updateHead(frame) { if (head.update(frame)) seam?.(); },
  };
}

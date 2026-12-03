import * as THREE from '../vendor/three.module.js';
import {GNMHeadModel, parseContainer} from '../vendor/GNMModel.js';
import {SubdivisionSurface} from '../vendor/SubdivisionSurface.js';
import {HeadPoseRig, normalizeHeadPose} from '../vendor/HeadPose.js';
import {SymmetricDeformation} from '../vendor/SymmetricDeformation.js';
import {RegionalSculpt} from '../vendor/RegionalSculpt.js';
import {ReferenceExpressions, blinkWeightAt} from '../vendor/ReferenceExpressions.js';
import {loadBlinkAppearance} from '../vendor/BlinkAppearance.js';
import {EyelashGeometry, EYELASH_MATERIAL} from '../vendor/EyelashGeometry.js';

const asset = file => new URL('../assets/' + file, import.meta.url).href;
async function get(file) {
  const response = await fetch(asset(file));
  if (!response.ok) throw new Error('无法载入 ' + file);
  return response;
}
const array = async (file, Type = Float32Array) => new Type(await (await get(file)).arrayBuffer());
const json = async file => (await get(file)).json();


async function loadModel() {
  const compressed = await get('gnm_head_web.bin.gz');
  const unpacked = await new Response(compressed.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
  const {meta, sections} = parseContainer(unpacked);
  const model = new GNMHeadModel(meta, sections);
  await model.loadUvs(asset('gnm_head_uvs.bin'));
  return model;
}

function bustBoundary(topology, positions) {
  // Pair edges in welded space so UV seams cannot become part of the collar.
  const edges = new Map();
  const {geometricTriangles: triangles, componentId} = topology;
  for (let i = 0; i < triangles.length; i += 3) {
    if (componentId[triangles[i]] !== 0) continue;
    for (let j = 0; j < 3; j++) {
      const a = triangles[i+j], b = triangles[i+(j+1)%3];
      const key = Math.min(a, b) * topology.geometricVertexCount + Math.max(a, b);
      if (edges.has(key)) edges.delete(key);
      else edges.set(key, [a, b]);
    }
  }
  const next = new Map([...edges.values()]);
  const start = [...next.keys()].reduce((a,b) => positions[3*b+2] > positions[3*a+2] ? b : a);
  const boundary = [start];
  for (let i = next.get(start); i !== start; i = next.get(i)) {
    if (i === undefined || boundary.length >= next.size) throw new Error('头雕裁切边无法闭合');
    boundary.push(i);
  }
  if (boundary.length !== next.size) throw new Error('头雕裁切边包含额外边界');
  return boundary;
}

export async function buildHead(level) {
  const [model, fit, expressions, smile, rim, brow] = await Promise.all([
    loadModel(), json('fitted.json'), json('expressions.json'), array('reference-smile.bin'),
    array('reference-blink-rim.bin'), array('reference-brow-mask.bin', Int8Array),
  ]);
  const loader = new THREE.TextureLoader();
  const [displacement, symmetrySpec, blinkCorrection, skinMap, eyeMap] = await Promise.all([
    array(fit.displacementFile), json(fit.faceSymmetryFile), array(fit.blinkCorrectiveFile),
    loader.loadAsync(asset(fit.textureFile)), loader.loadAsync(asset(fit.eyeTextureFile)),
  ]);
  skinMap.colorSpace = eyeMap.colorSpace = THREE.SRGBColorSpace;
  const blinkAppearance = await loadBlinkAppearance(skinMap, asset);
  model.template = Float32Array.from(model.template, (value, i) => value + displacement[i]);
  model.setIdentityVector(fit.identity);
  model.setExpressionVector(fit.expression);
  const rest = new Float32Array(model.numRenderVertices * 3);
  model.computeVertices(rest);
  const posed = rest.slice(), skull = rest.slice();
  const rig = new HeadPoseRig(model, rest, symmetrySpec);
  const symmetry = new SymmetricDeformation(model, symmetrySpec);
  const reference = new ReferenceExpressions(new RegionalSculpt(model, rest, symmetrySpec), rest, smile);
  const irisCenters = [1,2].map(component => {
    const center = new THREE.Vector3();
    let count = 0;
    for (let i = 0; i < model.numVertices; i++) {
      if (model.componentId[i] !== component || model.materialId[i] !== 6) continue;
      center.x += rest[3*i]; center.y += rest[3*i+1]; center.z += rest[3*i+2];
      count++;
    }
    return center.multiplyScalar(1 / count);
  });

  const surface = new SubdivisionSurface(model);
  const topology = surface.getTopology(level);
  const boundary = bustBoundary(topology, surface.evaluateGeometric(rest, level));
  const renderForWelded = new Int32Array(topology.geometricVertexCount);
  topology.renderToVertex.forEach((id, i) => { renderForWelded[id] = i; });
  const positions = new Float32Array(topology.vertexCount * 3);
  const normals = new Float32Array(positions.length);
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3).setUsage(THREE.DynamicDrawUsage));
  geometry.setAttribute('normal', new THREE.BufferAttribute(normals, 3).setUsage(THREE.DynamicDrawUsage));
  geometry.setAttribute('uv', new THREE.BufferAttribute(topology.uv, 2));
  geometry.setIndex(new THREE.BufferAttribute(topology.index, 1));
  topology.groups.forEach(group => geometry.addGroup(group.start, group.count, group.materialIndex));
  const skin = new THREE.MeshStandardMaterial({map: skinMap, roughness: .72, side: THREE.DoubleSide});
  blinkAppearance.bind(skin);
  const eye = new THREE.MeshStandardMaterial({map: eyeMap, roughness: .35, side: THREE.DoubleSide});
  const interior = [0x867365, 0x402423, 0x512c30].map(color =>
    new THREE.MeshStandardMaterial({color, roughness: .65, side: THREE.DoubleSide}));
  const headMesh = new THREE.Mesh(geometry, [skin, ...interior, eye, eye, eye]);
  headMesh.frustumCulled = false;
  const assembly = new THREE.Group();
  const neck = new THREE.Group();
  assembly.add(headMesh);
  neck.add(assembly);
  const lashes = new EyelashGeometry(model, rest, symmetrySpec);
  const lashGeometry = new THREE.BufferGeometry();
  const lashMaterial = new THREE.MeshStandardMaterial({color: EYELASH_MATERIAL.color, roughness: EYELASH_MATERIAL.roughness, side: THREE.DoubleSide});
  const lashMesh = new THREE.Mesh(lashGeometry, lashMaterial);
  lashMesh.frustumCulled = false;
  assembly.add(lashMesh);
  const center = rig.base.clone();
  const rimPoints = boundary.map(() => new THREE.Vector3());
  let facePrevious = [];
  let posePrevious = {};
  const smooth = THREE.MathUtils.smoothstep;
  const gaussian = (value, middle, width) => Math.exp(-(((value-middle)/width)**2));
  const scratch = new THREE.Vector3();

  function update({yaw, pitch, smileWeight, blink}) {
    const pose = normalizeHeadPose({yaw, pitch});
    const faceChanged = smileWeight !== facePrevious[0] || blink !== facePrevious[1];
    if (!faceChanged && pose.yaw === posePrevious.yaw && pose.pitch === posePrevious.pitch) return false;
    if (faceChanged) {
      if (blink) {
        const expression = Float32Array.from(fit.expression);
        for (let i = 0; i < 200; i++) {
          const target = i < 100 ? expressions.blinkLeft[i] : expressions.blinkRight[i];
          expression[i] += blink * 1.35 * (target - expression[i]);
        }
        model.setExpressionVector(expression);
        model.computeVertices(posed);
        for (let i = 0; i < model.numVertices; i++) {
          const index = 3*i;
          const [x,y,z] = rest.subarray(index, index+3);
          const eyeCenter = irisCenters[x > 0 ? 0 : 1];
          if (model.componentId[i] === 0 && (model.regionId[i] === 6 || model.regionId[i] === 7)) {
            posed[index+1] -= Math.sign(y-eyeCenter.y) * .0013 * gaussian(x, eyeCenter.x, .013) *
              gaussian(y, eyeCenter.y, .009) * blink;
          }
          for (let k = index; k < index+3; k++) posed[k] += blink * (blinkCorrection[k] + rim[k]);
          if (brow[i]) {
            const weight = Math.abs(brow[i])/127;
            posed[index] += weight * (x + Math.sign(brow[i])*.00011*blink - posed[index]);
            posed[index+1] += weight * (y - .000065*blink - posed[index+1]);
            posed[index+2] += weight * (z - posed[index+2]);
          }
          if (model.componentId[i] === 0) {
            const bridge = (1 - smooth(Math.abs(x-symmetry.planeXMetres), .012, .018)) *
              smooth(z, .077, .096) * smooth(y, .245, .262) * (1-smooth(y, .323, .340));
            for (let k = index; k < index+3; k++) posed[k] += bridge * (rest[k] - posed[k]);
          }
        }
      } else posed.set(rest);
      reference.apply(posed, 'smileClosed', smileWeight);
      symmetry.apply(posed, rest);
      blinkAppearance.weight.value = smooth(blink, 0, 1);
      const lash = lashes.evaluate(posed);
      if (!lashGeometry.index) {
        lashGeometry.setIndex(new THREE.BufferAttribute(lash.index, 1));
        lashGeometry.setAttribute('position', new THREE.BufferAttribute(lash.positions, 3));
        lashGeometry.setAttribute('normal', new THREE.BufferAttribute(lash.normals, 3));
      } else {
        lashGeometry.attributes.position.array.set(lash.positions);
        lashGeometry.attributes.normal.array.set(lash.normals);
        lashGeometry.attributes.position.needsUpdate = lashGeometry.attributes.normal.needsUpdate = true;
      }
      facePrevious = [smileWeight, blink];
    }
    rig.setPose(pose);
    posePrevious = pose;
    assembly.position.setFromMatrixPosition(rig.frame).sub(center);
    assembly.quaternion.copy(rig.rotation);
    surface.evaluate(rig.inHeadFrame(posed, skull), level, positions);
    surface.computeNormals(positions, level, normals);
    geometry.attributes.position.needsUpdate = geometry.attributes.normal.needsUpdate = true;
    boundary.forEach((id, i) => {
      scratch.fromArray(positions, 3*renderForWelded[id]);
      rimPoints[i].copy(scratch).applyQuaternion(assembly.quaternion).add(assembly.position);
    });
    return true;
  }

  update({yaw:0, pitch:0, smileWeight:0, blink:0});
  return {neck, update, rimPoints, revision: fit.modelRevision};
}

export {blinkWeightAt};

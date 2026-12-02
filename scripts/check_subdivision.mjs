/** Bounded invariant/timing check for the actual GNM mesh. Run with node --expose-gc. */
import fs from 'node:fs';
import zlib from 'node:zlib';
import { parseContainer, GNMHeadModel } from '../dist/vendor/GNMModel.js';
import { SubdivisionSurface } from '../dist/vendor/SubdivisionSurface.js';

function arrayBuffer(bytes) { return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength); }
const packed = zlib.gunzipSync(fs.readFileSync(new URL('../dist/assets/gnm_head_web.bin.gz', import.meta.url)));
const data = parseContainer(arrayBuffer(packed));
const model = new GNMHeadModel(data.meta, data.sections);
model.attachUvs(parseContainer(arrayBuffer(fs.readFileSync(new URL('../dist/assets/gnm_head_uvs.bin', import.meta.url)))).sections);
const controls = new Float32Array(arrayBuffer(fs.readFileSync(new URL('../dist/assets/fitted-vertices.bin', import.meta.url))));
global.gc?.();
const before = process.memoryUsage();
const surface = new SubdivisionSurface(model), started = performance.now();
const topology = surface.getTopology(2), buildMs = performance.now() - started;
const afterBuild = process.memoryUsage();
const delta = new Float32Array(controls.length), combined = new Float32Array(controls.length);
for (let i = 0; i < controls.length; i++) { delta[i] = Math.sin(i * .173) * .0007; combined[i] = controls[i] + delta[i]; }
const positions = surface.evaluate(controls, 2), a = surface.evaluate(combined, 2), b = surface.evaluate(delta, 2);
let maxMorphError = 0;
for (let i = 0; i < a.length; i++) maxMorphError = Math.max(maxMorphError, Math.abs(a[i] - positions[i] - b[i]));
if (maxMorphError > 1e-6) throw new Error('Morph delta linearity error: ' + maxMorphError);
const normals = surface.computeNormals(positions, 2);
const first = new Int32Array(topology.geometricVertexCount).fill(-1);
let seamPairs = 0, maxSeamPositionError = 0, maxSeamNormalError = 0;
for (let i = 0; i < topology.vertexCount; i++) {
  const welded = topology.renderToVertex[i], previous = first[welded];
  if (previous < 0) first[welded] = i;
  else {
    seamPairs++;
    for (let c = 0; c < 3; c++) {
      maxSeamPositionError = Math.max(maxSeamPositionError, Math.abs(positions[i * 3 + c] - positions[previous * 3 + c]));
      maxSeamNormalError = Math.max(maxSeamNormalError, Math.abs(normals[i * 3 + c] - normals[previous * 3 + c]));
    }
  }
}
if (maxSeamPositionError || maxSeamNormalError) throw new Error('A UV seam split geometry or normals.');
const samples = [];
for (let i = 0; i < 5; i++) {
  const start = performance.now(); surface.evaluate(controls, 2, positions);
  const evaluated = performance.now(); surface.computeNormals(positions, 2, normals);
  samples.push({ evaluateMs: evaluated - start, normalsMs: performance.now() - evaluated });
}
global.gc?.();
const afterGc = process.memoryUsage();
const median = key => samples.map(s => s[key]).sort((a, b) => a - b)[2];
console.log(JSON.stringify({
  level: 2, renderVertices: topology.vertexCount, triangles: topology.triangleCount,
  maxMorphLinearityErrorMeters: maxMorphError, duplicatedUvSeamVertices: seamPairs,
  maxSeamPositionError, maxSeamNormalError,
  constructionMs: buildMs, medianEvaluateMs: median('evaluateMs'), medianWeldedNormalsMs: median('normalsMs'),
  memory: { before, afterBuild, afterGc, maxRssMiB: process.resourceUsage().maxRSS / 1024 },
  environment: { node: process.version, platform: process.platform, architecture: process.arch },
}, null, 2));

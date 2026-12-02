/** Export the exact browser Catmull–Clark rows/topology for scipy fitting. */
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { fileURLToPath } from 'node:url';
import { parseContainer, GNMHeadModel } from '../dist/vendor/GNMModel.js';
import { SubdivisionSurface } from '../dist/vendor/SubdivisionSurface.js';

const project = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const output = path.resolve(process.argv[2] || path.join(project, '.work/refine-v2/subdivision/raw'));
const maximum = Number(process.argv[3] || 2);
const bytes = zlib.gunzipSync(fs.readFileSync(path.join(project, 'dist/assets/gnm_head_web.bin.gz')));
const data = parseContainer(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));
const model = new GNMHeadModel(data.meta, data.sections);
const uv = fs.readFileSync(path.join(project, 'dist/assets/gnm_head_uvs.bin'));
model.attachUvs(parseContainer(uv.buffer.slice(uv.byteOffset, uv.byteOffset + uv.byteLength)).sections);
const surface = new SubdivisionSurface(model);
const controlFile = path.join(project, 'dist/assets/fitted-vertices.bin');
// Buffer.byteOffset cannot be ignored for small Node buffers.
let positions = model.template;
if (fs.existsSync(controlFile)) {
  const b = fs.readFileSync(controlFile);
  positions = new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
}
fs.mkdirSync(output, { recursive: true });
const types = new Map([[Float32Array, '<f4'], [Uint32Array, '<u4'], [Uint8Array, '|u1'], [Int32Array, '<i4']]);
const manifest = { schema: 1, algorithm: 'Catmull-Clark; welded geometry; cubic boundary; bilinear face-varying UV', sourceVertices: model.numVertices, levels: [] };
function writeArray(directory, name, array, shape) {
  fs.writeFileSync(path.join(directory, name + '.bin'), Buffer.from(array.buffer, array.byteOffset, array.byteLength));
  return { file: name + '.bin', dtype: types.get(array.constructor), shape };
}
for (let level = 0; level <= maximum; level++) {
  const started = performance.now();
  const topology = surface.getTopology(level), raw = surface.levels[level];
  const directory = path.join(output, 'level' + level); fs.mkdirSync(directory, { recursive: true });
  const arrays = {};
  arrays.quads = writeArray(directory, 'quads', topology.geometricQuads, [topology.faceCount, 4]);
  arrays.triangles = writeArray(directory, 'triangles', topology.geometricTriangles, [topology.triangleCount, 3]);
  arrays.triangle_material = writeArray(directory, 'triangle_material', topology.triangleMaterial, [topology.triangleCount]);
  arrays.component_id = writeArray(directory, 'component_id', topology.componentId, [topology.geometricVertexCount]);
  arrays.render_to_vertex = writeArray(directory, 'render_to_vertex', topology.renderToVertex, [topology.vertexCount]);
  arrays.render_uv = writeArray(directory, 'render_uv', topology.uv, [topology.vertexCount, 2]);
  arrays.render_triangles = writeArray(directory, 'render_triangles', topology.index, [topology.triangleCount, 3]);
  const renderMaterial = new Uint8Array(topology.triangleCount);
  for (const group of topology.groups) renderMaterial.fill(group.materialIndex, group.start / 3, (group.start + group.count) / 3);
  arrays.render_triangle_material = writeArray(directory, 'render_triangle_material', renderMaterial, [topology.triangleCount]);
  arrays.face_uvs = writeArray(directory, 'face_uvs', raw.faceUvs, [topology.faceCount, 4, 2]);
  if (raw.stencil) {
    arrays.indptr = writeArray(directory, 'indptr', raw.stencil.pointers, [raw.stencil.rows + 1]);
    arrays.indices = writeArray(directory, 'indices', raw.stencil.indices, [raw.stencil.indices.length]);
    arrays.weights = writeArray(directory, 'weights', raw.stencil.weights, [raw.stencil.weights.length]);
  }
  const geo = surface.evaluateGeometric(positions, level).slice();
  arrays.vertices = writeArray(directory, 'vertices', geo, [topology.geometricVertexCount, 3]);
  const render = surface.evaluate(positions, level);
  const normals = surface.computeNormals(render, level);
  let maxRowError = 0;
  if (raw.stencil) for (let r = 0; r < raw.stencil.rows; r++) {
    let sum = 0; for (let j = raw.stencil.pointers[r]; j < raw.stencil.pointers[r + 1]; j++) sum += raw.stencil.weights[j];
    maxRowError = Math.max(maxRowError, Math.abs(sum - 1));
  }
  if (maxRowError > 2e-6) throw new Error('Constant-preservation failure: ' + maxRowError);
  if (!geo.every(Number.isFinite) || !normals.every(Number.isFinite)) throw new Error('Nonfinite subdivision output.');
  let minArea = Infinity, zeroAreaCount = 0;
  const tri = topology.geometricTriangles;
  for (let i = 0; i < tri.length; i += 3) {
    const a = tri[i] * 3, b = tri[i + 1] * 3, c = tri[i + 2] * 3;
    const ax = geo[b] - geo[a], ay = geo[b + 1] - geo[a + 1], az = geo[b + 2] - geo[a + 2];
    const bx = geo[c] - geo[a], by = geo[c + 1] - geo[a + 1], bz = geo[c + 2] - geo[a + 2];
    const area = Math.hypot(ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx) * .5;
    minArea = Math.min(minArea, area); if (area < 1e-16) zeroAreaCount++;
  }
  const entry = { level, directory: 'level' + level, geometricVertices: topology.geometricVertexCount,
    renderVertices: topology.vertexCount, triangles: topology.triangleCount, faces: topology.faceCount,
    stencilShape: raw.stencil ? [raw.stencil.rows, raw.stencil.columns] : [model.numVertices, model.numVertices],
    groups: topology.groups, diagnostics: { ...raw.diagnostics, maxRowError, minArea, zeroAreaCount }, arrays };
  manifest.levels.push(entry);
  fs.writeFileSync(path.join(output, 'manifest.json'), JSON.stringify(manifest, null, 2));
  console.log(JSON.stringify({ level, geometricVertices: entry.geometricVertices, renderVertices: entry.renderVertices, triangles: entry.triangles, diagnostics: entry.diagnostics, milliseconds: Math.round(performance.now() - started) }));
}
// A single planar boundary quad has exact known crease and midpoint masks.
const square = new SubdivisionSurface({ numVertices: 4, quads: new Uint32Array([0,1,2,3]), triangles: new Uint32Array([0,1,2,2,3,0]) });
const squareValues = new Float32Array([0,0,0, 1,0,0, 1,1,0, 0,1,0]);
const refined = square.evaluateGeometric(squareValues, 1);
if (refined[0] !== .125 || refined[1] !== .125 || refined[12] !== .5 || refined[13] !== 0 || refined[24] !== .5 || refined[25] !== .5) throw new Error('Boundary or midpoint rule failed.');
console.log(JSON.stringify({ output, tests: 'finite positions and normals; constant preservation; exact boundary, edge and face masks; geometric triangle degeneracy audit' }));

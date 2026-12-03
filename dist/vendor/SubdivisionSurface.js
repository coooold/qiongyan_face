/**
 * Deterministic Catmull–Clark subdivision for the native GNM quad control cage.
 *
 * Geometry is refined BEFORE UV seam splitting. UV coordinates use independent
 * face-varying bilinear interpolation, so texture seams cannot open the surface.
 * Open boundaries use the cubic crease mask (3/4, 1/8, 1/8). Nonmanifold or
 * isolated vertices are held fixed, explicitly counted in topology diagnostics.
 *
 * The CSR rows are exposed for exact offline fitting. Every position, residual,
 * expression delta and vertex attribute uses the same linear operator.
 * No Three.js dependency. Float32 buffers; integer topology uses Uint32Array.
 */

const MAX_LEVEL = 2;

function add(row, i, weight) { row.set(i, (row.get(i) || 0) + weight); }

function makeCsr(rows, columns) {
  const pointers = new Uint32Array(rows.length + 1);
  let length = 0;
  for (let i = 0; i < rows.length; i++) { pointers[i] = length; length += rows[i].size; }
  pointers[rows.length] = length;
  const indices = new Uint32Array(length), weights = new Float32Array(length);
  let k = 0;
  for (const row of rows) {
    for (const [index, weight] of [...row.entries()].sort((a, b) => a[0] - b[0])) {
      indices[k] = index; weights[k] = weight; k++;
    }
  }
  return { pointers, indices, weights, rows: rows.length, columns };
}

function evaluateCsr(stencil, input, itemSize, output) {
  const { pointers, indices, weights, rows } = stencil;
  if (itemSize === 3) {
    for (let row = 0, o = 0; row < rows; row++, o += 3) {
      let x = 0, y = 0, z = 0;
      for (let j = pointers[row], end = pointers[row + 1]; j < end; j++) {
        const i = indices[j] * 3, w = weights[j];
        x += input[i] * w; y += input[i + 1] * w; z += input[i + 2] * w;
      }
      output[o] = x; output[o + 1] = y; output[o + 2] = z;
    }
  } else {
    output.fill(0);
    for (let row = 0; row < rows; row++) {
      const o = row * itemSize;
      for (let j = pointers[row], end = pointers[row + 1]; j < end; j++) {
        const i = indices[j] * itemSize, w = weights[j];
        for (let c = 0; c < itemSize; c++) output[o + c] += input[i + c] * w;
      }
    }
  }
  return output;
}

function triangulate(quads) {
  const triangles = new Uint32Array(quads.length / 4 * 6);
  for (let q = 0, t = 0; q < quads.length; q += 4, t += 6) {
    triangles[t] = quads[q]; triangles[t + 1] = quads[q + 1]; triangles[t + 2] = quads[q + 2];
    triangles[t + 3] = quads[q + 2]; triangles[t + 4] = quads[q + 3]; triangles[t + 5] = quads[q];
  }
  return triangles;
}

function baseTopology(options) {
  const { quads, triangles, uvSource, vertexUvs, uvTriangles, materialId, componentId } = options;
  if (!quads?.length || quads.length % 4 !== 0) throw new Error('Subdivision requires a native quad topology.');
  const vertexCount = options.numVertices || (Math.max(...quads) + 1);
  const faceCount = quads.length / 4;
  const faceUvs = new Float32Array(faceCount * 8);
  const materials = new Uint8Array(faceCount * 2);
  const hasUvs = !!(vertexUvs && uvSource && uvTriangles);
  // GNM's official triangulation is two blocks: q[0,1,2], then q[2,3,0].
  // Validate it; an incompatible topology must not silently scramble the atlas.
  if (triangles && triangles.length !== faceCount * 6) throw new Error('Quad/triangle count mismatch.');
  for (let face = 0; face < faceCount; face++) {
    const q = face * 4, first = face * 3, second = (faceCount + face) * 3;
    if (triangles && (triangles[first] !== quads[q] || triangles[first + 1] !== quads[q + 1] || triangles[first + 2] !== quads[q + 2] || triangles[second] !== quads[q + 2] || triangles[second + 1] !== quads[q + 3] || triangles[second + 2] !== quads[q])) {
      throw new Error('Unsupported quad triangulation: expected GNM triangle blocks.');
    }
    materials[face * 2] = materialId ? materialId[quads[q]] : 0;
    materials[face * 2 + 1] = materialId ? materialId[quads[q + 2]] : 0;
    if (hasUvs) {
      const ids = [uvTriangles[first], uvTriangles[first + 1], uvTriangles[first + 2], uvTriangles[second + 1]];
      for (let corner = 0; corner < 4; corner++) {
        if (uvSource[ids[corner]] !== quads[q + corner]) throw new Error('UV source topology does not match native quads.');
        faceUvs[face * 8 + corner * 2] = vertexUvs[ids[corner] * 2];
        faceUvs[face * 8 + corner * 2 + 1] = vertexUvs[ids[corner] * 2 + 1];
      }
      for (const [a, b] of [[uvTriangles[first], uvTriangles[second + 2]], [uvTriangles[first + 2], uvTriangles[second]]]) {
        if (Math.abs(vertexUvs[a * 2] - vertexUvs[b * 2]) > 1e-6 || Math.abs(vertexUvs[a * 2 + 1] - vertexUvs[b * 2 + 1]) > 1e-6) throw new Error('A UV seam crosses a quad interior.');
      }
    }
  }
  const q32 = new Uint32Array(quads);
  return { level: 0, vertexCount, quads: q32, faceCount, faceUvs, materials,
    components: componentId ? new Uint8Array(componentId) : new Uint8Array(vertexCount),
    triangles: triangulate(q32), stencil: null, hasUvs,
    diagnostics: { nonmanifoldEdges: 0, frozenVertices: 0, boundaryEdges: 0 } };
}

function refine(parent) {
  const n = parent.vertexCount, quads = parent.quads, faceCount = parent.faceCount;
  const edges = [], lookup = new Map(), faceEdges = new Uint32Array(quads.length);
  const vertexEdges = Array.from({ length: n }, () => []);
  const vertexFaces = Array.from({ length: n }, () => []);
  for (let f = 0; f < faceCount; f++) {
    for (let c = 0; c < 4; c++) {
      const a = quads[f * 4 + c], b = quads[f * 4 + (c + 1) % 4];
      vertexFaces[a].push(f);
      const low = Math.min(a, b), high = Math.max(a, b), key = low * n + high;
      let edge = lookup.get(key);
      if (edge === undefined) {
        edge = edges.length; lookup.set(key, edge);
        edges.push({ a: low, b: high, faces: [] });
        vertexEdges[low].push(edge); vertexEdges[high].push(edge);
      }
      edges[edge].faces.push(f); faceEdges[f * 4 + c] = edge;
    }
  }
  const edgeCount = edges.length, vertexCount = n + edgeCount + faceCount;
  const rows = new Array(vertexCount);
  const diagnostics = { nonmanifoldEdges: 0, frozenVertices: 0, boundaryEdges: 0 };
  for (const edge of edges) {
    if (edge.faces.length === 1) diagnostics.boundaryEdges++;
    if (edge.faces.length > 2) diagnostics.nonmanifoldEdges++;
  }
  for (let v = 0; v < n; v++) {
    const row = new Map(), ve = vertexEdges[v], vf = vertexFaces[v], boundary = [];
    let nonmanifold = false;
    for (const e of ve) {
      const edge = edges[e];
      if (edge.faces.length === 1) boundary.push(edge.a === v ? edge.b : edge.a);
      if (edge.faces.length > 2) nonmanifold = true;
    }
    if (boundary.length === 2 && !nonmanifold) {
      add(row, v, .75); add(row, boundary[0], .125); add(row, boundary[1], .125);
    } else if (boundary.length || nonmanifold || !vf.length || ve.length !== vf.length) {
      add(row, v, 1); diagnostics.frozenVertices++;
    } else {
      const valence = vf.length, inverseSquare = 1 / (valence * valence);
      add(row, v, (valence - 3) / valence);
      for (const f of vf) for (let c = 0; c < 4; c++) add(row, quads[f * 4 + c], inverseSquare * .25);
      for (const e of ve) { add(row, edges[e].a, inverseSquare); add(row, edges[e].b, inverseSquare); }
    }
    rows[v] = row;
  }
  for (let e = 0; e < edgeCount; e++) {
    const edge = edges[e], row = new Map();
    if (edge.faces.length === 2) {
      add(row, edge.a, .25); add(row, edge.b, .25);
      for (const f of edge.faces) for (let c = 0; c < 4; c++) add(row, quads[f * 4 + c], .0625);
    } else { add(row, edge.a, .5); add(row, edge.b, .5); }
    rows[n + e] = row;
  }
  for (let f = 0; f < faceCount; f++) {
    const row = new Map(); for (let c = 0; c < 4; c++) add(row, quads[f * 4 + c], .25);
    rows[n + edgeCount + f] = row;
  }
  const nextQuads = new Uint32Array(quads.length * 4);
  const nextUvs = new Float32Array(parent.faceUvs.length * 4);
  const materials = new Uint8Array(parent.materials.length * 4);
  const components = new Uint8Array(vertexCount); components.set(parent.components);
  for (let e = 0; e < edgeCount; e++) components[n + e] = parent.components[edges[e].a];
  const localUvs = new Float64Array(18);
  for (let f = 0; f < faceCount; f++) {
    components[n + edgeCount + f] = parent.components[quads[f * 4]];
    let centerU = 0, centerV = 0;
    for (let c = 0; c < 4; c++) {
      const next = (c + 1) % 4, u = parent.faceUvs[f * 8 + c * 2], v = parent.faceUvs[f * 8 + c * 2 + 1];
      localUvs[c * 2] = u; localUvs[c * 2 + 1] = v;
      localUvs[(4 + c) * 2] = (u + parent.faceUvs[f * 8 + next * 2]) * .5;
      localUvs[(4 + c) * 2 + 1] = (v + parent.faceUvs[f * 8 + next * 2 + 1]) * .5;
      centerU += u * .25; centerV += v * .25;
    }
    localUvs[16] = centerU; localUvs[17] = centerV;
    const m0 = parent.materials[f * 2], m1 = parent.materials[f * 2 + 1];
    // Preserve the original q0–q2 material diagonal at every refinement level.
    const childMaterials = [m0, m1, m0, m0, m1, m0, m1, m1];
    for (let c = 0; c < 4; c++) {
      const child = f * 4 + c, prev = (c + 3) % 4;
      nextQuads[child * 4] = quads[f * 4 + c];
      nextQuads[child * 4 + 1] = n + faceEdges[f * 4 + c];
      nextQuads[child * 4 + 2] = n + edgeCount + f;
      nextQuads[child * 4 + 3] = n + faceEdges[f * 4 + prev];
      const corners = [c, 4 + c, 8, 4 + prev];
      for (let k = 0; k < 4; k++) { nextUvs[child * 8 + k * 2] = localUvs[corners[k] * 2]; nextUvs[child * 8 + k * 2 + 1] = localUvs[corners[k] * 2 + 1]; }
      materials[child * 2] = childMaterials[c * 2]; materials[child * 2 + 1] = childMaterials[c * 2 + 1];
    }
  }
  return { level: parent.level + 1, vertexCount, faceCount: faceCount * 4, quads: nextQuads,
    faceUvs: nextUvs, materials, components, triangles: triangulate(nextQuads),
    stencil: makeCsr(rows, n), hasUvs: parent.hasUvs, diagnostics };
}

function renderTopology(level) {
  const { quads, faceUvs, vertexCount, faceCount, materials } = level;
  const first = new Int32Array(vertexCount).fill(-1), next = [], sources = [], uv = [];
  const renderQuads = new Uint32Array(quads.length);
  for (let corner = 0; corner < quads.length; corner++) {
    const source = quads[corner], u = faceUvs[corner * 2], v = faceUvs[corner * 2 + 1];
    let index = first[source], prior = -1;
    while (index >= 0) {
      if (Math.abs(uv[index * 2] - u) <= 1e-7 && Math.abs(uv[index * 2 + 1] - v) <= 1e-7) break;
      prior = index; index = next[index];
    }
    if (index < 0) {
      index = sources.length; sources.push(source); uv.push(u, v); next.push(-1);
      if (prior >= 0) next[prior] = index; else first[source] = index;
    }
    renderQuads[corner] = index;
  }
  const bins = new Uint32Array(256);
  for (const material of materials) bins[material] += 3;
  const offsets = new Uint32Array(256), cursor = new Uint32Array(256), groups = [];
  let total = 0;
  for (let material = 0; material < bins.length; material++) {
    offsets[material] = total; cursor[material] = total;
    if (bins[material]) groups.push({ start: total, count: bins[material], materialIndex: material });
    total += bins[material];
  }
  const index = new Uint32Array(total);
  for (let face = 0; face < faceCount; face++) {
    const q = face * 4, m0 = materials[face * 2], m1 = materials[face * 2 + 1];
    let p = cursor[m0]; index[p++] = renderQuads[q]; index[p++] = renderQuads[q + 1]; index[p++] = renderQuads[q + 2]; cursor[m0] = p;
    p = cursor[m1]; index[p++] = renderQuads[q + 2]; index[p++] = renderQuads[q + 3]; index[p++] = renderQuads[q]; cursor[m1] = p;
  }
  return { level: level.level, index, uv: new Float32Array(uv), renderToVertex: new Uint32Array(sources),
    groups, quads: renderQuads, geometricQuads: quads, geometricTriangles: level.triangles,
    triangleMaterial: materials, componentId: level.components, vertexCount: sources.length,
    geometricVertexCount: vertexCount, faceCount, triangleCount: faceCount * 2,
    hasUvs: level.hasUvs, stencil: level.stencil, diagnostics: level.diagnostics };
}

export class SubdivisionSurface {
  constructor(options) {
    this.levels = [baseTopology(options)];
    this.numControlVertices = this.levels[0].vertexCount;
    this.maxLevel = Math.min(MAX_LEVEL, Math.max(0, options.maxLevel ?? MAX_LEVEL));
    this._buffers = new Map(); this._normalBuffers = new Map();
  }

  _ensure(level) {
    if (!Number.isInteger(level) || level < 0 || level > this.maxLevel) throw new RangeError(`Subdivision level must be 0–${this.maxLevel}.`);
    while (this.levels.length <= level) this.levels.push(refine(this.levels[this.levels.length - 1]));
    return this.levels[level];
  }

  getTopology(level = 1) {
    const data = this._ensure(level);
    if (!data.render) data.render = renderTopology(data);
    return data.render;
  }

  getStencils(level = 1) { this._ensure(level); return this.levels.slice(1, level + 1).map(l => l.stencil); }

  /** Returns welded geometry/attribute values. Without out, returned storage is reusable scratch. */
  evaluateGeometric(controlValues, level = 1, out = null, itemSize = 3) {
    this._ensure(level);
    if (controlValues.length < this.numControlVertices * itemSize) throw new RangeError('Control attribute buffer is too short.');
    let values = controlValues;
    for (let l = 1; l <= level; l++) {
      const key = `${l}/${itemSize}`, count = this.levels[l].vertexCount * itemSize;
      let buffer = this._buffers.get(key);
      if (!buffer || buffer.length !== count) { buffer = new Float32Array(count); this._buffers.set(key, buffer); }
      values = evaluateCsr(this.levels[l].stencil, values, itemSize, buffer);
    }
    if (out) { if (out.length !== this.levels[level].vertexCount * itemSize) throw new RangeError('Output attribute buffer has wrong length.'); out.set(values.subarray(0, out.length)); return out; }
    return values.subarray(0, this.levels[level].vertexCount * itemSize);
  }

  /** Apply the identical geometry operator and scatter UV seam duplicates. */
  evaluate(controlPositions, level = 1, out = null) { return this.evaluateAttribute(controlPositions, level, 3, out); }
  evaluateColors(controlColors, level = 1, out = null) { return this.evaluateAttribute(controlColors, level, 3, out); }
  evaluateAttribute(controlValues, level = 1, itemSize = 3, out = null) {
    const topology = this.getTopology(level), values = this.evaluateGeometric(controlValues, level, null, itemSize);
    const output = out || new Float32Array(topology.vertexCount * itemSize);
    if (output.length !== topology.vertexCount * itemSize) throw new RangeError('Render attribute buffer has wrong length.');
    const mapping = topology.renderToVertex;
    if (itemSize === 3) {
      for (let i = 0, dst = 0; i < mapping.length; i++, dst += 3) {
        const src = mapping[i] * 3;
        output[dst] = values[src]; output[dst + 1] = values[src + 1]; output[dst + 2] = values[src + 2];
      }
      return output;
    }
    for (let i = 0; i < mapping.length; i++) {
      const dst = i * itemSize, src = mapping[i] * itemSize;
      for (let c = 0; c < itemSize; c++) output[dst + c] = values[src + c];
    }
    return output;
  }

  /** Area-weighted normals on welded geometry, copied identically across UV seams. */
  computeNormals(renderPositions, level = 1, out = null) {
    const topology = this.getTopology(level), n = topology.geometricVertexCount;
    if (renderPositions.length !== topology.vertexCount * 3) throw new RangeError('Normal input must use render topology.');
    let buffers = this._normalBuffers.get(level);
    if (!buffers) { buffers = { positions: new Float32Array(n * 3), normals: new Float32Array(n * 3) }; this._normalBuffers.set(level, buffers); }
    const { positions, normals } = buffers, mapping = topology.renderToVertex;
    for (let i = 0; i < mapping.length; i++) {
      const dst = mapping[i] * 3, src = i * 3;
      positions[dst] = renderPositions[src]; positions[dst + 1] = renderPositions[src + 1]; positions[dst + 2] = renderPositions[src + 2];
    }
    normals.fill(0);
    const triangles = topology.geometricTriangles;
    for (let t = 0; t < triangles.length; t += 3) {
      const a = triangles[t] * 3, b = triangles[t + 1] * 3, c = triangles[t + 2] * 3;
      const ax = positions[b] - positions[a], ay = positions[b + 1] - positions[a + 1], az = positions[b + 2] - positions[a + 2];
      const bx = positions[c] - positions[a], by = positions[c + 1] - positions[a + 1], bz = positions[c + 2] - positions[a + 2];
      const nx = ay * bz - az * by, ny = az * bx - ax * bz, nz = ax * by - ay * bx;
      normals[a] += nx; normals[a + 1] += ny; normals[a + 2] += nz;
      normals[b] += nx; normals[b + 1] += ny; normals[b + 2] += nz;
      normals[c] += nx; normals[c + 1] += ny; normals[c + 2] += nz;
    }
    for (let i = 0; i < normals.length; i += 3) {
      const x = normals[i], y = normals[i + 1], z = normals[i + 2];
      // Squared Float32 components fit in the Number exponent range.
      const length = Math.sqrt(x * x + y * y + z * z);
      if (length > 1e-20) { normals[i] = x / length; normals[i + 1] = y / length; normals[i + 2] = z / length; }
    }
    const output = out || new Float32Array(mapping.length * 3);
    for (let i = 0; i < mapping.length; i++) {
      const src = mapping[i] * 3, dst = i * 3;
      output[dst] = normals[src]; output[dst + 1] = normals[src + 1]; output[dst + 2] = normals[src + 2];
    }
    return output;
  }

  getWireIndex(level = 1) {
    const topology = this.getTopology(level);
    if (!topology.wireIndex) {
      const q = topology.quads, edges = new Uint32Array(q.length * 2);
      for (let f = 0, e = 0; f < q.length; f += 4) for (let c = 0; c < 4; c++) { edges[e++] = q[f + c]; edges[e++] = q[f + (c + 1) % 4]; }
      topology.wireIndex = edges;
    }
    return topology.wireIndex;
  }
}

export { evaluateCsr };

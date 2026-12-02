# GNM subdivision surface

The browser uses real Catmull–Clark refinement of Google's native quad control cage. The GNM forward function and reference fitting still operate on the original **17,821 control vertices**. Geometry, expressions and fit residuals then pass through the same linear refinement operator.

| Level | Welded vertices | Render vertices with UV seams | Triangles |
| --- | ---: | ---: | ---: |
| 0 | 17,821 | 18,437 | 35,324 |
| 1 | 70,956 | 72,188 | 141,296 |
| 2 | 283,198 | 285,662 | 565,184 |

## Runtime API

```js
import { SubdivisionSurface } from './vendor/SubdivisionSurface.js';

const surface = new SubdivisionSurface(model);
const topology = surface.getTopology(level); // Lazy, level 0, 1 or 2.
const positions = surface.evaluate(nativePositions, level);
const colors = surface.evaluateColors(nativeColors, level);
const normals = surface.computeNormals(positions, level);
```

The constructor accepts the GNM model object or an object containing `numVertices`, `quads`, `triangles`, `vertexUvs`, `uvSource`, `uvTriangles`, `materialId` and `componentId`. The UV and label fields are optional. Only native control vertices are read from input attributes, so the original GNM buffer may also contain trailing seam duplicates.

- `getTopology(level)` returns `index`, `uv`, `groups`, `renderToVertex`, `vertexCount`, `geometricVertexCount`, `triangleCount`, `geometricQuads`, `geometricTriangles`, `triangleMaterial`, `componentId` and diagnostics.
- `evaluate(nativePositions, level, output?)` produces seam-split render positions. Reuse an output buffer of `vertexCount * 3` values for interactive updates.
- `evaluateColors(nativeColors, level, output?)` applies the same operator to RGB attributes.
- `evaluateAttribute(values, level, itemSize, output?)` supports other continuous attributes.
- `evaluateGeometric(values, level, output?, itemSize = 3)` returns the welded surface. Without an explicit output, it returns **reusable internal scratch storage**; copy it before the next evaluation if it must be retained.
- `computeNormals(renderPositions, level, output?)` computes area-weighted normals on welded geometry, then copies identical normals to all UV variants. This avoids lighting seams.
- `getWireIndex(level)` returns quad edges on the render topology.
- `getStencils(level)` returns CSR operators mapping each level to the immediately preceding level. Each has `pointers`, `indices`, `weights`, `rows`, and `columns`.

Render indices are grouped by `materialIndex`; assign the returned `groups` to the Three.js geometry. **Render vertex order is not the original control-vertex order.** `renderToVertex` maps render vertices to welded vertices of the selected level. `geometricTriangles` and `triangleMaterial` use ungrouped, face-local triangle order; the material array must not be paired directly with the grouped render `index`.

Apply `evaluate` to every native GLB morph delta using the same chosen level. The operation is linear, so the exported target and the interactive deformation have the same subdivision surface. Do not subdivide only the neutral geometry while retaining coarse morphs.

## Geometry, boundaries and material transitions

Each refinement keeps updated old vertices first, then edge points in deterministic first-face-encounter order, then face points. Consequently the first 17,821 rows of both the level 1 and level 2 base stencils correspond to smoothed original vertices.

Interior masks use the standard Catmull–Clark vertex, edge and face rules. Open boundaries use the cubic crease mask: `0.75 * P + 0.125 * neighborA + 0.125 * neighborB`. The GNM topology has 298 open boundary edges and no nonmanifold edges. Nonmanifold or isolated vertices would be held fixed and reported rather than silently averaged across incompatible surfaces.

Google's native triangle array consists of two blocks: all `q[0,1,2]` faces, followed by all `q[2,3,0]` faces. The implementation validates this ordering and reconstructs four independent UV corners for every quad. It also verifies that there is no UV seam across a quad interior.

UV attributes use face-varying bilinear refinement. Geometry remains welded across atlas seams. The original material split follows the `q0–q2` diagonal of every quad, including the 556 native quads whose two triangles use different materials. That split is propagated exactly, preserving boundaries between sclera, iris, pupil and other anatomical materials.

The UV interpolation is bilinear, rather than a smooth subdivision of texture coordinates. This preserves the given atlas layout and gives the offline texture baker the exact same parameterization used by the browser.

## Offline fitting and texture baking

```sh
python scripts/build_subdivision.py --max-level 2
```

The default output is `.work/refine-v2/subdivision/`. `build_subdivision.py` invokes the checked-in JavaScript implementation and serializes its actual rows. It does not maintain an independent approximation of the refinement algorithm.

```python
import numpy as np
from scipy import sparse

S = sparse.load_npz('stencil_l2.npz')
topology = np.load('topology_l2.npz')
vertices = S @ native_control_positions
render_vertices = vertices[topology['uv_source']]
uv = topology['vertex_uvs']
triangles = topology['uv_triangles']
materials = topology['render_triangle_material']
```

- `stencil_lN.npz` maps native controls directly to welded level N vertices.
- `step_lN.npz` maps level N−1 to level N and contains the exact Float32 browser weights.
- `topology_lN.npz` includes welded `quads`, `triangles`, `component_id`, and matching `triangle_material`.
- `render_triangles` / `uv_triangles` are sorted by material and index `render_uv` / `vertex_uvs`. Their matching labels are `render_triangle_material`.
- `render_to_vertex` / `uv_source` maps render vertices to the welded surface.
- `vertices` is only the fitted snapshot present at export time; always recompute `S @ new_controls` after fitting changes.

Fit against the evaluated surface, since ordinary Catmull–Clark refinement slightly contracts the control cage. The sparse matrix can be applied to residuals, Jacobians and landmark correspondence rows. Texture visibility and ray-depth checks should use this same evaluated surface.

## Verification

```sh
node --expose-gc scripts/check_subdivision.mjs
```

The exporter checks finite positions and normals, constant preservation, exact known boundary/edge/face masks, and triangle degeneracy. The bounded runtime check verifies morph linearity and exact position/normal equality across UV seams, and records local evaluation time and process memory.

On the exported reference snapshot, all triangles are nondegenerate at every level. Maximum composed row-sum error is `5.23e-8`; browser versus SciPy position error is at most `2.99e-8` meters. These tolerances reflect Float32 evaluation. They are numerical consistency checks, not photographic fitting scores.

Algorithm reference: [Subdivision Surfaces in Character Animation, Pixar / SIGGRAPH 1998](https://graphics.pixar.com/library/Geri/paper.pdf), particularly the vertex/edge/face masks and boundary crease rules. UV face-varying interpolation is an explicit implementation choice described above.

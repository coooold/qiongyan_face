#!/usr/bin/env python3
"""Export the browser's exact Catmull–Clark linear operators for scipy fitting.

This script invokes the checked-in JS implementation instead of independently
reimplementing its vertex/edge order. S1 and S2 map NATIVE 17,821 vertices to the
welded surface. Position/morph/residual evaluation is `S @ controls`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import numpy as np
from scipy import sparse


def main():
    project = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=project / '.work/refine-v2/subdivision')
    parser.add_argument('--max-level', type=int, choices=(0, 1, 2), default=2)
    parser.add_argument('--reuse-raw', action='store_true')
    args = parser.parse_args()
    output = args.output.resolve()
    raw = output / 'raw'
    output.mkdir(parents=True, exist_ok=True)
    if not args.reuse_raw:
        subprocess.run(['node', str(project / 'scripts/export-subdivision.mjs'), str(raw), str(args.max_level)], check=True)
    manifest = json.loads((raw / 'manifest.json').read_text())
    base = sparse.eye(manifest['sourceVertices'], format='csr', dtype=np.float64)
    results = []
    for entry in manifest['levels']:
        level = entry['level']
        if level > args.max_level:
            break
        directory = raw / entry['directory']
        arrays = {key: np.fromfile(directory / value['file'], dtype=value['dtype']).reshape(value['shape']) for key, value in entry['arrays'].items()}
        if level:
            step = sparse.csr_matrix((arrays.pop('weights').astype(np.float64), arrays.pop('indices'), arrays.pop('indptr')), shape=entry['stencilShape'])
            sparse.save_npz(output / f'step_l{level}.npz', step)
            base = (step @ base).tocsr()
        sparse.save_npz(output / f'stencil_l{level}.npz', base)
        # Aliases match the original GNM browser sidecar nomenclature.
        arrays['uv_source'] = arrays['render_to_vertex']
        arrays['vertex_uvs'] = arrays['render_uv']
        arrays['uv_triangles'] = arrays['render_triangles']
        np.savez_compressed(output / f'topology_l{level}.npz', **arrays)
        row_error = float(np.max(np.abs(np.asarray(base.sum(axis=1)).ravel() - 1)))
        source_file = project / 'dist/assets/fitted-vertices.bin'
        source = np.fromfile(source_file, dtype='<f4').reshape(-1, 3)
        browser_error = float(np.max(np.abs(base @ source - arrays['vertices'])))
        if row_error > 3e-6 or browser_error > 1e-6:
            raise RuntimeError(f'Browser/scipy mismatch at level {level}: {row_error=}, {browser_error=}')
        result = {'level': level, 'stencil_shape': list(base.shape), 'stencil_nnz': base.nnz,
                  'geometric_vertices': entry['geometricVertices'], 'render_vertices': entry['renderVertices'],
                  'triangles': entry['triangles'], 'max_row_sum_error': row_error,
                  'max_browser_scipy_position_error_m': browser_error, 'diagnostics': entry['diagnostics']}
        results.append(result)
        print(json.dumps(result), flush=True)
        (output / 'summary.json').write_text(json.dumps(results, indent=2))
    (output / 'README.txt').write_text(
        'stencil_lN.npz: scipy CSR mapping native controls to welded subdivided vertices.\n'
        'step_lN.npz: scipy CSR mapping level N-1 to level N, exactly the browser Float32 weights.\n'
        'topology_lN.npz: quads/triangles index WELDED geometry; triangle_material matches triangles.\n'
        'render_triangles are sorted in material groups and index render_uv/render_to_vertex.\n'
        'render_triangle_material matches render_triangles. component_id indexes welded geometry.\n'
        'vertices contains the existing fitted snapshot at export time: recalculate S @ new_controls for later fits.\n'
        'First 17,821 rows always correspond to updated native vertices; new edge and face points follow.\n'
        'UVs interpolate bilinearly per face; geometry and normals weld across texture seams.\n')


if __name__ == '__main__':
    main()

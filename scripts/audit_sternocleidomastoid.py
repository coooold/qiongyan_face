"""Compare the current neck to a frozen baseline through the production pose rig."""
import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from audit_face_details_v18 import focused_contacts
from refine_sternocleidomastoid import ASSETS, BASE, ROOT, WORK, read, topology, write


POSES = """
import fs from 'node:fs';
import path from 'node:path';
import {gunzipSync} from 'node:zlib';
import {Vector3} from './dist/vendor/three.module.js';
import {parseContainer,GNMHeadModel} from './dist/vendor/GNMModel.js';
import {HeadPoseRig,pitchLimits} from './dist/vendor/HeadPose.js';
const [base,assets,out]=process.argv.slice(1);
const packed=gunzipSync(fs.readFileSync(path.join(assets,'gnm_head_web.bin.gz')));
const {meta,sections}=parseContainer(Uint8Array.from(packed).buffer);
const model=new GNMHeadModel(meta,sections);
for(const [tag,folder] of [['old',base],['new',assets]]){
  const fit=JSON.parse(fs.readFileSync(path.join(folder,'fitted.json')));
  model.setIdentityVector(fit.identity);
  model.setExpressionVector(fit.expression);
  model.computeVertices(new Float32Array(model.numVertices*3));
  const rest=new Float32Array(Uint8Array.from(fs.readFileSync(path.join(folder,fit.verticesFile))).buffer);
  const symmetry=JSON.parse(fs.readFileSync(path.join(assets,fit.faceSymmetryFile)));
  const rig=new HeadPoseRig(model,rest,symmetry), point=new Vector3();
  for(let yaw=-50;yaw<=50;yaw+=tag==='old'?25:1){
    const {min,max}=pitchLimits(yaw);
    for(const pitch of yaw%25===0?[min,0,max]:[0]){
      rig.setPose({yaw,pitch});
      const local=rig.inHeadFrame(rest,rest.slice()), world=local.slice();
      for(let i=0;i<world.length;i+=3)point.fromArray(local,i).applyMatrix4(rig.frame).toArray(world,i);
      fs.writeFileSync(path.join(out,tag+'_'+yaw+'_'+pitch+'.bin'),Buffer.from(world.buffer));
    }
  }
}
"""


def audit(out, baseline=BASE):
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run(['node', '--input-type=module', '-e', POSES, baseline, ASSETS, out],
                   cwd=ROOT, check=True)

    def vertices(name):
        return np.fromfile(out/name, '<f4').reshape(-1, 3).astype(float)

    fit = read(ASSETS/'fitted.json')
    rows = read(ASSETS/fit['faceSymmetryFile'])['sternocleidomastoidPairs']
    pairs = np.asarray(rows)[:, :2].astype(int)
    support = np.any(vertices('new_0_0.bin') != vertices('old_0_0.bin'), axis=1)
    support[pairs.ravel()] = True
    samples = sorted(p.name[4:] for p in out.glob('old_*.bin'))
    levels = {}
    norm = lambda field: np.linalg.norm(field, axis=1)
    for level in range(3):
        stencil, faces = topology(level)
        affected = ((stencil@support.astype(float))[faces] > 0).any(axis=1)

        def contacts(sample):
            hits = []
            for tag in ('old', 'new'):
                surface = stencil@vertices(tag+'_'+sample)
                dest = out/f'{tag}-{Path(sample).stem}-L{level}.json'
                hits.append(set(map(tuple, focused_contacts(surface, faces, affected, dest))))
            assert hits[1] <= hits[0], (level, sample, hits[1]-hits[0])
            return dict(pose=Path(sample).stem, baselineContacts=len(hits[0]), finalContacts=len(hits[1]))

        with ThreadPoolExecutor(3) as pool:
            contact_report = list(pool.map(contacts, samples))
        ids, indices = np.unique(faces[affected], return_inverse=True)
        patch = stencil[ids]
        def edges(sample):
            corners = (patch@vertices(sample))[indices.reshape(-1, 3)]
            return corners[:, 1]-corners[:, 0], corners[:, 2]-corners[:, 0]

        neutral = norm(np.cross(*edges('new_0_0.bin')))
        lower_bound = 1.
        a, b = edges('new_-50_0.bin')
        for yaw in range(-49, 51):
            next_a, next_b = edges(f'new_{yaw}_0.bin')
            da, db = next_a-a, next_b-b
            # The cross product along each chord is quadratic. Subtract the
            # two nonconstant coefficient norms to bound area for all t in [0,1].
            bound = norm(np.cross(a,b))-norm(np.cross(da,b)+np.cross(a,db))-norm(np.cross(da,db))
            lower_bound = min(lower_bound, float((bound/neutral).min()))
            a, b = next_a, next_b
        assert lower_bound > 0
        levels[level] = dict(affectedFaces=int(affected.sum()), contactPoses=contact_report,
                             minAreaRatioLowerBoundOnOneDegreeYawChords=lower_bound)

    def delta(sample):
        return vertices('new_'+sample)-vertices('old_'+sample)
    mirror_error = max(norm(delta(sample)[pairs[:,0]]-delta('-'+sample)[pairs[:,1]]*[-1,1,1]).max()
                       for sample in samples if int(sample.split('_')[0]) > 0)
    assert mirror_error < 1e-7
    write(out/'geometry-audit.json', dict(levels=levels, maximumMirroredPoseDeltaErrorMm=mirror_error*1000))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=WORK/'geometry')
    parser.add_argument('--baseline', type=Path, default=BASE)
    args = parser.parse_args()
    audit(args.out.resolve(), args.baseline.resolve())

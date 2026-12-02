#!/usr/bin/env python3
"""Reproduce the v18 medial closure from frozen05 and exact front/medial data."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=Path(__file__).resolve().parents[5]
EXPECTED='82c7e462c753d843a68b9e8d2ea5b3cbd8e6ce0eef6f81ba95462d8f84523a86'
NONPENETRATION='717418415961158ea13dd5dfcf6d4cada78929e2855d06c394d4cf424c8369d3'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'.work/v18/eye-closure-reproduced')
    p.add_argument('--skip-final-runtime',action='store_true')
    args=p.parse_args();out=args.out.resolve()
    assert out!=HERE and HERE not in out.parents,'Outputs must not overwrite frozen deliverables.'
    frozen=HERE/'closure-source05';manifest=json.loads((frozen/'manifest-v18.json').read_text())
    for name,digest in manifest['files'].items():assert sha(frozen/name)==digest,name
    assert sha(ROOT/'dist/assets/gnm_head_web.bin.gz')==manifest['official_model_sha256']
    for kind in ['front','medial']:
        assert sha(HERE/f'closure-{kind}-gap-constraints-v18.json')==manifest[f'{kind}_constraints_sha256']
    assert sha(HERE/'closure-medial-nonpenetration-v18.json')==NONPENETRATION
    source=out/'source05';source.mkdir(parents=True,exist_ok=True)
    # Copy retained auxiliary assets before overriding the frozen05 inputs.
    # Thus reproduction does not depend on a newer deployed fit or atlas.
    for item in (ROOT/'scripts/data/v18/baseline-v17').iterdir():
        if item.is_file():shutil.copyfile(item,source/item.name)
    for name in manifest['files']:shutil.copyfile(frozen/name,source/name)
    runtime05=out/'runtime05';candidate=out/'candidate';runtime=out/'runtime-final'
    subprocess.run(['node',str(ROOT/'scripts/export_face_detail_runtime_v18.mjs'),
        '--candidate',str(source),'--output',str(runtime05)],cwd=ROOT,check=True)
    subprocess.run([sys.executable,str(ROOT/'scripts/refine_blink_medial_v18.py'),
        '--source',str(source),'--source-runtime',str(runtime05),
        '--constraints',str(HERE/'closure-medial-gap-constraints-v18.json'),
        '--nonpenetration',str(HERE/'closure-medial-nonpenetration-v18.json'),
        '--fraction','1.4','--limit-mm','.9','--pin-inner-return','--skip-quick','--out',str(candidate)],cwd=ROOT,check=True)
    digest=sha(candidate/'blink-clearance-corrective-v18.bin')
    assert digest==EXPECTED,{'expected':EXPECTED,'actual':digest}
    for name in ['fitted-vertices.bin','fitted-displacement.bin']:
        assert sha(candidate/name)==manifest['files'][name],name
    if not args.skip_final_runtime:
        subprocess.run(['node',str(ROOT/'scripts/export_face_detail_runtime_v18.mjs'),
            '--candidate',str(candidate),'--output',str(runtime)],cwd=ROOT,check=True)
    print(json.dumps({'status':'byte-identical corrective reproduced','output':str(out),
        'corrective_sha256':digest,'neutral_native_and_bind_preserved':True,
        'runtime_states':0 if args.skip_final_runtime else 9},indent=2))


if __name__=='__main__':main()

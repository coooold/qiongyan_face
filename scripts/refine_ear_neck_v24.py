"""Integrate the broader cheek transition over the intervening nose-only v23."""
import argparse
import json
from pathlib import Path

import numpy as np

from refine_ear_neck_v22 import BASE as ORIGINAL, ROOT, build, read, sha

BASE = ROOT/'scripts/data/v24/baseline-v23'
V22 = ROOT/'scripts/data/posterior-nostril/baseline-v22'
WORK = ROOT/'.work/ear-neck-v24'


def refine(out):
    report = build(out/'wide-on-v21',broad=True)
    release = read(ROOT/'scripts/data/posterior-nostril/release-v23.json')['sha256']
    for f,k in [('fitted-vertices.bin','native_sha256'),('fitted-displacement.bin','bind_sha256')]:
        assert sha(BASE/f)==release['dist/assets/'+f]
        original,prior,current,wide = [np.fromfile(p/f,'<f4').reshape(-1,3) for p in
                                        (ORIGINAL,V22,BASE,out/'wide-on-v21')]
        neck = np.any((wide!=original)|(prior!=original),axis=1)
        assert np.array_equal(current[neck],prior[neck])
        result = current.copy()
        result[neck] = wide[neck]
        result.tofile(out/f)
        report[k] = sha(out/f)
    report.update(version=24,immediate_baseline='2026-12-03-posterior-nostril-v23',
                  geometry_comparison_baseline='2026-12-03-profile-nostril-v21',
                  immediate_baseline_native_sha256=sha(BASE/'fitted-vertices.bin'),
                  immediate_baseline_bind_sha256=sha(BASE/'fitted-displacement.bin'))
    (out/'sublobular-neck-v24.json').write_bytes((json.dumps(report,indent=2)+'\n').encode())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=WORK/'candidate')
    refine(p.parse_args().out)


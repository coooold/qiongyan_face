"""Extract the shipped official GNMW asset for NumPy fitting, without re-download."""
import argparse,gzip,json,pathlib,struct
import numpy as np

def main():
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    raw=pathlib.Path(a.model).read_bytes()
    if raw[:2]==b'\x1f\x8b':raw=gzip.decompress(raw)
    if raw[:4]!=b'GNMW':raise ValueError('Expected official GNMW container')
    version,length=struct.unpack_from('<II',raw,4)
    if version!=1:raise ValueError('Unsupported GNMW format')
    meta=json.loads(raw[12:12+length]);result={}
    for s in meta['sections']:
        dt=np.dtype(s['dtype']);result[s['name']]=np.frombuffer(raw,dtype=dt,count=s['byteLength']//dt.itemsize,offset=12+length+s['offset']).reshape(s['shape'])
    dest=pathlib.Path(a.out);dest.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(dest,**result)
    print('Prepared',dest,meta.get('meta',{}).get('model','GNMW'))

if __name__=='__main__':main()

#!/usr/bin/env python3
"""Prune needle/floater splats from a 3DGS .ply (Brush/Nerfstudio export).
Removes splats that are very elongated (needle streaks), huge, or near-transparent.
Usage: python3 prune_ply.py input.ply output.ply [--max-ratio 20] [--min-opacity 0.05]
"""
import argparse, struct, sys
import numpy as np

def read_ply(path):
    with open(path,'rb') as f:
        header=b''
        while b'end_header' not in header:
            header+=f.readline()
        lines=header.decode('ascii',errors='ignore').splitlines()
        n=0; props=[]
        for ln in lines:
            if ln.startswith('element vertex'): n=int(ln.split()[-1])
            if ln.startswith('property'): props.append(ln.split()[-1])
        fmt='binary_little_endian' in header.decode()
        if not fmt: sys.exit('only binary ply supported')
        dt=np.dtype([(p,'<f4') for p in props])
        data=np.fromfile(f,dtype=dt,count=n)
    return header,data,props

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('inp'); ap.add_argument('out')
    ap.add_argument('--max-ratio',type=float,default=20.0,help='max scale elongation ratio')
    ap.add_argument('--min-opacity',type=float,default=0.05)
    ap.add_argument('--max-scale',type=float,default=2.0,help='max splat scale in scene units')
    a=ap.parse_args()
    header,data,props=read_ply(a.inp)
    print(f'{len(data)} splats, properties: {props}')
    keep=np.ones(len(data),bool)
    if all(k in props for k in ('scale_0','scale_1','scale_2')):
        s=np.exp(np.stack([data['scale_0'],data['scale_1'],data['scale_2']],axis=1))
        ratio=s.max(1)/np.maximum(s.min(1),1e-9)
        keep &= ratio < a.max_ratio
        keep &= s.max(1) < a.max_scale
        print(f'elongation ratio median {np.median(ratio):.1f}, p95 {np.percentile(ratio,95):.1f}')
    if 'opacity' in props:
        op=1/(1+np.exp(-data['opacity']))
        keep &= op > a.min_opacity
    out=data[keep]
    print(f'kept {len(out)} ({len(out)/len(data)*100:.1f}%)')
    hdr=header.decode().replace(f'element vertex {len(data)}',f'element vertex {len(out)}')
    with open(a.out,'wb') as f:
        f.write(hdr.encode()); out.tofile(f)
if __name__=='__main__': main()

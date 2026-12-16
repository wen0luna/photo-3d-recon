#!/usr/bin/env python3
"""Align a WorldMirror Gaussian ply to OSM local metres via camera GPS.
Usage: align_gs_to_osm.py <wm-dir> <crops.csv> <in.ply> <out.ply> [lat0 lon0]
Estimates similarity transform (Umeyama) from WorldMirror camera centres
(transforms.json, OpenGL) to GPS local ENU metres (x=east,y=up,z=-north),
applies it to ply xyz, log-scales and rotation quaternions. Pure stdlib+numpy if present, else fails loudly.
"""
import csv,json,math,struct,sys
import numpy as np
wm,crops,inp,out=sys.argv[1:5]
lat0=float(sys.argv[5]) if len(sys.argv)>5 else 53.21577
lon0=float(sys.argv[6]) if len(sys.argv)>6 else -6.66503
tr=json.load(open(f"{wm}/transforms.json"))
frames={f['file_path'].split('/')[-1]:f['transform_matrix'] for f in tr['frames']}
src=[];dst=[]
for row in csv.DictReader(open(crops)):
    m=frames.get(row['filename'])
    if not m: continue
    src.append([m[0][3],m[1][3],m[2][3]])
    lat,lon=float(row['lat']),float(row['lon'])
    dst.append([(lon-lon0)*111320*math.cos(math.radians(lat0)),2.0,-(lat-lat0)*110540])
src=np.array(src);dst=np.array(dst)
print(f"cameras matched: {len(src)}")
ms,md=src.mean(0),dst.mean(0);X=src-ms;Y=dst-md
U,S,Vt=np.linalg.svd(X.T@Y)
R=Vt.T@U.T
if np.linalg.det(R)<0: Vt[-1]*=-1;R=Vt.T@U.T
scale=(S.sum())/(X**2).sum()
t=md-scale*R@ms
pred=(scale*(R@src.T)).T+t
err=np.linalg.norm(pred-dst,axis=1)
print(f"scale={scale:.4f} m/unit  align err median={np.median(err):.2f}m max={err.max():.2f}m")
# parse ply
data=open(inp,'rb').read();end=data.index(b'end_header\n')+len(b'end_header\n')
header=data[:end].decode();props=[];count=0
for line in header.splitlines():
    if line.startswith('element vertex'):count=int(line.split()[-1])
    if line.startswith('property float'):props.append(line.split()[-1])
fmt='<'+'f'*len(props);stride=struct.calcsize(fmt)
idx={p:i for i,p in enumerate(props)}
# quaternion rotation matrix -> quat
def mat2quat(R):
    tr_=np.trace(R)
    if tr_>0:
        s=math.sqrt(tr_+1)*2;return np.array([s/4,(R[2,1]-R[1,2])/s,(R[0,2]-R[2,0])/s,(R[1,0]-R[0,1])/s])
    i=np.argmax(np.diag(R));j=(i+1)%3;k=(i+2)%3
    s=math.sqrt(1+R[i,i]-R[j,j]-R[k,k])*2;q=np.zeros(4);q[0]=(R[k,j]-R[j,k])/s;q[i+1]=s/4;q[j+1]=(R[j,i]+R[i,j])/s;q[k+1]=(R[k,i]+R[i,k])/s;return q
qr=mat2quat(R)
def qmul(a,b):
    w1,x1,y1,z1=a;w2,x2,y2,z2=b
    return np.array([w1*w2-x1*x2-y1*y2-z1*z2,w1*x2+x1*w2+y1*z2-z1*y2,w1*y2-x1*z2+y1*w2+z1*x2,w1*z2+x1*y2-y1*x2+z1*w2])
outb=bytearray(data[:end]);logscale=math.log(scale)
for n in range(count):
    vals=list(struct.unpack_from(fmt,data,end+n*stride))
    p=np.array([vals[idx['x']],vals[idx['y']],vals[idx['z']]])
    p2=scale*R@p+t
    vals[idx['x']],vals[idx['y']],vals[idx['z']]=p2
    for sname in ('scale_0','scale_1','scale_2'):
        if sname in idx:vals[idx[sname]]+=logscale
    if 'rot_0' in idx:
        q=np.array([vals[idx[f'rot_{i}']] for i in range(4)]);q=q/np.linalg.norm(q)
        q2=qmul(qr,q);q2/=np.linalg.norm(q2)
        for i in range(4):vals[idx[f'rot_{i}']]=q2[i]
    outb+=struct.pack(fmt,*vals)
open(out,'wb').write(outb)
print(f"wrote {out} ({count} gaussians) in OSM local metres, origin {lat0},{lon0}")

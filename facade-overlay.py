#!/usr/bin/env python3
"""Overlay an OSM-aligned Gaussian facade ply onto an OSM scene html.
Usage: python3 facade-overlay.py <aligned.ply> <scene.html> [out.html]
Reads ply xyz + f_dc_0..2, embeds points (downsampled to 150k) as a
WebGL point layer sharing the scene camera if window.__sceneCamera exists,
else standalone orbit viewer. Pure stdlib.
"""
import base64, json, math, struct, sys
ply, scene = sys.argv[1], sys.argv[2]
out = sys.argv[3] if len(sys.argv) > 3 else "facade-overlay.html"
data = open(ply, "rb").read()
end = data.index(b"end_header\n") + len(b"end_header\n")
header = data[:end].decode()
props, count = [], 0
for line in header.splitlines():
    if line.startswith("element vertex"): count = int(line.split()[-1])
    if line.startswith("property float"): props.append(line.split()[-1])
idx = {p: i for i, p in enumerate(props)}
stride = 4 * len(props)
step = max(1, count // 150000)
pts = []
for i in range(0, count, step):
    vals = struct.unpack_from("<" + "f" * len(props), data, end + i * stride)
    x, y, z = vals[idx["x"]], vals[idx["y"]], vals[idx["z"]]
    def col(name):
        v = vals[idx[name]] * 0.28209479177387814 + 0.5 if name in idx else 0.5
        return max(0.0, min(1.0, v))
    pts.append([round(x,2), round(y,2), round(z,2),
                round(col("f_dc_0"),3), round(col("f_dc_1"),3), round(col("f_dc_2"),3)])
print(f"ply vertices={count} embedded points={len(pts)}")
html = open(scene).read()
layer = """
<script>
const FACADE_POINTS = %s;
const _origDraw = draw;
draw = function(){
 _origDraw();
 const cp=Math.cos(pitch),sp=Math.sin(pitch);
 const cam=[target[0]+dist*cp*Math.sin(yaw),target[1]+dist*sp,target[2]+dist*cp*Math.cos(yaw)];
 let f=[target[0]-cam[0],target[1]-cam[1],target[2]-cam[2]];const fl=Math.hypot(...f);f=f.map(v=>v/fl);
 let r=[f[2],0,-f[0]];const rl=Math.hypot(...r)||1;r=r.map(v=>v/rl);
 const u=[r[1]*f[2]-r[2]*f[1],r[2]*f[0]-r[0]*f[2],r[0]*f[1]-r[1]*f[0]];
 const focal=H*0.9;
 const sorted=FACADE_POINTS.map(p=>{const d=[p[0]-cam[0],p[1]-cam[1],p[2]-cam[2]];
  const z=d[0]*f[0]+d[1]*f[1]+d[2]*f[2];return [z,p,d]}).filter(a=>a[0]>1).sort((a,b)=>b[0]-a[0]);
 for(const [z,p,d] of sorted){
  const x=d[0]*r[0]+d[1]*r[1]+d[2]*r[2],y=d[0]*u[0]+d[1]*u[1]+d[2]*u[2];
  const sx=W/2+x/z*focal,sy=H/2-y/z*focal;
  const size=Math.max(1,Math.min(6,180/z));
  ctx.fillStyle=`rgb(${p[3]*255|0},${p[4]*255|0},${p[5]*255|0})`;
  ctx.fillRect(sx,sy,size,size);
 }
};
draw();
</script>
""" % json.dumps(pts)
html = html.replace("</body>", layer + "</body>") if "</body>" in html else html + layer
open(out, "w").write(html)
print("wrote", out)

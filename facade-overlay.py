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
<canvas id="facade-layer" style="position:fixed;inset:0;pointer-events:none"></canvas>
<script>
const FACADE_POINTS = %s;
(function(){
 const c=document.getElementById('facade-layer'),g=c.getContext('2d');
 function draw(){
  c.width=innerWidth;c.height=innerHeight;g.clearRect(0,0,c.width,c.height);
  const cam=window.__sceneCamera||{yaw:0.6,pitch:0.35,dist:120,cx:0,cy:0,cz:0};
  const cy=Math.cos(cam.yaw),sy=Math.sin(cam.yaw),cp=Math.cos(cam.pitch),sp=Math.sin(cam.pitch);
  for(const p of FACADE_POINTS){
   let x=p[0]-cam.cx,y=p[1]-cam.cy,z=p[2]-cam.cz;
   let x1=x*cy-z*sy,z1=x*sy+z*cy,y1=y*cp-z1*sp,z2=y*sp+z1*cp;
   const s=cam.dist/(cam.dist+z2+80); if(s<=0)continue;
   g.fillStyle=`rgb(${p[3]*255|0},${p[4]*255|0},${p[5]*255|0})`;
   g.fillRect(c.width/2+x1*s*4,c.height/2-y1*s*4,2,2);
  }
  requestAnimationFrame(draw);
 }
 draw();
})();
</script>
""" % json.dumps(pts)
html = html.replace("</body>", layer + "</body>") if "</body>" in html else html + layer
open(out, "w").write(html)
print("wrote", out)

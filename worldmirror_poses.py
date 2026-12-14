#!/usr/bin/env python3
"""WorldMirror 2.0 pose estimation -> Nerfstudio dataset.
Input: folder of images. Output: dataset dir with images/, transforms.json,
sparse_pc.ply (init points) ready for splatfacto / Brush.
Needs HY-World-2.0 installed (see README-worldmirror.md), CUDA 12.8, ~5GB weights.
8GB VRAM: keep --target-size <= 518 and few frames; raise if memory allows.
"""
import argparse, json, os, shutil, glob

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('images'); ap.add_argument('out')
    ap.add_argument('--target-size',type=int,default=518)
    a=ap.parse_args()
    from hyworld2.worldrecon.pipeline import WorldMirrorPipeline
    pipe=WorldMirrorPipeline.from_pretrained('tencent/HY-World-2.0')
    os.makedirs(a.out,exist_ok=True)
    result=pipe(input_path=a.images, output_path=a.out,
                target_size=a.target_size, save_gs=True, save_camera=True)
    print('WorldMirror done:',result)
    # Convert camera_params.json -> transforms.json if present
    cam=os.path.join(a.out,'camera_params.json')
    if os.path.exists(cam):
        data=json.load(open(cam))
        frames=[]
        items=data if isinstance(data,list) else data.get('frames',data.get('cameras',[]))
        for i,c in enumerate(items):
            mat=c.get('c2w') or c.get('transform_matrix') or c.get('extrinsics')
            name=c.get('file_path') or c.get('image') or f'{i:04d}.jpg'
            frames.append({'file_path':f'images/{os.path.basename(name)}','transform_matrix':mat})
        tf={'camera_model':'OPENCV','ply_file_path':'sparse_pc.ply','frames':frames}
        # intrinsics from first camera if available
        if items and 'intrinsics' in items[0]:
            K=items[0]['intrinsics']
            tf.update(fl_x=K[0][0],fl_y=K[1][1],cx=K[0][2],cy=K[1][2])
        json.dump(tf,open(os.path.join(a.out,'transforms.json'),'w'),indent=2)
        print(f'wrote transforms.json with {len(frames)} frames')
    # init points: prefer points.ply, else gaussians.ply positions
    for cand in ('points.ply','point_cloud.ply','gaussians.ply'):
        src=os.path.join(a.out,cand)
        if os.path.exists(src):
            shutil.copy(src,os.path.join(a.out,'sparse_pc.ply'))
            shutil.copy(src,os.path.join(a.out,'init.ply'))
            print('init points from',cand); break
    # copy images in
    imgdir=os.path.join(a.out,'images'); os.makedirs(imgdir,exist_ok=True)
    for f in glob.glob(os.path.join(a.images,'*')):
        if f.lower().endswith(('.jpg','.jpeg','.png')):
            shutil.copy(f,imgdir)
if __name__=='__main__': main()

#!/usr/bin/env python3
"""Fix 3DGS render artifacts with NVIDIA Difix (single-step diffusion).
Usage: python3 difix_fix.py renders/ fixed/ [--ref reference.jpg]
Needs: pip install diffusers transformers accelerate torch (CUDA 12.8 build for RTX 5050)
Model: nvidia/difix (or nvidia/difix_ref with --ref), ~512px inference.
"""
import argparse, os, glob
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('inp'); ap.add_argument('out')
    ap.add_argument('--ref',default=None,help='reference photo to guide fixing')
    a=ap.parse_args()
    from pipeline_difix import DifixPipeline
    from diffusers.utils import load_image
    import torch
    model="nvidia/difix_ref" if a.ref else "nvidia/difix"
    pipe=DifixPipeline.from_pretrained(model,trust_remote_code=True,torch_dtype=torch.float16)
    pipe.to("cuda")
    os.makedirs(a.out,exist_ok=True)
    files=sorted(glob.glob(os.path.join(a.inp,'*.png'))+glob.glob(os.path.join(a.inp,'*.jpg')))
    ref=load_image(a.ref) if a.ref else None
    for f in files:
        img=load_image(f)
        kw=dict(prompt="remove degradation",image=img,num_inference_steps=1,timesteps=[199],guidance_scale=0.0)
        if ref is not None: kw['ref_image']=ref
        out=pipe(**kw).images[0]
        out.save(os.path.join(a.out,os.path.basename(f)))
        print('fixed',f)
if __name__=='__main__': main()

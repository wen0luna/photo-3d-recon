# Photo 3D Reconstruction

Scene pipeline (coverage check -> source assessment -> download ->
supplement -> core subset/crop -> poses -> training -> comparison):
see PIPELINE.md, with scene_pipeline.py for assess/prepare stages.

For an offline route corridor inventory and an approximate Blender/GLB
prototype, see [ROUTE_PIPELINE.md](ROUTE_PIPELINE.md). This is not yet a
complete driving simulator or an automatic photo-reconstruction pipeline.

Web page uploads one or many photos and creates a reconstruction job.
Backend pipeline (Azure GPU, retained image naas3dgsdeng.azurecr.io/nerfstudio:latest):
photos -> ns-process-data (COLMAP) -> ns-train splatfacto -> ns-export gaussian-splat (.ply)

- Best: 20-100 overlapping photos walking around the scene, sharp, same lighting.
- Minimum for multi-view: 3+; single photo cannot do true 3DGS, job returns needs_more_photos.
- GPU quota pending (T4/A10/A100 requests submitted 2026-12-14). Jobs queue until quota approved.
- Budget cap USD 20, temporary GPU machine deleted after training, image retained in ACR.

## Layout
- `pipeline/run_recon.py` - reconstruction pipeline entry point
- `Dockerfile` - image based on Nerfstudio official image, retained in Azure ACR
- `azure/train.sh` - training script for the Naas Main Street example
- Web upload page: Muse Space "照片 3D 重建" (slug zhao-pian-3d-zhong-jian)

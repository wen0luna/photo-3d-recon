FROM ghcr.io/nerfstudio-project/nerfstudio:latest
WORKDIR /data
COPY images_front /data/images_front
COPY colmap/sparse /data/colmap/sparse
COPY metadata.csv metadata.json README.md /data/
COPY azure/train.sh /data/train.sh
RUN chmod +x /data/train.sh && mkdir -p /outputs
CMD ["/data/train.sh"]

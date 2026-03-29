#!/usr/bin/env bash
set -euo pipefail
VIDEO="${1:-}"
OUTDIR="${2:-}"
if [[ -z "${VIDEO}" || -z "${OUTDIR}" ]]; then
  echo "Usage: bash 00_extract_frames.sh /path/to/video.mp4 /path/to/output_dir"
  exit 1
fi
mkdir -p "${OUTDIR}/images"

FPS=$(ffprobe -v error -select_streams v:0 -show_entries stream=r_frame_rate \
  -of default=noprint_wrappers=1:nokey=1 "${VIDEO}" | awk -F/ '{ if ($2>0) print $1/$2; else print 30.0 }')
if [[ -z "${FPS}" ]]; then FPS=30.0; fi
echo "[INFO] FPS=${FPS}"

ffmpeg -y -i "${VIDEO}" -vsync 0 "${OUTDIR}/images/%06d.png"

python3 - <<PY
import glob, os
fps=float("${FPS}") if float("${FPS}")>1e-6 else 30.0
imgs=sorted(glob.glob(os.path.join("${OUTDIR}","images","*.png")))
with open(os.path.join("${OUTDIR}","timestamps.txt"),"w") as f:
    for i,_ in enumerate(imgs):
        f.write(f"{i/fps:.6f}\n")
print("[INFO] frames=",len(imgs),"fps=",fps)
PY

python3 - <<PY
import glob, os
fps=float("${FPS}") if float("${FPS}")>1e-6 else 30.0
imgs=sorted(glob.glob(os.path.join("${OUTDIR}","images","*.png")))
rgb_txt=os.path.join("${OUTDIR}","rgb.txt")
with open(rgb_txt, "w") as f:
    f.write("# color images\n")
    f.write("# timestamp filename\n")
    f.write("# generated for ORB-SLAM3 mono_tum\n")
    for i, path in enumerate(imgs):
        rel=os.path.join("images", os.path.basename(path))
        f.write(f"{i/fps:.6f} {rel}\n")
print("[INFO] wrote", rgb_txt)
PY

python3 - <<PY
import cv2, math, os
outdir="${OUTDIR}"
img=cv2.imread(os.path.join(outdir,"images","000001.png"))
if img is None:
    img=cv2.imread(os.path.join(outdir,"images","000000.png"))
if img is None:
    raise SystemExit("Cannot read first frame")
h,w=img.shape[:2]
fov_deg=90.0
fx=0.5*w/math.tan(math.radians(fov_deg/2))
fy=fx
cx=w/2; cy=h/2
fps=int(round(float("${FPS}"))) if float("${FPS}")>1e-6 else 30
yaml=f"""%YAML:1.0
 
File.version: "1.0"

Camera.type: "PinHole"
Camera1.fx: {fx:.6f}
Camera1.fy: {fy:.6f}
Camera1.cx: {cx:.6f}
Camera1.cy: {cy:.6f}

Camera1.k1: 0.0
Camera1.k2: 0.0
Camera1.p1: 0.0
Camera1.p2: 0.0
Camera1.k3: 0.0

Camera.width: {w}
Camera.height: {h}
Camera.fps: {fps}
Camera.RGB: 1

ORBextractor.nFeatures: 1200
ORBextractor.scaleFactor: 1.2
ORBextractor.nLevels: 8
ORBextractor.iniThFAST: 20
ORBextractor.minThFAST: 7

Viewer.KeyFrameSize: 0.05
Viewer.KeyFrameLineWidth: 1.0
Viewer.GraphLineWidth: 0.9
Viewer.PointSize: 2.0
Viewer.CameraSize: 0.08
Viewer.CameraLineWidth: 3.0
Viewer.ViewpointX: 0.0
Viewer.ViewpointY: -0.7
Viewer.ViewpointZ: -1.8
Viewer.ViewpointF: 500.0
"""
path=os.path.join(outdir,"cam.yaml")
open(path,"w").write(yaml)
print("[INFO] wrote",path,"W,H=",w,h)
PY

echo "[DONE] Wrote: ${OUTDIR}/images/, ${OUTDIR}/timestamps.txt, ${OUTDIR}/rgb.txt, ${OUTDIR}/cam.yaml"

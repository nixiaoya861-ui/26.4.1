# trav_mapping (offline video -> global map + trajectory + route)

This package turns a moving monocular video into:
- a camera trajectory `camera_traj.csv`
- a video-derived global traversability map `trav_map.pgm/.yaml`
- a visualization `global_map.png`
- a planned route `traj.csv`
- an optional animated GIF `mapping_navigation.gif`

## Pipeline

The current pipeline is organized as four stages:
- frame extraction: writes `images/`, `timestamps.txt`, `rgb.txt`, `cam.yaml`
- trajectory estimation: prefers `ORB-SLAM3`, falls back to the existing OpenCV monocular VO if ORB-SLAM3 fails
- video understanding + fusion: runs segmentation, optional depth estimation, and fuses traversable evidence into a 2D global map
- route planning: samples a reachable goal and writes `traj.csv`

The code is now structured so that trajectory, depth, and segmentation are separate backends:
- trajectory backend: `orbslam3` or `opencv_vo`
- depth backend: `depth_anything` or geometry fallback
- segmentation backend: `segformer` or `segformer_sam2`

On this repo as checked in, the path that runs immediately is:
- `ORB-SLAM3` attempted first
- `SegFormer` segmentation
- `Depth Anything` only if the model is available locally or you allow online Hugging Face loading
- geometry projection fallback if no depth model is available

## Folder structure

```text
trav_mapping/
  data/
    images/                # extracted frames
    timestamps.txt         # per-frame timestamps
    rgb.txt                # ORB-SLAM3 mono_tum association file
    cam.yaml               # monocular camera config
  outputs/
    camera_traj.csv
    camera_traj_orbslam3.tum
    traj.csv
    global_map.png
    trav_map.pgm + trav_map.yaml
    trav_map_vis.png
    trav_overlay.mp4
  scripts/
    00_extract_frames.sh
    05_estimate_vo_traj.py
    10_make_traj_csv.py
    15_plan_route.py
    20_build_route_from_video.py
    mp.py
```

## Quick start

Run this from the project root:

```bash
python3 trav_mapping/scripts/20_build_route_from_video.py \
  --video /home/xiaoya/scenario.mp4
```

Primary outputs:
- `trav_mapping/outputs/camera_traj.csv`
- `trav_mapping/outputs/trav_map.pgm`
- `trav_mapping/outputs/trav_map.yaml`
- `trav_mapping/outputs/global_map.png`
- `trav_mapping/outputs/traj.csv`

Optional animated GIF:

```bash
python3 trav_mapping/scripts/20_build_route_from_video.py \
  --video /home/xiaoya/scenario.mp4 \
  --with_gif
```

Optional overlay video:

```bash
python3 trav_mapping/scripts/20_build_route_from_video.py \
  --video /home/xiaoya/scenario.mp4 \
  --with_overlay
```

## Useful options

- `--traj_backend auto|orbslam3|opencv_vo`
- `--depth_backend auto|depth_anything|none`
- `--seg_backend auto|segformer|segformer_sam2`
- `--with_gif` exports `mapping_navigation.gif`
- `--gif_fps 8 --gif_mapping_sample 1 --gif_nav_sample 1` control GIF pacing
- `--scale_m 1.0` rescales the saved trajectory before map fusion and route planning
- `--step_scale 0.10` controls only the OpenCV fallback VO step size
- `--cam_pitch_deg 12.0 --cam_h 1.0` tune the geometry fallback
- `--map_min_votes 2 --map_close_px 3 --map_dilate_px 0` tune map conservativeness
- `--online_hf` allows online Hugging Face loading instead of cached local files only
- `--sam2_config ... --sam2_checkpoint ...` enables SAM2 refinement when the package is installed

## Notes

- `global_map.png` is the final video-derived global map visualization with the planned route.
- `trav_map_vis.png` is the fused map visualization before route planning.
- `traj.csv` is the planned route, not the raw per-frame camera motion.
- `camera_traj.csv` is the trajectory used for map fusion and route planning.
- Monocular scale is still not observable by itself. If you need metric alignment, tune `--scale_m`.

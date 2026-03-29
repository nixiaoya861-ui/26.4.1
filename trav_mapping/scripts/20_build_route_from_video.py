#!/usr/bin/env python3
import argparse
import subprocess
from pathlib import Path


def run_cmd(cmd, check=True):
    print("[RUN]", " ".join(str(part) for part in cmd), flush=True)
    return subprocess.run([str(part) for part in cmd], check=check)


def find_default_orb_vocab():
    candidates = [
        Path("/home/xiaoya/orbws/ORB_SLAM3/Vocabulary/ORBvoc.txt"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return Path("")


def find_default_orb_runner(root):
    candidates = [
        root / "scripts" / "mono_tum_headless",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return Path("")


def try_build_orbslam3_traj(args, scripts, data_dir, camera_traj, tum_traj):
    orb_runner = Path(args.orb_runner) if args.orb_runner else find_default_orb_runner(scripts.parent)
    orb_vocab = Path(args.orb_vocab) if args.orb_vocab else find_default_orb_vocab()
    if not orb_runner.exists():
        return False, f"ORB-SLAM3 runner not found: {orb_runner}"
    if not orb_vocab.exists():
        return False, f"ORB-SLAM3 vocabulary not found: {orb_vocab}"

    if tum_traj.exists():
        tum_traj.unlink()

    proc = run_cmd(
        [
            orb_runner,
            orb_vocab,
            data_dir / "cam.yaml",
            data_dir,
            tum_traj,
        ],
        check=False,
    )
    if proc.returncode != 0 or not tum_traj.exists() or tum_traj.stat().st_size == 0:
        return False, f"runner_exit={proc.returncode} tum_exists={tum_traj.exists()}"

    run_cmd(
        [
            "python3",
            scripts / "10_make_traj_csv.py",
            "--tum",
            tum_traj,
            "--timestamps",
            data_dir / "timestamps.txt",
            "--out",
            camera_traj,
            "--scale",
            str(args.scale_m),
            "--plane_axes",
            args.orb_plane_axes,
        ]
    )
    return True, f"runner={orb_runner}"


def build_fallback_traj(args, scripts, data_dir, camera_traj):
    run_cmd(
        [
            "python3",
            scripts / "05_estimate_vo_traj.py",
            "--images_dir",
            data_dir / "images",
            "--timestamps",
            data_dir / "timestamps.txt",
            "--cam_yaml",
            data_dir / "cam.yaml",
            "--out",
            camera_traj,
            "--work_w",
            str(max(640, args.work_w * 2)),
            "--step_scale",
            str(args.step_scale),
            "--global_scale",
            str(args.scale_m),
        ]
    )


def main():
    root = Path(__file__).resolve().parents[1]
    scripts = root / "scripts"

    ap = argparse.ArgumentParser(description="End-to-end pipeline: video -> map -> random-goal route csv")
    ap.add_argument("--video", default=str(root / "data" / "scenario.mp4"))
    ap.add_argument("--data_dir", default=str(root / "data"))
    ap.add_argument("--output_dir", default=str(root / "outputs"))
    ap.add_argument("--goal_seed", type=int, default=7)
    ap.add_argument("--min_goal_dist", type=float, default=4.0)
    ap.add_argument("--work_w", type=int, default=448)
    ap.add_argument("--skip", type=int, default=2)
    ap.add_argument("--step_scale", type=float, default=0.10)
    ap.add_argument("--scale_m", type=float, default=1.0)
    ap.add_argument("--cam_h", type=float, default=1.0)
    ap.add_argument("--cam_pitch_deg", type=float, default=12.0)
    ap.add_argument("--fov_deg", type=float, default=90.0)
    ap.add_argument("--map_min_votes", type=float, default=2.0)
    ap.add_argument("--map_close_px", type=int, default=3)
    ap.add_argument("--map_dilate_px", type=int, default=0)
    ap.add_argument("--online_hf", action="store_true")
    ap.add_argument("--with_overlay", action="store_true")
    ap.add_argument("--with_gif", action="store_true")
    ap.add_argument("--gif_fps", type=float, default=8.0)
    ap.add_argument("--gif_mapping_sample", type=int, default=1)
    ap.add_argument("--gif_nav_sample", type=int, default=1)
    ap.add_argument("--traj_backend", choices=["auto", "orbslam3", "opencv_vo"], default="auto")
    ap.add_argument("--orb_runner", default="")
    ap.add_argument("--orb_vocab", default="")
    ap.add_argument("--orb_plane_axes", choices=["xy", "xz", "yz"], default="xz")
    ap.add_argument("--seg_backend", choices=["auto", "segformer", "segformer_sam2"], default="auto")
    ap.add_argument("--seg_model", default="nvidia/segformer-b0-finetuned-cityscapes-640-1280")
    ap.add_argument("--depth_backend", choices=["auto", "depth_anything", "none"], default="auto")
    ap.add_argument("--depth_model", default="LiheYoung/depth-anything-small-hf")
    ap.add_argument("--sam2_config", default="")
    ap.add_argument("--sam2_checkpoint", default="")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    camera_traj = output_dir / "camera_traj.csv"
    orb_tum_traj = output_dir / "camera_traj_orbslam3.tum"
    route_traj = output_dir / "traj.csv"
    map_prefix = output_dir / "trav_map"
    map_vis = output_dir / "trav_map_vis.png"
    global_map = output_dir / "global_map.png"
    overlay_video = output_dir / "trav_overlay.mp4"
    progress_dir = output_dir / "map_progress"
    gif_out = output_dir / "mapping_navigation.gif"

    run_cmd(["bash", scripts / "00_extract_frames.sh", args.video, data_dir])

    traj_source = "opencv_vo"
    if args.traj_backend in {"auto", "orbslam3"}:
        ok, info = try_build_orbslam3_traj(args, scripts, data_dir, camera_traj, orb_tum_traj)
        if ok:
            traj_source = "orbslam3"
            print(f"[INFO] trajectory backend: ORB-SLAM3 ({info})", flush=True)
        elif args.traj_backend == "orbslam3":
            raise SystemExit(f"ORB-SLAM3 trajectory build failed: {info}")
        else:
            print(f"[WARN] ORB-SLAM3 failed, falling back to OpenCV VO: {info}", flush=True)

    if traj_source != "orbslam3":
        build_fallback_traj(args, scripts, data_dir, camera_traj)
        print("[INFO] trajectory backend: OpenCV fallback VO", flush=True)

    map_cmd = [
        "python3",
        scripts / "mp.py",
        "--in",
        args.video,
        "--traj_csv",
        camera_traj,
        "--map_out",
        map_prefix,
        "--map_vis_out",
        map_vis,
        "--map_title",
        f"Global map from video [{traj_source}]",
        "--work_w",
        str(args.work_w),
        "--skip",
        str(args.skip),
        "--trav",
        "plus_terrain",
        "--prob_thr",
        "0.35",
        "--remove_dynamic",
        "--dyn_thr",
        "0.25",
        "--dyn_k",
        "11",
        "--seg_backend",
        args.seg_backend,
        "--seg_model",
        args.seg_model,
        "--depth_backend",
        args.depth_backend,
        "--depth_model",
        args.depth_model,
        "--sam2_config",
        args.sam2_config,
        "--sam2_checkpoint",
        args.sam2_checkpoint,
        "--device",
        args.device,
        "--res",
        "0.05",
        "--scale_m",
        "1.0",
        "--cam_h",
        str(args.cam_h),
        "--cam_pitch_deg",
        str(args.cam_pitch_deg),
        "--fov_deg",
        str(args.fov_deg),
        "--use_horizon",
        "--horizon_sky_thr",
        "0.10",
        "--min_votes",
        str(args.map_min_votes),
        "--close_px",
        str(args.map_close_px),
        "--dilate_px",
        str(args.map_dilate_px),
    ]
    if not args.online_hf:
        map_cmd.append("--offline_hf")
    if args.with_gif:
        map_cmd.extend(
            [
                "--progress_dir",
                progress_dir,
                "--progress_stride",
                "1",
            ]
        )
    if args.with_overlay or args.with_gif:
        map_cmd.extend(["--out_video", str(overlay_video)])
    run_cmd(map_cmd)

    run_cmd(
        [
            "python3",
            scripts / "15_plan_route.py",
            "--map_pgm",
            map_prefix.with_suffix(".pgm"),
            "--map_yaml",
            map_prefix.with_suffix(".yaml"),
            "--camera_traj",
            camera_traj,
            "--out",
            route_traj,
            "--vis",
            global_map,
            "--goal_seed",
            str(args.goal_seed),
            "--min_goal_dist",
            str(args.min_goal_dist),
        ]
    )

    if args.with_gif:
        run_cmd(
            [
                "python3",
                scripts / "25_make_mapping_nav_gif.py",
                "--video",
                args.video,
                "--progress_dir",
                progress_dir,
                "--map_pgm",
                map_prefix.with_suffix(".pgm"),
                "--map_yaml",
                map_prefix.with_suffix(".yaml"),
                "--camera_traj",
                camera_traj,
                "--route_traj",
                route_traj,
                "--gif_out",
                gif_out,
                "--gif_fps",
                str(args.gif_fps),
                "--mapping_sample",
                str(args.gif_mapping_sample),
                "--nav_sample",
                str(args.gif_nav_sample),
                "--overlay_video",
                overlay_video,
            ]
        )

    print("[DONE] primary outputs:", flush=True)
    print("  -", route_traj, flush=True)
    print("  -", global_map, flush=True)
    if args.with_gif:
        print("  -", gif_out, flush=True)
    print("[INFO] intermediate outputs:", flush=True)
    print("  -", camera_traj, flush=True)
    if orb_tum_traj.exists():
        print("  -", orb_tum_traj, flush=True)
    print("  -", map_prefix.with_suffix(".pgm"), flush=True)
    print("  -", map_prefix.with_suffix(".yaml"), flush=True)
    print("  -", map_vis, flush=True)


if __name__ == "__main__":
    main()

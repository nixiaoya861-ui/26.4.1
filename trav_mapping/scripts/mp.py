#!/usr/bin/env python3
import argparse
import csv
import math
import os
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import (
    AutoImageProcessor,
    AutoModelForDepthEstimation,
    SegformerForSemanticSegmentation,
    SegformerImageProcessor,
)


@dataclass
class SegformerBackend:
    processor: SegformerImageProcessor
    model: SegformerForSemanticSegmentation
    device: torch.device
    labels: Dict[int, str]
    trav_ids: Sequence[int]
    dyn_ids: Sequence[int]
    sky_ids: Sequence[int]
    name: str = "segformer"


@dataclass
class DepthBackend:
    processor: AutoImageProcessor
    model: AutoModelForDepthEstimation
    device: torch.device
    name: str


@dataclass
class SAM2Refiner:
    generator: object
    min_overlap: float
    min_seed_pixels: int
    name: str = "sam2_auto"


def normalize_id2label(id2label: dict):
    return {int(idx): str(label).lower().strip() for idx, label in id2label.items()}


def ids_for_exact(labels, names):
    names = {name.lower().strip() for name in names}
    return {idx for idx, label in labels.items() if label in names}


def pick_traversable_ids(labels, trav_profile="plus_terrain"):
    if trav_profile == "strict":
        return ids_for_exact(labels, {"road", "sidewalk"})
    if trav_profile == "plus_terrain":
        return ids_for_exact(labels, {"road", "sidewalk", "terrain"})
    raise ValueError("trav_profile must be strict or plus_terrain")


def horizon_from_sky(sky_prob, row_thr=0.15, margin=5):
    row_frac = (sky_prob > 0.3).mean(axis=1)
    ys = np.where(row_frac > row_thr)[0]
    if ys.size == 0:
        return int(sky_prob.shape[0] * 0.35)
    return max(0, min(sky_prob.shape[0], int(ys.max()) + margin))


def load_traj_csv(path):
    rows = []
    with open(path, "r") as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            if len(row) < 4:
                continue
            rows.append((int(float(row[0])), float(row[1]), float(row[2]), float(row[3])))
    rows.sort(key=lambda item: item[0])
    return rows


def keep_bottom_connected(mask_u8, bottom_rows=8):
    binary = (mask_u8 > 0).astype(np.uint8)
    if binary.max() == 0:
        return mask_u8
    nlabels, labels, _, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    touched = np.unique(labels[max(0, labels.shape[0] - bottom_rows):, :])
    keep = np.zeros_like(binary)
    for label in touched:
        if label == 0 or label >= nlabels:
            continue
        keep[labels == label] = 1
    return (keep * 255).astype(np.uint8)


def postprocess_binary_mask(mask_u8):
    mask = (mask_u8 > 0).astype(np.uint8) * 255
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k3, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k5, iterations=2)
    mask = keep_bottom_connected(mask, bottom_rows=10)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k9, iterations=1)
    return mask


def postprocess_prob_to_mask(prob01, prob_thr=0.35):
    return postprocess_binary_mask((prob01 >= prob_thr).astype(np.uint8) * 255)


def resize_keep_aspect(frame, work_w):
    if work_w <= 0 or frame.shape[1] == work_w:
        return frame
    scale = work_w / float(frame.shape[1])
    out_h = max(2, int(round(frame.shape[0] * scale)))
    return cv2.resize(frame, (work_w, out_h), interpolation=cv2.INTER_AREA)


def make_intrinsics(width, height, fov_deg):
    fx = 0.5 * width / math.tan(math.radians(fov_deg) / 2.0)
    fy = fx
    cx = width / 2.0
    cy = height / 2.0
    return fx, fy, cx, cy


def ground_points_from_mask(
    mask_u8,
    fx,
    fy,
    cx,
    cy,
    cam_h,
    pitch_deg,
    min_forward_m,
    max_forward_m,
    max_lateral_m,
    point_stride,
):
    ys, xs = np.where(mask_u8 > 0)
    if ys.size == 0:
        return np.empty((0,), dtype=np.float32), np.empty((0,), dtype=np.float32)

    step = max(1, int(point_stride))
    ys = ys[::step].astype(np.float32)
    xs = xs[::step].astype(np.float32)

    xn = (xs - cx) / max(fx, 1e-6)
    yn = (ys - cy) / max(fy, 1e-6)

    pitch = math.radians(pitch_deg)
    cos_p = math.cos(pitch)
    sin_p = math.sin(pitch)

    side = xn
    forward = cos_p - yn * sin_p
    up = -sin_p - yn * cos_p

    valid = up < -1e-5
    if not np.any(valid):
        return np.empty((0,), dtype=np.float32), np.empty((0,), dtype=np.float32)

    lam = cam_h / (-up[valid])
    x_local = side[valid] * lam
    z_local = forward[valid] * lam

    keep = (
        (z_local >= min_forward_m)
        & (z_local <= max_forward_m)
        & (np.abs(x_local) <= max_lateral_m)
    )
    return x_local[keep].astype(np.float32), z_local[keep].astype(np.float32)


def relative_depth_to_forward_map(depth_map, min_forward_m, max_forward_m, invert_mode):
    valid = np.isfinite(depth_map)
    if not np.any(valid):
        return None
    values = depth_map[valid]
    lo, hi = np.percentile(values, [5.0, 95.0])
    if hi - lo < 1e-6:
        norm = np.zeros_like(depth_map, dtype=np.float32)
    else:
        norm = np.clip((depth_map - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)

    h = norm.shape[0]
    top_mean = float(np.nanmean(norm[: max(1, h // 4), :]))
    bottom_mean = float(np.nanmean(norm[int(h * 0.75) :, :]))
    invert = invert_mode == "true" or (invert_mode == "auto" and bottom_mean > top_mean)
    if invert:
        norm = 1.0 - norm
    return min_forward_m + norm * (max_forward_m - min_forward_m)


def depth_points_from_mask(
    mask_u8,
    forward_map,
    fx,
    fy,
    cx,
    cy,
    min_forward_m,
    max_forward_m,
    max_lateral_m,
    point_stride,
    crop_top_px=0,
):
    ys, xs = np.where(mask_u8 > 0)
    if ys.size == 0 or forward_map is None:
        return np.empty((0,), dtype=np.float32), np.empty((0,), dtype=np.float32)
    if crop_top_px > 0:
        keep = ys >= int(crop_top_px)
        ys = ys[keep]
        xs = xs[keep]
    if ys.size == 0:
        return np.empty((0,), dtype=np.float32), np.empty((0,), dtype=np.float32)

    step = max(1, int(point_stride))
    ys = ys[::step]
    xs = xs[::step]
    z_local = forward_map[ys, xs].astype(np.float32)
    x_local = ((xs.astype(np.float32) - cx) / max(fx, 1e-6)) * z_local

    keep = (
        np.isfinite(z_local)
        & (z_local >= min_forward_m)
        & (z_local <= max_forward_m)
        & (np.abs(x_local) <= max_lateral_m)
    )
    return x_local[keep], z_local[keep]


def render_overlay(frame, mask_u8, frame_idx, overlay_label):
    green = np.zeros_like(frame)
    green[..., 1] = 255
    blended = (frame * 0.65 + green * 0.35).astype(np.uint8)
    vis = np.where(mask_u8[:, :, None] > 0, blended, frame)
    edges = cv2.Canny(mask_u8, 40, 120)
    vis[edges > 0] = (0, 255, 255)
    cv2.putText(
        vis,
        f"{overlay_label} frame={frame_idx}",
        (10, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return vis


def estimate_map_bounds(poses, max_forward_m, max_lateral_m, margin_m):
    if not poses:
        pad = max_forward_m + max_lateral_m + margin_m
        return -pad, pad, -pad, pad
    xs = [pose[1] for pose in poses]
    ys = [pose[2] for pose in poses]
    pad = math.hypot(max_forward_m, max_lateral_m) + margin_m
    return min(xs) - pad, max(xs) + pad, min(ys) - pad, max(ys) + pad


class MapBuilder:
    def __init__(self, res, min_x, max_x, min_y, max_y):
        self.res = float(res)
        self.min_x = float(min_x)
        self.max_x = float(max_x)
        self.min_y = float(min_y)
        self.max_y = float(max_y)
        self.width = max(8, int(math.ceil((self.max_x - self.min_x) / self.res)) + 1)
        self.height = max(8, int(math.ceil((self.max_y - self.min_y) / self.res)) + 1)
        self.free_votes = np.zeros((self.height, self.width), dtype=np.float32)

    def world_to_grid(self, x, y):
        gx = int(round((x - self.min_x) / self.res))
        gy = self.height - 1 - int(round((y - self.min_y) / self.res))
        return gx, gy

    def add_points(self, wx, wy, weight=1.0):
        if wx.size == 0:
            return
        gx = np.rint((wx - self.min_x) / self.res).astype(np.int32)
        gy = self.height - 1 - np.rint((wy - self.min_y) / self.res).astype(np.int32)
        valid = (gx >= 0) & (gx < self.width) & (gy >= 0) & (gy < self.height)
        if not np.any(valid):
            return
        np.add.at(self.free_votes, (gy[valid], gx[valid]), float(weight))

    def finalize_mask(self, min_votes, close_px, dilate_px):
        free = self.free_votes >= float(min_votes)
        free_u8 = (free.astype(np.uint8) * 255)
        if close_px > 1:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_px, close_px))
            free_u8 = cv2.morphologyEx(free_u8, cv2.MORPH_CLOSE, k, iterations=1)
        if dilate_px > 0:
            k = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE,
                (dilate_px * 2 + 1, dilate_px * 2 + 1),
            )
            free_u8 = cv2.dilate(free_u8, k, iterations=1)
        return free_u8 > 0

    def save(self, prefix, free_mask):
        prefix = Path(prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        pgm_path = prefix.with_suffix(".pgm")
        yaml_path = prefix.with_suffix(".yaml")
        grid = np.full((self.height, self.width), 127, dtype=np.uint8)
        grid[free_mask] = 254
        cv2.imwrite(str(pgm_path), grid)
        yaml_path.write_text(
            "\n".join(
                [
                    f"image: {pgm_path.name}",
                    "mode: trinary",
                    f"resolution: {self.res}",
                    f"origin: [{self.min_x:.3f}, {self.min_y:.3f}, 0.0]",
                    "negate: 0",
                    "occupied_thresh: 0.65",
                    "free_thresh: 0.196",
                ]
            )
            + "\n"
        )
        print(f"[MAP] saved: {pgm_path} {yaml_path}")
        return grid


def build_map_image(map_builder, free_mask, camera_traj, title):
    img = np.full((map_builder.height, map_builder.width, 3), 28, dtype=np.uint8)
    img[free_mask] = (228, 236, 242)

    trail = [map_builder.world_to_grid(x, y) for _, x, y, _ in camera_traj]
    for a, b in zip(trail, trail[1:]):
        cv2.line(img, a, b, (255, 140, 40), 2, cv2.LINE_AA)

    if trail:
        cv2.circle(img, trail[0], 5, (60, 200, 90), -1)
        cv2.putText(
            img,
            "start",
            (trail[0][0] + 8, trail[0][1] - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (60, 200, 90),
            1,
            cv2.LINE_AA,
        )
        cv2.circle(img, trail[-1], 5, (50, 120, 230), -1)
        cv2.putText(
            img,
            "camera end",
            (trail[-1][0] + 8, trail[-1][1] - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (50, 120, 230),
            1,
            cv2.LINE_AA,
        )

    cv2.putText(
        img,
        title,
        (12, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (245, 245, 245),
        2,
        cv2.LINE_AA,
    )
    return img


def render_map_image(map_builder, free_mask, camera_traj, out_path, title):
    img = build_map_image(map_builder, free_mask, camera_traj, title)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img)
    print(f"[MAP] vis: {out_path}")


def save_progress_map_image(map_builder, free_mask, camera_traj, out_path, title):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img = build_map_image(map_builder, free_mask, camera_traj, title)
    cv2.imwrite(str(out_path), img)


def resolve_device(name):
    if name == "cuda":
        return torch.device("cuda")
    if name == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_segformer_backend(args):
    device = resolve_device(args.device)
    print(f"[INFO] loading segmentation model: {args.seg_model}")
    processor = SegformerImageProcessor.from_pretrained(args.seg_model, local_files_only=args.offline_hf)
    model = SegformerForSemanticSegmentation.from_pretrained(
        args.seg_model,
        local_files_only=args.offline_hf,
        use_safetensors=False,
    )
    model.eval()
    model.to(device)
    labels = normalize_id2label(model.config.id2label)
    trav_ids = sorted(pick_traversable_ids(labels, args.trav))
    if not trav_ids:
        raise SystemExit("No traversable ids found in segmentation labels")
    dyn_ids = sorted(
        ids_for_exact(
            labels,
            {"person", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle"},
        )
    )
    sky_ids = sorted(ids_for_exact(labels, {"sky"}))
    print("[INFO] traversable labels:", [labels[idx] for idx in trav_ids])
    return SegformerBackend(
        processor=processor,
        model=model,
        device=device,
        labels=labels,
        trav_ids=trav_ids,
        dyn_ids=dyn_ids,
        sky_ids=sky_ids,
    )


def maybe_build_sam2_refiner(args):
    if args.seg_backend not in {"auto", "segformer_sam2"}:
        return None
    if not args.sam2_checkpoint or not args.sam2_config:
        return None
    try:
        from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
        from sam2.build_sam import build_sam2
    except Exception as exc:
        if args.seg_backend == "segformer_sam2":
            raise RuntimeError(f"SAM2 backend requested but import failed: {exc}") from exc
        warnings.warn(f"SAM2 unavailable, continuing with SegFormer only: {exc}")
        return None

    device = resolve_device(args.device)
    print(f"[INFO] loading SAM2 refiner: {args.sam2_checkpoint}")
    model = build_sam2(args.sam2_config, args.sam2_checkpoint, device=device, apply_postprocessing=False)
    generator = SAM2AutomaticMaskGenerator(
        model,
        points_per_side=args.sam2_points_per_side,
        pred_iou_thresh=args.sam2_pred_iou_thresh,
        stability_score_thresh=args.sam2_stability_thresh,
        min_mask_region_area=args.sam2_min_region_area,
    )
    return SAM2Refiner(
        generator=generator,
        min_overlap=args.sam2_min_overlap,
        min_seed_pixels=args.sam2_min_seed_pixels,
    )


def build_depth_backend(args):
    if args.depth_backend == "none":
        return None
    try:
        device = resolve_device(args.device)
        print(f"[INFO] loading depth model: {args.depth_model}")
        processor = AutoImageProcessor.from_pretrained(args.depth_model, local_files_only=args.offline_hf)
        model = AutoModelForDepthEstimation.from_pretrained(args.depth_model, local_files_only=args.offline_hf)
        model.eval()
        model.to(device)
        return DepthBackend(processor=processor, model=model, device=device, name=args.depth_model)
    except Exception as exc:
        if args.depth_backend == "depth_anything":
            raise RuntimeError(f"Depth backend requested but unavailable: {exc}") from exc
        warnings.warn(f"Depth backend unavailable, falling back to geometry projection: {exc}")
        return None


def compute_segformer_mask(frame, backend, args, prev_prob, dyn_kernel):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    inputs = backend.processor(images=Image.fromarray(rgb), return_tensors="pt")
    inputs = {key: value.to(backend.device) for key, value in inputs.items()}
    logits = backend.model(**inputs).logits
    up = torch.nn.functional.interpolate(
        logits,
        size=frame.shape[:2],
        mode="bilinear",
        align_corners=False,
    )[0]
    prob = torch.softmax(up, dim=0).cpu().numpy()

    trav_prob = prob[backend.trav_ids, :, :].sum(axis=0)
    if args.remove_dynamic and backend.dyn_ids:
        dyn_prob = prob[backend.dyn_ids, :, :].sum(axis=0)
        dyn_mask = (dyn_prob > args.dyn_thr).astype(np.uint8) * 255
        dyn_mask = cv2.dilate(dyn_mask, dyn_kernel, iterations=1)
        trav_prob = np.clip(trav_prob - 1.2 * dyn_prob, 0.0, 1.0)
        trav_prob[dyn_mask > 0] = 0.0

    if args.use_horizon and backend.sky_ids:
        sky_prob = prob[backend.sky_ids, :, :].sum(axis=0)
        crop_top_px = horizon_from_sky(sky_prob, args.horizon_sky_thr, margin=5)
    else:
        crop_top_px = int(frame.shape[0] * 0.38)
    trav_prob[:crop_top_px, :] = 0.0

    smoothed = trav_prob if prev_prob is None else (1.0 - args.ema) * prev_prob + args.ema * trav_prob
    mask = postprocess_prob_to_mask(smoothed, prob_thr=args.prob_thr)
    return mask, smoothed, crop_top_px, rgb


def refine_mask_with_sam2(frame_rgb, coarse_mask_u8, refiner):
    masks = refiner.generator.generate(frame_rgb)
    if not masks:
        return coarse_mask_u8
    coarse = coarse_mask_u8 > 0
    refined = np.zeros_like(coarse, dtype=np.uint8)
    for item in masks:
        seg = np.asarray(item.get("segmentation"), dtype=bool)
        if seg.size == 0:
            continue
        overlap = int(np.logical_and(seg, coarse).sum())
        if overlap < refiner.min_seed_pixels:
            seg_pixels = int(seg.sum())
            if seg_pixels == 0 or overlap / float(seg_pixels) < refiner.min_overlap:
                continue
        refined[seg] = 255
    if refined.max() == 0:
        return coarse_mask_u8
    return postprocess_binary_mask(cv2.bitwise_or(coarse_mask_u8, refined))


def infer_depth_forward_map(frame, backend, args):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    inputs = backend.processor(images=Image.fromarray(rgb), return_tensors="pt")
    inputs = {key: value.to(backend.device) for key, value in inputs.items()}
    outputs = backend.model(**inputs)
    pred = getattr(outputs, "predicted_depth", None)
    if pred is None:
        raise RuntimeError("Depth model output does not contain predicted_depth")
    if pred.ndim == 2:
        pred = pred[None, None, :, :]
    elif pred.ndim == 3:
        pred = pred[:, None, :, :]
    up = torch.nn.functional.interpolate(
        pred,
        size=frame.shape[:2],
        mode="bicubic",
        align_corners=False,
    )
    depth_map = up.squeeze().detach().cpu().numpy().astype(np.float32)
    return relative_depth_to_forward_map(
        depth_map,
        min_forward_m=args.min_forward_m,
        max_forward_m=args.max_forward_m,
        invert_mode=args.depth_invert,
    )


def main():
    ap = argparse.ArgumentParser(description="Build a traversable map from moving monocular video")
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--traj_csv", required=True, help="camera trajectory csv: frame,x,y,yaw")
    ap.add_argument("--map_out", default="./trav_map", help="output prefix without extension")
    ap.add_argument("--map_vis_out", default="", help="optional png visualization")
    ap.add_argument("--out_video", default="", help="optional overlay video")
    ap.add_argument("--map_title", default="Global traversability map from video")
    ap.add_argument("--progress_dir", default="", help="optional directory for map-growth snapshots")
    ap.add_argument("--progress_stride", type=int, default=1, help="save every N processed mapping updates")
    ap.add_argument("--progress_min_votes", type=float, default=1.0, help="min votes used when rendering intermediate map snapshots")

    ap.add_argument("--work_w", type=int, default=448)
    ap.add_argument("--skip", type=int, default=2)
    ap.add_argument("--ema", type=float, default=0.50)

    ap.add_argument("--trav", choices=["strict", "plus_terrain"], default="plus_terrain")
    ap.add_argument("--prob_thr", type=float, default=0.35)
    ap.add_argument("--use_horizon", action="store_true")
    ap.add_argument("--horizon_sky_thr", type=float, default=0.15)

    ap.add_argument("--remove_dynamic", action="store_true")
    ap.add_argument("--dyn_thr", type=float, default=0.25)
    ap.add_argument("--dyn_k", type=int, default=11)

    ap.add_argument("--seg_backend", choices=["auto", "segformer", "segformer_sam2"], default="auto")
    ap.add_argument("--seg_model", default="nvidia/segformer-b0-finetuned-cityscapes-640-1280")
    ap.add_argument("--sam2_config", default="")
    ap.add_argument("--sam2_checkpoint", default="")
    ap.add_argument("--sam2_points_per_side", type=int, default=32)
    ap.add_argument("--sam2_pred_iou_thresh", type=float, default=0.7)
    ap.add_argument("--sam2_stability_thresh", type=float, default=0.92)
    ap.add_argument("--sam2_min_region_area", type=int, default=256)
    ap.add_argument("--sam2_min_overlap", type=float, default=0.35)
    ap.add_argument("--sam2_min_seed_pixels", type=int, default=128)

    ap.add_argument("--depth_backend", choices=["auto", "depth_anything", "none"], default="auto")
    ap.add_argument("--depth_model", default="LiheYoung/depth-anything-small-hf")
    ap.add_argument("--depth_invert", choices=["auto", "true", "false"], default="auto")

    ap.add_argument("--res", type=float, default=0.05, help="map resolution in meters per pixel")
    ap.add_argument("--scale_m", type=float, default=1.0, help="extra scale on input trajectory")
    ap.add_argument("--cam_h", type=float, default=1.0)
    ap.add_argument("--cam_pitch_deg", type=float, default=12.0)
    ap.add_argument("--fov_deg", type=float, default=90.0)
    ap.add_argument("--min_forward_m", type=float, default=0.8)
    ap.add_argument("--max_forward_m", type=float, default=9.5)
    ap.add_argument("--max_lateral_m", type=float, default=4.5)
    ap.add_argument("--point_stride", type=int, default=2)
    ap.add_argument("--min_votes", type=float, default=2.0)
    ap.add_argument("--close_px", type=int, default=3)
    ap.add_argument("--dilate_px", type=int, default=0)
    ap.add_argument("--margin_m", type=float, default=2.0)
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")

    ap.add_argument("--offline_hf", action="store_true")
    args = ap.parse_args()

    if args.offline_hf:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    traj = load_traj_csv(args.traj_csv)
    if not traj:
        raise SystemExit("Empty camera trajectory csv")

    scaled_traj = [(frame, args.scale_m * x, args.scale_m * y, yaw) for frame, x, y, yaw in traj]
    pose_by_frame = {frame: (x, y, yaw) for frame, x, y, yaw in scaled_traj}
    min_x, max_x, min_y, max_y = estimate_map_bounds(
        scaled_traj,
        args.max_forward_m,
        args.max_lateral_m,
        args.margin_m,
    )
    map_builder = MapBuilder(args.res, min_x, max_x, min_y, max_y)

    seg_backend = build_segformer_backend(args)
    sam2_refiner = maybe_build_sam2_refiner(args)
    depth_backend = build_depth_backend(args)
    overlay_label = f"{seg_backend.name}+{depth_backend.name if depth_backend else 'geom'}"
    if sam2_refiner is not None:
        overlay_label = f"{overlay_label}+{sam2_refiner.name}"
    print(f"[INFO] active backends: seg={seg_backend.name} depth={depth_backend.name if depth_backend else 'geometry'} sam2={'on' if sam2_refiner else 'off'}")

    cap = cv2.VideoCapture(args.inp)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {args.inp}")

    writer = None
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    prev_prob = None
    last_mask = None
    last_forward_map = None
    last_crop_top_px = 0
    intrinsics = None
    idx = 0
    processed = 0
    progress_updates = 0
    t0 = time.time()
    dyn_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (max(3, args.dyn_k | 1), max(3, args.dyn_k | 1)),
    )

    with torch.no_grad():
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            work = resize_keep_aspect(frame, args.work_w)
            if intrinsics is None:
                height, width = work.shape[:2]
                intrinsics = make_intrinsics(width, height, args.fov_deg)
                if args.out_video:
                    Path(args.out_video).parent.mkdir(parents=True, exist_ok=True)
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(args.out_video, fourcc, fps, (width, height))
                    if not writer.isOpened():
                        raise SystemExit(f"Failed to open overlay writer: {args.out_video}")

            should_process = (idx % max(1, args.skip) == 0) or last_mask is None
            if should_process:
                last_mask, prev_prob, last_crop_top_px, rgb = compute_segformer_mask(
                    work,
                    seg_backend,
                    args,
                    prev_prob,
                    dyn_kernel,
                )
                if sam2_refiner is not None:
                    last_mask = refine_mask_with_sam2(rgb, last_mask, sam2_refiner)
                if depth_backend is not None:
                    last_forward_map = infer_depth_forward_map(work, depth_backend, args)
                processed += 1

            if idx in pose_by_frame and last_mask is not None:
                fx, fy, cx, cy = intrinsics
                if depth_backend is not None and last_forward_map is not None:
                    x_local, z_local = depth_points_from_mask(
                        last_mask,
                        forward_map=last_forward_map,
                        fx=fx,
                        fy=fy,
                        cx=cx,
                        cy=cy,
                        min_forward_m=args.min_forward_m,
                        max_forward_m=args.max_forward_m,
                        max_lateral_m=args.max_lateral_m,
                        point_stride=args.point_stride,
                        crop_top_px=last_crop_top_px,
                    )
                else:
                    x_local, z_local = ground_points_from_mask(
                        last_mask,
                        fx=fx,
                        fy=fy,
                        cx=cx,
                        cy=cy,
                        cam_h=args.cam_h,
                        pitch_deg=args.cam_pitch_deg,
                        min_forward_m=args.min_forward_m,
                        max_forward_m=args.max_forward_m,
                        max_lateral_m=args.max_lateral_m,
                        point_stride=args.point_stride,
                    )
                if x_local.size > 0:
                    pose_x, pose_y, pose_yaw = pose_by_frame[idx]
                    cos_yaw = math.cos(pose_yaw)
                    sin_yaw = math.sin(pose_yaw)
                    wx = pose_x + cos_yaw * x_local - sin_yaw * z_local
                    wy = pose_y + sin_yaw * x_local + cos_yaw * z_local
                    map_builder.add_points(wx, wy, weight=1.0)
                    progress_updates += 1
                    if args.progress_dir and progress_updates % max(1, args.progress_stride) == 0:
                        partial_free_mask = map_builder.finalize_mask(
                            min_votes=args.progress_min_votes,
                            close_px=args.close_px,
                            dilate_px=args.dilate_px,
                        )
                        partial_traj = [row for row in scaled_traj if row[0] <= idx]
                        save_progress_map_image(
                            map_builder,
                            partial_free_mask,
                            partial_traj,
                            Path(args.progress_dir) / f"{idx:06d}.png",
                            f"{args.map_title} [progress]",
                        )

            if writer is not None and last_mask is not None:
                writer.write(render_overlay(work, last_mask, idx, overlay_label))

            idx += 1

    cap.release()
    if writer is not None:
        writer.release()

    free_mask = map_builder.finalize_mask(
        min_votes=args.min_votes,
        close_px=args.close_px,
        dilate_px=args.dilate_px,
    )
    map_builder.save(args.map_out, free_mask)
    if args.map_vis_out:
        render_map_image(
            map_builder,
            free_mask,
            scaled_traj,
            args.map_vis_out,
            f"{args.map_title} [{overlay_label}]",
        )

    print(
        f"[DONE] frames={idx} processed={processed} map={args.map_out} "
        f"time={time.time() - t0:.2f}s"
    )


if __name__ == "__main__":
    main()

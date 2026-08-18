#!/usr/bin/env python3
"""
Stage 1 - MediaPipe pose landmarks.

Runs Google's official `mediapipe` Tasks PoseLandmarker on a single photo and writes
out/<subject>/01_landmarks.json plus 01_mask.png.

WHY PYTHON AND NOT NODE: @mediapipe/tasks-vision cannot run in plain Node.js. PoseLandmarker
extends VisionTaskRunner, which pushes every input image through bindTextureToStream() ->
canvas.getContext('webgl2') -> gl.texImage2D(). There is no CPU pixel-upload path for vision
tasks, and delegate:'CPU' does not help because the graph still requires the wasm kGpuService.
Two MediaPipe maintainers have confirmed Node is unsupported. In the production web app this
runs in the browser, which is the library's native home.

Usage:
    python pose_landmarks.py --image data/photos/subject01.jpg --subject subject01
    python pose_landmarks.py --smoke --image data/photos/default.jpg
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_full/float16/1/pose_landmarker_full.task"
)
MODEL_PATH = ROOT / "models" / "pose_landmarker_full.task"

# The 33 BlazePose landmarks, in index order. There is deliberately no chest, sternum, neck,
# waist, navel or spine landmark - those must be synthesised, which is what `derived` below does.
LANDMARK_NAMES = [
    "nose", "left_eye_inner", "left_eye", "left_eye_outer", "right_eye_inner", "right_eye",
    "right_eye_outer", "left_ear", "right_ear", "mouth_left", "mouth_right",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    "left_pinky", "right_pinky", "left_index", "right_index", "left_thumb", "right_thumb",
    "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle",
    "left_heel", "right_heel", "left_foot_index", "right_foot_index",
]

L_SHOULDER, R_SHOULDER, L_HIP, R_HIP = 11, 12, 23, 24
L_ELBOW, R_ELBOW = 13, 14
NOSE = 0

# Scan-height search bands, as a fraction t along shoulder-mid -> hip-mid (t=0 shoulder, t=1 hip).
# These are HEURISTIC SEARCH RANGES, not anthropometric definitions. Stage 4 picks the actual
# height inside the band by extremising the hull perimeter.
CHEST_BAND = (0.10, 0.35)
WAIST_BAND = (0.55, 0.90)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_model() -> Path:
    if MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 1_000_000:
        return MODEL_PATH
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"[stage1] downloading pose model -> {MODEL_PATH}", file=sys.stderr)
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print(f"[stage1] model ready ({MODEL_PATH.stat().st_size} bytes)", file=sys.stderr)
    return MODEL_PATH


def flag(code: str, severity: str, message: str) -> dict[str, str]:
    return {"code": code, "severity": severity, "message": message}


def derive_bands(lms: list[Any], w: int, h: int) -> tuple[dict[str, Any], list[dict[str, str]]]:
    """Synthesise torso geometry and the chest/waist search bands from the 33 landmarks."""
    flags: list[dict[str, str]] = []

    def px(i: int) -> tuple[float, float]:
        return lms[i].x * w, lms[i].y * h

    ls, rs = px(L_SHOULDER), px(R_SHOULDER)
    lh, rh = px(L_HIP), px(R_HIP)

    sh_mid = ((ls[0] + rs[0]) / 2, (ls[1] + rs[1]) / 2)
    hip_mid = ((lh[0] + rh[0]) / 2, (lh[1] + rh[1]) / 2)
    sh_w = math.dist(ls, rs)
    hip_w = math.dist(lh, rh)
    span = math.dist(sh_mid, hip_mid)

    def band(t_lo: float, t_hi: float) -> dict[str, Any]:
        return {
            "t_lo": t_lo,
            "t_hi": t_hi,
            "row_lo_px": round(sh_mid[1] + t_lo * (hip_mid[1] - sh_mid[1])),
            "row_hi_px": round(sh_mid[1] + t_hi * (hip_mid[1] - sh_mid[1])),
        }

    # FM-13: low torso landmark visibility drifts the scan-height anchors by a few cm while the
    # output still looks fine.
    for idx in (L_SHOULDER, R_SHOULDER, L_HIP, R_HIP):
        vis = getattr(lms[idx], "visibility", 1.0)
        if vis < 0.7:
            flags.append(flag("FM-13", "major",
                              f"{LANDMARK_NAMES[idx]} visibility {vis:.2f} < 0.70 - scan heights unreliable"))

    # FM-20: photo must be full-body or the stature proxies become meaningless.
    ys = [lm.y for lm in lms]
    if min(ys) < 0.02:
        flags.append(flag("FM-20", "major", "subject touches the top of frame - head may be cropped"))
    if max(ys) > 0.98:
        flags.append(flag("FM-20", "major", "subject touches the bottom of frame - feet may be cropped"))

    # FM-15: arms adducted against the torso merge into both the mesh silhouette and the depth row,
    # inflating chest width by ~10 cm. Protocol asks for 20-30 degrees of abduction.
    for sh_i, el_i, side in ((L_SHOULDER, L_ELBOW, "left"), (R_SHOULDER, R_ELBOW, "right")):
        sx, sy = px(sh_i)
        ex, ey = px(el_i)
        dy = abs(ey - sy)
        angle = math.degrees(math.atan2(abs(ex - sx), dy)) if dy > 1e-6 else 90.0
        if angle < 10.0:
            flags.append(flag("FM-15", "major",
                              f"{side} upper arm only {angle:.0f} deg from vertical - arm likely "
                              f"touching torso; chest width will be inflated"))

    derived = {
        "shoulder_mid_px": [sh_mid[0], sh_mid[1]],
        "hip_mid_px": [hip_mid[0], hip_mid[1]],
        "shoulder_width_px": sh_w,
        "hip_width_px": hip_w,
        "torso_span_px": span,
        "chest_band": band(*CHEST_BAND),
        "waist_band": band(*WAIST_BAND),
        "basis": (
            "t is a fraction along shoulder-mid -> hip-mid in image space. These are heuristic "
            "SEARCH BANDS, not ISO 8559-1 definitions; stage 4 extremises hull perimeter inside them."
        ),
    }
    return derived, flags


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 1 - MediaPipe pose landmarks")
    ap.add_argument("--image", type=Path, help="photo to analyse; defaults to whatever this subject was last run on")
    ap.add_argument("--subject", default="default")
    ap.add_argument("--smoke", action="store_true", help="print a report and exit; write no artifact")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out_dir = ROOT / "out" / args.subject
    out_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = out_dir / "01_landmarks.json"

    # Resolve the image: explicit --image, else the one recorded by a previous run of this subject.
    if args.image:
        image_path: Path = args.image if args.image.is_absolute() else ROOT / args.image
    elif artifact_path.exists():
        try:
            image_path = ROOT / json.loads(artifact_path.read_text())["image"]["path"]
        except (json.JSONDecodeError, KeyError):
            print("FAILED: need --image (no usable path in the existing artifact)", file=sys.stderr)
            return 1
    else:
        print(f"FAILED: need --image (no existing artifact for subject '{args.subject}')", file=sys.stderr)
        return 1

    if not image_path.exists():
        print(f"FAILED: image not found: {image_path}", file=sys.stderr)
        return 1

    if artifact_path.exists() and not args.force and not args.smoke:
        try:
            if json.loads(artifact_path.read_text()).get("ok"):
                print(f"[stage1] skip (exists): {artifact_path}  — use --force to redo")
                return 0
        except json.JSONDecodeError:
            pass

    import numpy as np
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    model = ensure_model()

    options = mp_vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model)),
        running_mode=mp_vision.RunningMode.IMAGE,
        num_poses=2,  # detect 2 so we can FAIL LOUDLY on a bystander rather than silently pick one
        output_segmentation_masks=True,
    )

    t0 = time.perf_counter()
    detector = mp_vision.PoseLandmarker.create_from_options(options)
    mp_image = mp.Image.create_from_file(str(image_path))
    t1 = time.perf_counter()
    result = detector.detect(mp_image)
    infer_ms = (time.perf_counter() - t1) * 1000.0

    width, height = mp_image.width, mp_image.height
    n_poses = len(result.pose_landmarks)
    flags: list[dict[str, str]] = []

    if n_poses == 0:
        print("FAILED: no pose detected", file=sys.stderr)
        if not args.smoke:
            artifact_path.write_text(json.dumps({
                "schema": "landmarks/v1", "stage": "01-landmarks",
                "created_at": datetime.now(timezone.utc).isoformat(),
                "ok": False, "error": "no pose detected",
                "flags": [flag("FM-03", "fatal", "no pose detected in image")],
            }, indent=2) + "\n")
        return 1

    # FM-12: more than one person means we might silently measure a reflection or a bystander.
    if n_poses > 1:
        flags.append(flag("FM-12", "fatal",
                          f"{n_poses} people detected - cannot tell which is the subject"))

    lms = result.pose_landmarks[0]
    world = result.pose_world_landmarks[0] if result.pose_world_landmarks else []
    derived, band_flags = derive_bands(lms, width, height)
    flags.extend(band_flags)

    mask_info = None
    if result.segmentation_masks:
        from PIL import Image
        # numpy_view() comes back as (H, W, 1); PIL needs a plain 2-D array for mode "L".
        arr = np.squeeze(np.asarray(result.segmentation_masks[0].numpy_view()))
        img = Image.fromarray((np.clip(arr, 0.0, 1.0) * 255).astype("uint8"), mode="L")
        mask_path = out_dir / "01_mask.png"
        img.save(mask_path)
        mask_info = {"path": str(mask_path.relative_to(ROOT)), "width": img.width, "height": img.height}

    artifact = {
        "schema": "landmarks/v1",
        "stage": "01-landmarks",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "ok": not any(f["severity"] == "fatal" for f in flags),
        "error": None,
        "runtime": {
            "engine": "python-mediapipe",
            "mediapipe_version": getattr(mp, "__version__", "unknown"),
            "model": model.name,
            "inference_ms": round(infer_ms, 1),
        },
        "image": {
            "path": str(image_path.relative_to(ROOT)) if image_path.is_relative_to(ROOT) else str(image_path),
            "width": width, "height": height, "sha256": sha256_file(image_path),
        },
        "num_poses": n_poses,
        "landmarks_normalized": [
            {"i": i, "name": LANDMARK_NAMES[i], "x": lm.x, "y": lm.y, "z": lm.z,
             "visibility": getattr(lm, "visibility", 1.0)}
            for i, lm in enumerate(lms)
        ],
        # Recorded for reference ONLY. Never consumed by the metric code path (FM-06): Google
        # documents these as "meters, hip-midpoint origin" while the TF.js port of the SAME model
        # documents them as "meters in a 1m x 1m x 1m space". Contradictory => absolute scale unusable.
        "world_landmarks_meters_UNUSED": [
            {"i": i, "x": lm.x, "y": lm.y, "z": lm.z, "visibility": getattr(lm, "visibility", 1.0)}
            for i, lm in enumerate(world)
        ],
        "derived": derived,
        "segmentation_mask": mask_info,
        "flags": flags,
    }

    print(f"device        : cpu (mediapipe tasks)")
    print(f"mediapipe     : {artifact['runtime']['mediapipe_version']}")
    print(f"image         : {width}x{height}")
    print(f"poses found   : {n_poses}")
    print(f"inference     : {infer_ms:.1f} ms")
    print(f"shoulder w    : {derived['shoulder_width_px']:.1f} px")
    print(f"hip w         : {derived['hip_width_px']:.1f} px")
    print(f"torso span    : {derived['torso_span_px']:.1f} px")
    print(f"chest rows    : {derived['chest_band']['row_lo_px']}..{derived['chest_band']['row_hi_px']}")
    print(f"waist rows    : {derived['waist_band']['row_lo_px']}..{derived['waist_band']['row_hi_px']}")
    print(f"mask          : {'yes' if mask_info else 'no'}")
    for f in flags:
        print(f"  [{f['code']}] {f['severity'].upper()}: {f['message']}")

    if args.smoke:
        ok = not any(f["severity"] == "fatal" for f in flags)
        print("SUCCESS" if ok else "FAILED")
        return 0 if ok else 1

    artifact_path.write_text(json.dumps(artifact, indent=2) + "\n")
    print(f"wrote         : {artifact_path}")
    if not artifact["ok"]:
        print("FAILED (fatal flag)")
        return 1
    print("SUCCESS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

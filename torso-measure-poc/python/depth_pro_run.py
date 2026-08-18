#!/usr/bin/env python3
"""
Stage 3 - Apple Depth Pro, run locally on Apple Silicon via PyTorch's MPS backend.

DELIVERABLE #1: `--smoke` loads the model, runs one image, and reports whether it worked and how
long inference took.

Full mode additionally writes out/<subject>/03_depth.json + 03_depth.npy, sampling the chest and
waist row bands that stage 1 identified.

THE FOCAL-LENGTH ASYMMETRY (this drives the whole design):
    Depth Pro computes  D_m = f_px / (w * C),  where C is the network's canonical inverse depth,
    predicted independently of the focal head. Unprojecting with that SAME f_px:

        X = Z * (u - cx) / f_px = (u - cx) / (w * C)     <- f_px CANCELS EXACTLY
        Z =                        f_px / (w * C)        <- f_px SCALES LINEARLY

    So lateral WIDTH from Depth Pro is provably immune to focal-length error - which matters,
    because focal error is Depth Pro's dominant failure mode (its own Table 3: only 64.6-84.2% of
    images land within 25% relative focal error). Front-back DEPTH inherits that error in full.
    cx/cy also cancel in any extent taken at a single Z, which retires the undocumented
    principal-point assumption for widths.

    Load-bearing consequence (FM-19): ALWAYS unproject with the exact f_px that infer() returned.
    Substituting an EXIF value afterwards breaks the cancellation and makes widths focal-dependent.

Usage:
    python depth_pro_run.py --smoke --image data/photos/default.jpg
    python depth_pro_run.py --image data/photos/subject01.jpg --subject subject01
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CHECKPOINT = ROOT / "vendor" / "ml-depth-pro" / "checkpoints" / "depth_pro.pt"

# Sample this many evenly-spaced rows across each of the chest and waist bands, so stage 4 can
# pick the row matching whatever scan height it settles on from the mesh.
ROWS_PER_BAND = 9
# Store every Nth column of the raw unprojected arrays for auditability. The full-resolution map
# is preserved losslessly in the .npy alongside.
COL_STRIDE = 8


def flag(code: str, severity: str, message: str) -> dict[str, str]:
    return {"code": code, "severity": severity, "message": message}


def build_config(checkpoint: Path):
    """
    Start from the library's own default config and override only the checkpoint path.

    DEFAULT_MONODEPTH_CONFIG_DICT.checkpoint_uri is the CWD-relative string
    "./checkpoints/depth_pro.pt", so without this the script only works when run from the vendor
    directory. Using dataclasses.replace avoids hardcoding the other field names.
    """
    from depth_pro.depth_pro import DEFAULT_MONODEPTH_CONFIG_DICT

    cfg = DEFAULT_MONODEPTH_CONFIG_DICT
    if dataclasses.is_dataclass(cfg):
        return dataclasses.replace(cfg, checkpoint_uri=str(checkpoint))
    import copy

    cfg = copy.deepcopy(cfg)
    cfg.checkpoint_uri = str(checkpoint)
    return cfg


def pick_device(requested: str):
    import torch

    if requested == "cpu":
        return torch.device("cpu")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    print("[stage3] WARNING: MPS unavailable, falling back to CPU", file=sys.stderr)
    return torch.device("cpu")


def _runs(flags):
    """Contiguous True runs in a 1-D boolean array, as (start, end) inclusive pairs."""
    import numpy as np

    idx = np.flatnonzero(flags)
    if idx.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(idx) > 1)
    starts = np.concatenate(([idx[0]], idx[breaks + 1]))
    ends = np.concatenate((idx[breaks], [idx[-1]]))
    return list(zip(starts.tolist(), ends.tolist()))


def row_summary(
    depth_row,
    row_px: int,
    label: str,
    f_px: float,
    cx: float,
    mask_row=None,
    torso_cx: float | None = None,
):
    """
    Reduce one image row to the numbers stage 4 needs.

    FM-17 (edge bleeding): monocular depth smears across silhouette boundaries, so the Z at an
    edge pixel lands somewhere between the body and the background. Using it would give a wildly
    wrong but entirely plausible width. Instead take the MEDIAN Z over the central 50% of the
    torso span and apply that single Z to both edges - which also keeps the focal cancellation intact.

    FM-04 (arms), depth-map side: a chest-height row crosses the torso AND both arms, so the
    OUTERMOST mask pixels span arm-to-arm and inflate the width by ~10 cm. Take the contiguous
    mask run containing the torso midline instead - the 1-D analogue of pickTorso() on the mesh.
    When the arms touch the torso there is no gap to find, which is exactly the case FM-15 warns
    about in the photo protocol.
    """
    import numpy as np

    w = depth_row.shape[0]
    method = "none"
    left = right = None
    n_runs = 0
    centre = torso_cx if torso_cx is not None else cx

    if mask_row is not None:
        runs = _runs(mask_row > 127)
        runs = [(a, b) for (a, b) in runs if b - a >= 8]
        n_runs = len(runs)
        if runs:
            # The run containing the torso midline, else the one nearest to it.
            hit = next((r for r in runs if r[0] <= centre <= r[1]), None)
            if hit is None:
                hit = min(runs, key=lambda r: min(abs(r[0] - centre), abs(r[1] - centre)))
            left, right, method = int(hit[0]), int(hit[1]), "mask" if len(runs) == 1 else "mask-torso-run"

    if left is None:
        # Fallback with no mask: pixels closer than the midpoint between near and far depth.
        # Same torso-run rule as above, so the arms are excluded here too.
        finite = depth_row[np.isfinite(depth_row)]
        if finite.size == 0:
            return None
        thresh = (np.percentile(finite, 5) + np.percentile(finite, 95)) / 2.0
        runs = [(a, b) for (a, b) in _runs(depth_row < thresh) if b - a >= 8]
        if not runs:
            return None
        n_runs = len(runs)
        hit = next((r for r in runs if r[0] <= centre <= r[1]), None)
        if hit is None:
            hit = min(runs, key=lambda r: min(abs(r[0] - centre), abs(r[1] - centre)))
        left, right, method = int(hit[0]), int(hit[1]), "depth-step"

    span = right - left
    q0 = left + span // 4
    q1 = right - span // 4
    central = depth_row[q0 : q1 + 1]
    central = central[np.isfinite(central)]
    if central.size == 0:
        return None

    z_med = float(np.median(central))
    z_min = float(np.min(central))

    # Focal-invariant lateral width: X = Z*(u-cx)/f_px with Z = f_px/(w*C) => f_px cancels.
    width_m = z_med * (right - left) / f_px

    cols = list(range(0, w, COL_STRIDE))
    z_s = [float(depth_row[c]) for c in cols]
    x_s = [float(depth_row[c] * (c - cx) / f_px) for c in cols]

    return {
        "label": label,
        "row_px": int(row_px),
        "edges": {"left_px": int(left), "right_px": int(right), "method": method},
        # 1 means no gap between torso and arms was found on this row, so the width may include
        # arm pixels (FM-15). 3 is the healthy case: torso plus two separated arms.
        "silhouette_runs": n_runs,
        "width_m": width_m,
        "z_median_m": z_med,
        "z_min_m": z_min,
        # Sagitta of the visible front surface relative to the row's median depth.
        "front_relief_m": max(0.0, z_med - z_min),
        "col_stride": COL_STRIDE,
        "z_m_sampled": z_s,
        "x_m_sampled": x_s,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 3 - Depth Pro on MPS")
    ap.add_argument("--image", type=Path)
    ap.add_argument("--subject", default="default")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--device", choices=["mps", "cpu"], default="mps")
    ap.add_argument("--precision", choices=["float32", "float16"], default="float32")
    ap.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    ap.add_argument("--smoke", action="store_true", help="report success + timing; write no artifact")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out_dir = ROOT / "out" / args.subject
    out_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = args.out or (out_dir / "03_depth.json")

    # Resolve the image: explicit --image, else whatever stage 1 measured.
    landmarks_path = out_dir / "01_landmarks.json"
    landmarks: dict[str, Any] | None = None
    if landmarks_path.exists():
        try:
            loaded = json.loads(landmarks_path.read_text())
            if loaded.get("ok"):
                landmarks = loaded
        except json.JSONDecodeError:
            pass

    if args.image:
        image_path = args.image if args.image.is_absolute() else ROOT / args.image
    elif landmarks:
        image_path = ROOT / landmarks["image"]["path"]
    else:
        print("FAILED: need --image (or run stage 1 first)", file=sys.stderr)
        return 1

    if not image_path.exists():
        print(f"FAILED: image not found: {image_path}", file=sys.stderr)
        return 1

    if artifact_path.exists() and not args.force and not args.smoke:
        try:
            if json.loads(artifact_path.read_text()).get("ok"):
                print(f"[stage3] skip (exists): {artifact_path}  — use --force to redo")
                return 0
        except json.JSONDecodeError:
            pass

    if not args.checkpoint.exists():
        print(f"FAILED: checkpoint not found: {args.checkpoint}", file=sys.stderr)
        print("        curl -L -o vendor/ml-depth-pro/checkpoints/depth_pro.pt \\", file=sys.stderr)
        print("          https://ml-site.cdn-apple.com/models/depth-pro/depth_pro.pt", file=sys.stderr)
        return 1

    import numpy as np
    import torch
    import depth_pro

    device = pick_device(args.device)
    # float32 is chosen for headroom and determinism, NOT because fp16 is broken on MPS. The
    # notorious `"compute_indices_weights_linear" not implemented for 'Half'` crash is a CPU-fallback
    # error that requires macOS < 13 AND torch < 2.4; neither is reachable on this machine.
    precision = torch.float32 if args.precision == "float32" else torch.float16

    print(f"torch         : {torch.__version__}")
    print(f"device        : {device}")
    print(f"precision     : {args.precision}")
    print(f"checkpoint    : {args.checkpoint}")

    t0 = time.perf_counter()
    model, transform = depth_pro.create_model_and_transforms(
        config=build_config(args.checkpoint), device=device, precision=precision
    )
    model.eval()
    load_s = time.perf_counter() - t0
    print(f"model load    : {load_s:.2f} s")

    image, _, f_px_exif = depth_pro.load_rgb(str(image_path))
    tensor = transform(image)

    t1 = time.perf_counter()
    prediction = model.infer(tensor, f_px=f_px_exif)
    if device.type == "mps":
        torch.mps.synchronize()
    infer_s = time.perf_counter() - t1

    depth_t = prediction["depth"]
    f_px_used = float(prediction["focallength_px"])
    depth = depth_t.detach().to("cpu").float().numpy()
    height, width = depth.shape[-2], depth.shape[-1]
    if depth.ndim > 2:
        depth = depth.reshape(height, width)

    finite = depth[np.isfinite(depth)]
    stats = {
        "min_m": float(np.min(finite)),
        "max_m": float(np.max(finite)),
        "median_m": float(np.median(finite)),
    }

    print(f"inference     : {infer_s:.2f} s")
    print(f"depth shape   : {depth.shape}")
    print(f"depth min/med/max (m): {stats['min_m']:.3f} / {stats['median_m']:.3f} / {stats['max_m']:.3f}")
    print(f"focal (px)    : {f_px_used:.1f}  (source: {'exif' if f_px_exif is not None else 'estimated'})")

    if args.smoke:
        print("SUCCESS")
        return 0

    # ---- full mode: sample rows and write artifacts --------------------------------------
    flags: list[dict[str, str]] = []
    cx, cy = width / 2.0, height / 2.0

    mask = None
    if landmarks and landmarks.get("segmentation_mask"):
        try:
            from PIL import Image

            m = Image.open(ROOT / landmarks["segmentation_mask"]["path"]).convert("L")
            if m.size != (width, height):
                m = m.resize((width, height), Image.NEAREST)
            mask = np.asarray(m)
        except Exception as exc:  # noqa: BLE001 - mask is optional, degrade rather than fail
            flags.append(flag("FM-17", "info", f"segmentation mask unusable ({exc}); using depth-step edges"))

    rows: list[dict[str, Any]] = []
    if landmarks:
        # Torso midline column, interpolated down the body. Used to pick the correct mask run so
        # the arms are excluded from the width (FM-04 on the depth-map side).
        sh_x, sh_y = landmarks["derived"]["shoulder_mid_px"]
        hip_x, hip_y = landmarks["derived"]["hip_mid_px"]

        def torso_centre(row: int) -> float:
            if abs(hip_y - sh_y) < 1e-6:
                return float(sh_x)
            t = (row - sh_y) / (hip_y - sh_y)
            return float(sh_x + t * (hip_x - sh_x))

        for label in ("chest", "waist"):
            band = landmarks["derived"][f"{label}_band"]
            lo, hi = sorted((band["row_lo_px"], band["row_hi_px"]))
            lo = max(0, min(height - 1, lo))
            hi = max(0, min(height - 1, hi))
            if hi <= lo:
                continue
            for k in range(ROWS_PER_BAND):
                r = int(round(lo + (hi - lo) * k / max(1, ROWS_PER_BAND - 1)))
                s = row_summary(
                    depth[r], r, label, f_px_used, cx,
                    mask[r] if mask is not None else None,
                    torso_cx=torso_centre(r),
                )
                if s:
                    rows.append(s)
    else:
        flags.append(flag("FM-20", "info", "stage 1 artifact absent; sampled generic rows instead of scan bands"))
        for k in range(5):
            r = int(height * (0.25 + 0.1 * k))
            s = row_summary(depth[r], r, f"generic{k}", f_px_used, cx, mask[r] if mask is not None else None)
            if s:
                rows.append(s)

    # FM-15 on the depth-map side: if a band's rows show a single silhouette run, no gap between
    # torso and arms was found, so the width for that band may include arm pixels. Flag it rather
    # than emit an arm-inflated number that looks perfectly reasonable.
    for label in ("chest", "waist"):
        band_rows = [r for r in rows if r["label"] == label and r["silhouette_runs"] > 0]
        if band_rows and sum(1 for r in band_rows if r["silhouette_runs"] < 3) > len(band_rows) / 2:
            flags.append(flag("FM-15", "major",
                              f"{label}: arms not separated from the torso in the silhouette on "
                              f"most sampled rows - Depth Pro {label} width likely includes arm pixels"))

    # Independent stature cross-check. Vertical extent is focal-invariant by the same cancellation
    # as width: Y = Z*(v-cy)/f_px with Z = f_px/(w*C).
    stature_m = None
    if landmarks and rows:
        ys = [lm["y"] for lm in landmarks["landmarks_normalized"]]
        v_top, v_bot = min(ys) * height, max(ys) * height
        z_ref = float(np.median([r["z_median_m"] for r in rows]))
        stature_m = z_ref * (v_bot - v_top) / f_px_used
        if stature_m and not (1.0 <= stature_m <= 2.4):
            flags.append(flag("FM-10", "major",
                              f"Depth Pro implies stature {stature_m*100:.0f} cm - implausible"))

    npy_path = out_dir / "03_depth.npy"
    np.save(npy_path, depth.astype(np.float32))

    preview_path = None
    try:
        from PIL import Image

        inv = 1.0 / np.clip(depth, 1e-3, None)
        lo_p, hi_p = np.percentile(inv, 1), np.percentile(inv, 99)
        norm = np.clip((inv - lo_p) / max(hi_p - lo_p, 1e-9), 0, 1)
        Image.fromarray((norm * 255).astype("uint8"), mode="L").save(out_dir / "03_depth_preview.png")
        preview_path = str((out_dir / "03_depth_preview.png").relative_to(ROOT))
    except Exception:  # noqa: BLE001 - preview is cosmetic
        pass

    artifact = {
        "schema": "depth/v1",
        "stage": "03-depth",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "ok": not any(f["severity"] == "fatal" for f in flags),
        "error": None,
        "runtime": {
            "device": str(device),
            "precision": args.precision,
            "torch": torch.__version__,
            "model_load_s": round(load_s, 2),
            "inference_s": round(infer_s, 2),
        },
        "image": {
            "path": str(image_path.relative_to(ROOT)) if image_path.is_relative_to(ROOT) else str(image_path),
            "width": width, "height": height,
        },
        "camera": {
            "f_px_used": f_px_used,
            "f_px_source": "exif" if f_px_exif is not None else "estimated",
            "f_px_estimated": None if f_px_exif is not None else f_px_used,
            "f_px_exif": float(f_px_exif) if f_px_exif is not None else None,
            "cx_assumed": cx,
            "cy_assumed": cy,
            "principal_point_note": (
                "ASSUMED image centre - Depth Pro estimates horizontal FOV only and publishes no "
                "principal-point convention. Invalid for cropped or off-centre photos. Note this "
                "assumption CANCELS for any extent taken at a single Z, so it does not affect widths."
            ),
        },
        "depth_stats": stats,
        "depthpro_stature_m": stature_m,
        "artifacts": {
            "npy": str(npy_path.relative_to(ROOT)),
            "preview_png": preview_path,
        },
        "rows": rows,
        "notes": [
            "x_m/width_m are INVARIANT to Depth Pro's focal estimate: f_px cancels in "
            "X = Z(u-cx)/f_px given Z = f_px/(w*C).",
            "z_m/front_relief_m are NOT invariant - they scale linearly with the focal estimate, "
            "which is right only 64.6-84.2% of the time to within 25%.",
            "Edge Z is never used (FM-17); width uses the median Z over the central 50% of the row.",
        ],
        "flags": flags,
    }

    artifact_path.write_text(json.dumps(artifact, indent=2) + "\n")
    print(f"rows sampled  : {len(rows)}")
    if stature_m:
        print(f"stature (dp)  : {stature_m*100:.1f} cm  (independent cross-check)")
    for f in flags:
        print(f"  [{f['code']}] {f['severity'].upper()}: {f['message']}")
    print(f"wrote         : {artifact_path}")
    print("SUCCESS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

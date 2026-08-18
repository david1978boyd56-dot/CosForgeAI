#!/usr/bin/env python3
"""
Generate a synthetic full-body figure for smoke-testing the pipeline.

This exists so the pipeline is runnable out of the box without shipping a photograph of a real
person. It is a FIXTURE, not a subject: the proportions are made up, so any measurement derived
from it is meaningless. Use it to prove the plumbing works, then supply a real photo plus tape
numbers for actual validation.

    .venv-pose/bin/python scripts/make_synthetic_figure.py data/photos/synthetic.png
"""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

W, H = 900, 1600
BG = (232, 232, 235)
SKIN = (198, 156, 124)
TOP = (74, 96, 138)
LEGS = (52, 58, 74)

# 7.5-head canonical figure, feet flat, arms abducted ~20 degrees (the pose the protocol asks for).
CX = W // 2
TOP_Y, FOOT_Y = 90, 1540
UNIT = (FOOT_Y - TOP_Y) / 7.5

HEAD_R = UNIT * 0.46
HEAD_CY = TOP_Y + HEAD_R
SHOULDER_Y = TOP_Y + UNIT * 1.35
HIP_Y = TOP_Y + UNIT * 3.75
SHOULDER_HW = UNIT * 0.92
HIP_HW = UNIT * 0.66
WAIST_HW = UNIT * 0.60
CHEST_HW = UNIT * 0.86


def capsule(d: ImageDraw.ImageDraw, p0, p1, r, fill):
    d.line([p0, p1], fill=fill, width=int(r * 2), joint="curve")
    for (x, y) in (p0, p1):
        d.ellipse([x - r, y - r, x + r, y + r], fill=fill)


def main() -> int:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "data/photos/synthetic.png")
    out.parent.mkdir(parents=True, exist_ok=True)

    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)

    # Legs
    for sx in (-1, 1):
        hip = (CX + sx * HIP_HW * 0.55, HIP_Y)
        knee = (CX + sx * HIP_HW * 0.62, HIP_Y + UNIT * 1.85)
        ankle = (CX + sx * HIP_HW * 0.60, FOOT_Y - UNIT * 0.16)
        capsule(d, hip, knee, UNIT * 0.25, LEGS)
        capsule(d, knee, ankle, UNIT * 0.19, LEGS)
        d.ellipse(
            [ankle[0] - UNIT * 0.22, FOOT_Y - UNIT * 0.20, ankle[0] + UNIT * 0.26, FOOT_Y],
            fill=(38, 40, 48),
        )

    # Arms, abducted ~20 degrees away from the torso (FM-15: they must not touch it)
    for sx in (-1, 1):
        sh = (CX + sx * SHOULDER_HW * 0.92, SHOULDER_Y + UNIT * 0.12)
        elbow = (CX + sx * (SHOULDER_HW + UNIT * 0.42), SHOULDER_Y + UNIT * 1.15)
        wrist = (CX + sx * (SHOULDER_HW + UNIT * 0.70), SHOULDER_Y + UNIT * 2.15)
        capsule(d, sh, elbow, UNIT * 0.17, SKIN)
        capsule(d, elbow, wrist, UNIT * 0.14, SKIN)
        d.ellipse(
            [wrist[0] - UNIT * 0.15, wrist[1] - UNIT * 0.05, wrist[0] + UNIT * 0.15, wrist[1] + UNIT * 0.35],
            fill=SKIN,
        )

    # Torso: shoulders -> chest -> waist -> hips
    waist_y = HIP_Y - UNIT * 0.85
    chest_y = SHOULDER_Y + UNIT * 0.72
    torso = [
        (CX - SHOULDER_HW, SHOULDER_Y),
        (CX - CHEST_HW, chest_y),
        (CX - WAIST_HW, waist_y),
        (CX - HIP_HW, HIP_Y + UNIT * 0.20),
        (CX + HIP_HW, HIP_Y + UNIT * 0.20),
        (CX + WAIST_HW, waist_y),
        (CX + CHEST_HW, chest_y),
        (CX + SHOULDER_HW, SHOULDER_Y),
    ]
    d.polygon(torso, fill=TOP)

    # Neck + head
    capsule(d, (CX, SHOULDER_Y - UNIT * 0.30), (CX, SHOULDER_Y + UNIT * 0.05), UNIT * 0.17, SKIN)
    d.ellipse([CX - HEAD_R * 0.82, HEAD_CY - HEAD_R, CX + HEAD_R * 0.82, HEAD_CY + HEAD_R * 1.08], fill=SKIN)
    # Face features help BlazePose lock on (it keys off eyes/ears/nose).
    for sx in (-1, 1):
        d.ellipse(
            [CX + sx * HEAD_R * 0.34 - HEAD_R * 0.10, HEAD_CY - HEAD_R * 0.16,
             CX + sx * HEAD_R * 0.34 + HEAD_R * 0.10, HEAD_CY + HEAD_R * 0.02],
            fill=(40, 40, 46),
        )
        d.ellipse(
            [CX + sx * HEAD_R * 0.86 - HEAD_R * 0.13, HEAD_CY - HEAD_R * 0.10,
             CX + sx * HEAD_R * 0.86 + HEAD_R * 0.13, HEAD_CY + HEAD_R * 0.30],
            fill=SKIN,
        )
    d.ellipse([CX - HEAD_R * 0.09, HEAD_CY + HEAD_R * 0.14, CX + HEAD_R * 0.09, HEAD_CY + HEAD_R * 0.34], fill=(150, 110, 86))
    d.arc([CX - HEAD_R * 0.30, HEAD_CY + HEAD_R * 0.36, CX + HEAD_R * 0.30, HEAD_CY + HEAD_R * 0.72], 20, 160, fill=(120, 80, 70), width=4)
    d.chord([CX - HEAD_R * 0.86, HEAD_CY - HEAD_R * 1.06, CX + HEAD_R * 0.86, HEAD_CY + HEAD_R * 0.30], 180, 360, fill=(78, 58, 44))

    img = img.filter(ImageFilter.GaussianBlur(0.6))
    img.save(out)

    print(f"wrote {out}  ({W}x{H})")
    print(f"  shoulder half-width {SHOULDER_HW:.1f} px, hip half-width {HIP_HW:.1f} px")
    print("  NOTE: a fixture, not a subject. Proportions are invented; measurements from it mean nothing.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

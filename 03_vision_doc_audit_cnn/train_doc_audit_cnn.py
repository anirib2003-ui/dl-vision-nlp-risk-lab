"""
Projet 03 - Document & Invoice Tampering Detection (Internal Audit / MAD)
Architecture : PyTorch MobileNetV3-Small (Transfer Learning) + Grad-CAM Audit Localization
Baselines    : LogReg (Global Image/ELA Stats), XGBoost (Spatial ELA Forensics), SmallCNN (Scratch)
Discipline   : Double split (Out-Of-Supplier + Out-Of-Time), hard negatives (stamps/highlighters/folds),
               no global JPEG-quality shortcut, audit triage metrics (Recall@10%/20% FPR),
               quantitative Grad-CAM verification (Pointing Game, IoU, Energy-in-Box), MLflow tracking.
"""

from __future__ import annotations

import copy
import io
import math
import os
import random
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import xgboost as xgb
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

# ---------------------------------------------------------------------------
# Paths, Hyperparameters & Reproducibility
# ---------------------------------------------------------------------------
SEED = 42
CANVAS_SIZE = 320
IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

PROJECT_DIR = Path(__file__).resolve().parent
ROOT_DIR = PROJECT_DIR.parent
IMG_DIR = PROJECT_DIR / "data" / "raw" / "images"
PROC_DIR = PROJECT_DIR / "data" / "processed"
OUT_DIR = PROJECT_DIR / "outputs"
for d in (IMG_DIR, PROC_DIR, OUT_DIR):
    d.mkdir(parents=True, exist_ok=True)

TRACKING_URI = "sqlite:///" + (ROOT_DIR / "mlflow.db").resolve().as_posix()
EXPERIMENT_NAME = "03_vision_doc_audit_cnn"

FONT_CACHE: dict[tuple[int, bool], ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(min(4, os.cpu_count() or 1))


def load_font(size: int, bold: bool = False):
    key = (size, bold)
    if key in FONT_CACHE:
        return FONT_CACHE[key]
    candidates = (
        [
            "C:/Windows/Fonts/arialbd.ttf",
            "C:/Windows/Fonts/calibrib.ttf",
            "C:/Windows/Fonts/courbd.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            "C:/Windows/Fonts/arial.ttf",
            "C:/Windows/Fonts/calibri.ttf",
            "C:/Windows/Fonts/cour.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    font = None
    for path in candidates:
        if os.path.exists(path):
            try:
                font = ImageFont.truetype(path, size=size)
                break
            except Exception:
                pass
    if font is None:
        try:
            font = ImageFont.load_default(size=size)
        except Exception:
            font = ImageFont.load_default()
    FONT_CACHE[key] = font
    return font


# ---------------------------------------------------------------------------
# 1. Synthetic Moroccan Invoice Dataset Generator (Anti-Shortcut Design)
# ---------------------------------------------------------------------------
SUPPLIER_PREFIXES = [
    "ATLAS", "MAGHREB", "CASA", "TANGER", "SOURCING", "SOUSS", "RIF", "DRAA",
    "OMNI", "NORD", "SIDI", "MAROC", "ORIENT", "ZAYAN", "LOUKKOS", "TAFILALT",
    "GHAZA", "ANFA", "DARNA", "TOUBKAL", "OUED", "MENARA", "CHAOUI", "DOUKKALA",
    "GARB", "MIMOUNA", "SAISS", "BOUREGREG",
]
SUPPLIER_SUFFIXES = [
    "LOGISTIQUE", "TRAVAUX", "MATERIAUX", "TECH", "SERVICES", "AGRO", "EQUIPEMENT",
    "SOLUTIONS", "DISTRIBUTION", "INDUSTRIE", "BTPS", "TRANSIT", "TEXTILE", "CONSEIL",
]
HEADER_COLORS = [
    (28, 55, 95), (36, 72, 62), (75, 42, 42), (48, 52, 62), (24, 68, 86), (62, 52, 34),
]
STAMP_COLORS = [(38, 72, 155), (155, 42, 48), (45, 95, 72)]


def rotate_bbox(
    bbox: tuple[int, int, int, int], angle_deg: float, cx: float = CANVAS_SIZE / 2, cy: float = CANVAS_SIZE / 2
) -> tuple[int, int, int, int]:
    """Rotate bbox corners matching PIL Image.rotate(angle_deg) (CCW in y-down coords)."""
    x0, y0, x1, y1 = bbox
    rad = math.radians(angle_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    xs, ys = [], []
    for px, py in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)):
        dx, dy = px - cx, py - cy
        xs.append(cx + dx * ca + dy * sa)
        ys.append(cy - dx * sa + dy * ca)
    nx0 = int(max(0, min(CANVAS_SIZE - 1, math.floor(min(xs)))))
    ny0 = int(max(0, min(CANVAS_SIZE - 1, math.floor(min(ys)))))
    nx1 = int(max(nx0 + 1, min(CANVAS_SIZE, math.ceil(max(xs)))))
    ny1 = int(max(ny0 + 1, min(CANVAS_SIZE, math.ceil(max(ys)))))
    return (nx0, ny0, nx1, ny1)


def apply_paper_texture_and_shadow(img: Image.Image, rng: np.random.Generator, add_fold: bool = False) -> Image.Image:
    arr = np.asarray(img, dtype=np.float32)
    h, w, _ = arr.shape
    # Subtle scanner noise
    noise = rng.normal(0.0, rng.uniform(2.0, 5.2), size=(h, w, 1))
    arr += noise
    # Soft illumination gradient (simulates phone camera or flatbed lid)
    gx = np.linspace(rng.uniform(-7, 5), rng.uniform(-5, 7), w, dtype=np.float32)
    gy = np.linspace(rng.uniform(-6, 4), rng.uniform(-4, 6), h, dtype=np.float32)
    arr += gy[:, None, None] * 0.6 + gx[None, :, None] * 0.6

    if add_fold:
        # Realistic crease / shadow strip across the paper (hard negative feature)
        fold_y = int(rng.integers(int(h * 0.28), int(h * 0.72)))
        yy = np.arange(h, dtype=np.float32)[:, None, None]
        crease = -rng.uniform(14.0, 26.0) * np.exp(-0.5 * ((yy - fold_y) / rng.uniform(3.0, 7.0)) ** 2)
        arr += crease

    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")


def draw_round_stamp(draw: ImageDraw.ImageDraw, cx: int, cy: int, r: int, color: tuple[int, int, int], label: str) -> None:
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), outline=color, width=2)
    draw.ellipse((cx - r + 5, cy - r + 5, cx + r - 5, cy + r - 5), outline=color, width=1)
    f = load_font(8, bold=True)
    draw.text((cx - r + 8, cy - 5), label[:10], fill=color, font=f)


def jpeg_roundtrip(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def generate_invoice_dataset() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)

    # 28 distinct Moroccan suppliers: ZERO supplier overlap across splits
    suppliers = []
    for i in range(28):
        name = f"{SUPPLIER_PREFIXES[i]} {SUPPLIER_SUFFIXES[i % len(SUPPLIER_SUFFIXES)]} SARL"
        suppliers.append({
            "supplier_id": f"SUP-{i+1:02d}",
            "name": name,
            "ice": f"{100000000000000 + i * 314159265359 % 899999999999999}",
            "header_color": HEADER_COLORS[i % len(HEADER_COLORS)],
            "stamp_color": STAMP_COLORS[i % len(STAMP_COLORS)],
            "layout_style": i % 3,
            "rib": f"230 780 {100000 + i * 731}441200 {10 + (i * 7) % 89}",
        })

    # Double split: Out-Of-Supplier AND Out-Of-Time
    split_specs = [
        ("train", suppliers[:16], 36, "2022-01-01", "2024-12-31"),  # 576
        ("val", suppliers[16:21], 36, "2025-01-01", "2025-12-31"),  # 180
        ("test", suppliers[21:28], 42, "2026-01-01", "2026-11-30"),  # 294
    ]  # Total = 1050 invoices

    records = []
    inv_counter = 1

    for split_name, sup_list, per_sup, d_start, d_end in split_specs:
        s_dt = np.datetime64(d_start)
        e_dt = np.datetime64(d_end)
        span = int((e_dt - s_dt).astype(int))

        for sup in sup_list:
            for _ in range(per_sup):
                inv_id = f"INV-{inv_counter:04d}"
                inv_counter += 1
                inv_date = str(pd.Timestamp(s_dt + int(rng.integers(0, span + 1))).date())
                is_tampered = int(rng.random() < 0.36)

                # Realistic base invoice paper tint
                bg = (
                    int(rng.integers(236, 250)),
                    int(rng.integers(234, 248)),
                    int(rng.integers(228, 246)),
                )
                img = Image.new("RGB", (CANVAS_SIZE, CANVAS_SIZE), color=bg)
                draw = ImageDraw.Draw(img)

                hdr_col = sup["header_color"]
                ink = (int(rng.integers(22, 42)), int(rng.integers(22, 42)), int(rng.integers(24, 46)))
                muted = (95, 95, 102)
                layout = sup["layout_style"]

                # Header band or minimalist rule
                if layout == 0:
                    draw.rectangle((14, 14, CANVAS_SIZE - 14, 58), fill=hdr_col)
                    draw.text((22, 21), sup["name"][:24], fill=(246, 246, 246), font=load_font(12, bold=True))
                    draw.text((22, 39), f"ICE: {sup['ice'][:15]}", fill=(215, 222, 232), font=load_font(9))
                elif layout == 1:
                    draw.line((16, 56, CANVAS_SIZE - 16, 56), fill=hdr_col, width=3)
                    draw.text((18, 20), sup["name"][:24], fill=hdr_col, font=load_font(12, bold=True))
                    draw.text((18, 38), f"ICE {sup['ice'][:15]}", fill=muted, font=load_font(9))
                else:
                    draw.rectangle((14, 14, 24, 56), fill=hdr_col)
                    draw.text((32, 20), sup["name"][:23], fill=ink, font=load_font(12, bold=True))
                    draw.text((32, 38), f"ICE: {sup['ice'][:15]} | CASABLANCA", fill=muted, font=load_font(9))

                # Invoice meta box
                inv_num = f"FAC-{inv_date[:4]}-{int(rng.integers(100, 9999))}"
                meta_box = (18, 66, 298, 92)
                draw.text((20, 68), f"FACTURE N: {inv_num}", fill=ink, font=load_font(11, bold=True))
                draw.text((202, 68), f"Date: {inv_date}", fill=ink, font=load_font(10))

                # Line items table
                qty1, pu1 = int(rng.integers(2, 25)), round(float(rng.uniform(180, 2600)), 0)
                qty2, pu2 = int(rng.integers(1, 15)), round(float(rng.uniform(220, 1900)), 0)
                sub1, sub2 = qty1 * pu1, qty2 * pu2
                total_ht = sub1 + sub2
                tva = round(total_ht * 0.20, 2)
                total_ttc = round(total_ht + tva, 2)

                draw.rectangle((18, 98, 302, 118), fill=(224, 227, 233), outline=(170, 174, 180))
                draw.text((24, 102), "DESIGNATION", fill=ink, font=load_font(9, bold=True))
                draw.text((155, 102), "QTE", fill=ink, font=load_font(9, bold=True))
                draw.text((195, 102), "P.U.", fill=ink, font=load_font(9, bold=True))
                draw.text((248, 102), "MONTANT", fill=ink, font=load_font(9, bold=True))

                items = [
                    ("Fourniture Lot A", qty1, pu1, sub1, 126),
                    ("Prestation Audit B", qty2, pu2, sub2, 150),
                ]
                for desc, q_i, pu_i, amt_i, yy in items:
                    draw.text((24, yy), desc, fill=ink, font=load_font(10))
                    draw.text((160, yy), str(q_i), fill=ink, font=load_font(10))
                    draw.text((192, yy), f"{pu_i:,.0f}", fill=ink, font=load_font(10))
                    draw.text((242, yy), f"{amt_i:,.0f}", fill=ink, font=load_font(10))
                    draw.line((18, yy + 20, 302, yy + 20), fill=(208, 210, 214), width=1)

                # Totals block coordinates
                ht_box = (176, 182, 302, 206)
                tva_box = (176, 208, 302, 232)
                ttc_box = (170, 236, 302, 266)
                rib_box = (18, 274, 250, 298)
                num_box = (92, 65, 198, 86)

                draw.text((180, 187), f"HT: {total_ht:,.0f} MAD", fill=ink, font=load_font(10))
                draw.text((180, 213), f"TVA 20%: {tva:,.0f}", fill=ink, font=load_font(10))
                draw.rectangle(ttc_box, fill=(232, 236, 244), outline=hdr_col, width=1)
                draw.text((178, 243), f"TTC: {total_ttc:,.0f} MAD", fill=ink, font=load_font(11, bold=True))

                # Payment RIB & authentic stamp
                draw.text((20, 279), f"RIB: {sup['rib']}", fill=muted, font=load_font(9))
                draw.text((20, 206), "Signature / Cachet:", fill=muted, font=load_font(9))

                hard_neg_type = "none"
                if not is_tampered:
                    # 20% Hard Negatives: visual clutter that is 100% legitimate!
                    r_hn = rng.random()
                    if r_hn < 0.08:
                        hard_neg_type = "highlighter"
                        overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
                        od = ImageDraw.Draw(overlay)
                        hl_col = (255, 242, 110, 105) if rng.random() < 0.7 else (155, 240, 155, 95)
                        od.rectangle((174, 240, 299, 263), fill=hl_col)
                        img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
                        draw = ImageDraw.Draw(img)
                    elif r_hn < 0.15:
                        hard_neg_type = "stamp_overlap"
                        sx, sy = int(rng.integers(140, 195)), int(rng.integers(218, 245))
                        draw_round_stamp(draw, sx, sy, 23, sup["stamp_color"], "PAYE OK")
                    elif r_hn < 0.21:
                        hard_neg_type = "shadow_fold"
                else:
                    # Normal legitimate stamp far from edited fields for ~60% of invoices
                    if rng.random() < 0.55:
                        draw_round_stamp(draw, 68, 242, 21, sup["stamp_color"], "CONFORME")

                if (not is_tampered) and hard_neg_type == "none" and rng.random() < 0.55:
                    draw_round_stamp(draw, 68, 242, 21, sup["stamp_color"], "CONFORME")

                # Add base scan noise & subtle lighting BEFORE post-scan forgery
                img = apply_paper_texture_and_shadow(img, rng, add_fold=(hard_neg_type == "shadow_fold"))

                tamper_type = "none"
                tamper_field = "none"
                bbox_raw = (-1, -1, -1, -1)

                if is_tampered:
                    tamper_type = str(rng.choice(["amount_splice", "clone_stamp", "recompressed_patch"], p=[0.42, 0.28, 0.30]))
                    field_choice = str(rng.choice(["ttc", "ht", "tva", "rib", "inv_num"], p=[0.36, 0.22, 0.14, 0.16, 0.12]))
                    tamper_field = field_choice

                    target_map = {
                        "ttc": ttc_box,
                        "ht": ht_box,
                        "tva": tva_box,
                        "rib": rib_box,
                        "inv_num": num_box,
                    }
                    bx0, by0, bx1, by1 = target_map[field_choice]
                    # Expand slightly so patch borders are realistic and grad-cam detectable
                    x0 = max(4, bx0 - int(rng.integers(2, 6)))
                    y0 = max(4, by0 - int(rng.integers(2, 5)))
                    x1 = min(CANVAS_SIZE - 4, bx1 + int(rng.integers(2, 6)))
                    y1 = min(CANVAS_SIZE - 4, by1 + int(rng.integers(2, 5)))
                    bbox_raw = (x0, y0, x1, y1)

                    # New forged text content
                    fake_mult = float(rng.uniform(1.18, 2.45)) if rng.random() < 0.78 else float(rng.uniform(0.55, 0.85))
                    if field_choice == "ttc":
                        new_val = f"TTC: {total_ttc * fake_mult:,.0f} MAD"
                    elif field_choice == "ht":
                        new_val = f"HT: {total_ht * fake_mult:,.0f} MAD"
                    elif field_choice == "tva":
                        new_val = f"TVA 20%: {tva * fake_mult:,.0f}"
                    elif field_choice == "rib":
                        new_val = f"RIB: 190 810 {int(rng.integers(100000,999999))}998811 {int(rng.integers(10,99))}"
                    else:
                        new_val = f"FAC-{inv_date[:4]}-{int(rng.integers(100,9999))}"

                    if tamper_type == "amount_splice":
                        # Paint over original with subtly mismatched white-out patch (digital edit trace)
                        p_tint = tuple(int(np.clip(c + rng.integers(-18, 22), 195, 255)) for c in bg)
                        patch = Image.new("RGB", (x1 - x0, y1 - y0), color=p_tint)
                        pdw = ImageDraw.Draw(patch)
                        # Very subtle seam border (realistic whiteout/copy-paste trace)
                        if rng.random() < 0.8:
                            edge_col = tuple(int(np.clip(c - rng.integers(18, 38), 110, 220)) for c in p_tint)
                            pdw.rectangle((0, 0, x1 - x0 - 1, y1 - y0 - 1), outline=edge_col, width=1)
                        # Slightly mismatched text baseline/weight/ink
                        dy_off = int(rng.integers(3, 8))
                        dx_off = int(rng.integers(3, 9))
                        fake_ink = (int(rng.integers(0, 22)), int(rng.integers(0, 22)), int(rng.integers(0, 28)))
                        f_sz = 11 if field_choice in ("ttc", "inv_num") else 10
                        f_sz += int(rng.choice([-1, 0, 1]))
                        pdw.text((dx_off, dy_off), new_val, fill=fake_ink, font=load_font(f_sz, bold=(field_choice == "ttc")))
                        # Slight sharpness contrast (too crisp vs scanned paper)
                        if rng.random() < 0.65:
                            patch = patch.filter(ImageFilter.UnsharpMask(radius=1.0, percent=110))
                        img.paste(patch, (x0, y0))

                    elif tamper_type == "clone_stamp":
                        # Copy a nearby textured background patch over the target + shifted overlay text
                        src_y0 = max(10, y0 - int(rng.integers(24, 52)))
                        src_y1 = src_y0 + (y1 - y0)
                        if src_y1 >= CANVAS_SIZE - 5:
                            src_y0, src_y1 = max(10, y0 - 30), max(10, y0 - 30) + (y1 - y0)
                        patch = img.crop((x0, src_y0, x1, src_y1)).copy()
                        # Slight brightness/contrast shift from cloned source
                        patch = ImageEnhance.Brightness(patch).enhance(float(rng.uniform(0.88, 1.12)))
                        pdw = ImageDraw.Draw(patch)
                        # Draw subtle doubled ghost border or altered digits
                        fake_ink = (int(rng.integers(8, 30)), int(rng.integers(8, 30)), int(rng.integers(8, 35)))
                        pdw.text((int(rng.integers(2, 7)), int(rng.integers(2, 7))), new_val, fill=fake_ink, font=load_font(10, bold=True))
                        # Soft smudge artifact on left/right edge
                        pdw.line((0, 0, 0, y1 - y0), fill=(155, 155, 160), width=1)
                        img.paste(patch, (x0, y0))

                    else:  # recompressed_patch
                        # Crop, modify, heavily JPEG-compress patch independently (creates strong ELA discrepancy!)
                        base_scan = jpeg_roundtrip(img, quality=int(rng.integers(78, 92)))
                        patch = base_scan.crop((x0, y0, x1, y1)).copy()
                        p_arr = np.asarray(patch, dtype=np.float32)
                        p_mean = np.clip(np.median(p_arr, axis=(0, 1)) + rng.uniform(-12, 16), 205, 255)
                        clean_patch = Image.new("RGB", patch.size, color=tuple(int(v) for v in p_mean))
                        pdw = ImageDraw.Draw(clean_patch)
                        fake_ink = (int(rng.integers(0, 26)), int(rng.integers(0, 26)), int(rng.integers(0, 32)))
                        pdw.text((4, 5), new_val, fill=fake_ink, font=load_font(11 if field_choice == "ttc" else 10, bold=(field_choice == "ttc")))
                        # Double JPEG compress patch at much lower quality -> authentic ELA spike
                        patch_recomp = jpeg_roundtrip(clean_patch, quality=int(rng.integers(20, 38)))
                        patch_recomp = ImageEnhance.Contrast(patch_recomp).enhance(float(rng.uniform(1.08, 1.25)))
                        img = base_scan
                        img.paste(patch_recomp, (x0, y0))

                # Apply IDENTICAL global scan skew & final JPEG quality range to BOTH classes (no shortcut!)
                angle = float(rng.uniform(-1.5, 1.5))
                img = img.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=bg)
                if is_tampered:
                    bbox_rot = rotate_bbox(bbox_raw, angle)
                else:
                    bbox_rot = (-1, -1, -1, -1)

                # Slight blur on ~25% of ALL images
                if rng.random() < 0.25:
                    img = img.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.3, 0.7))))

                final_q = int(rng.integers(66, 92))
                out_path = IMG_DIR / f"{inv_id}.jpg"
                img.save(out_path, format="JPEG", quality=final_q)

                records.append({
                    "invoice_id": inv_id,
                    "filename": out_path.name,
                    "split": split_name,
                    "supplier_id": sup["supplier_id"],
                    "invoice_date": inv_date,
                    "amount_ttc_mad": total_ttc,
                    "is_tampered": is_tampered,
                    "tamper_type": tamper_type,
                    "tamper_field": tamper_field,
                    "hard_neg_type": hard_neg_type,
                    "bbox_x0": bbox_rot[0],
                    "bbox_y0": bbox_rot[1],
                    "bbox_x1": bbox_rot[2],
                    "bbox_y1": bbox_rot[3],
                    "final_jpeg_q": final_q,
                })

    df = pd.DataFrame(records)
    return df


# ---------------------------------------------------------------------------
# 2. Classical Document Forensics Features (Error Level Analysis + Local Stats)
# ---------------------------------------------------------------------------
def extract_forensics_features(img_path: Path, ela_quality: int = 85) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns:
      - global_stats (8 features): RGB/ELA summary (weak baseline for LogReg)
      - full_forensics (26 features): global + spatial 8x8 ELA & sharpness patch ratios (for XGBoost)
    """
    orig = Image.open(img_path).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
    resaved = jpeg_roundtrip(orig, quality=ela_quality)

    a = np.asarray(orig, dtype=np.float32)
    b = np.asarray(resaved, dtype=np.float32)
    ela = np.abs(a - b).mean(axis=2)  # [H, W]
    gray = a.mean(axis=2)

    # Simple 3x3 Laplacian approximation (edge/sharpness residual)
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    lap_abs = np.abs(lap)

    # Global stats (intentionally compact for LogReg)
    ela_mean = float(ela.mean())
    ela_std = float(ela.std())
    ela_p95 = float(np.percentile(ela, 95))
    ela_p99 = float(np.percentile(ela, 99))
    global_vec = np.array([
        float(a[:, :, 0].mean()), float(a[:, :, 1].mean()), float(a[:, :, 2].mean()),
        float(gray.std()),
        ela_mean, ela_std, ela_p95, float(lap_abs.mean()),
    ], dtype=np.float32)

    # Spatial 8x8 block anomaly ratios (captures localized whiteout/clone/recompress patches!)
    gh, gw = IMG_SIZE // 8, IMG_SIZE // 8
    ela_blocks = ela.reshape(8, gh, 8, gw).mean(axis=(1, 3))
    ela_b_std = ela.reshape(8, gh, 8, gw).std(axis=(1, 3))
    bright_blocks = gray.reshape(8, gh, 8, gw).mean(axis=(1, 3))
    # Crop lap to divisible shape (222 -> 216 -> 6x6 blocks of 36)
    l_crop = lap_abs[:216, :216].reshape(6, 36, 6, 36)
    lap_b_mean = l_crop.mean(axis=(1, 3))
    lap_b_std = l_crop.std(axis=(1, 3))

    eps = 1e-4
    ela_med = float(np.median(ela_blocks)) + eps
    ela_s_med = float(np.median(ela_b_std)) + eps
    b_med = float(np.median(bright_blocks))
    l_med = float(np.median(lap_b_mean)) + eps
    l_s_med = float(np.median(lap_b_std)) + eps

    # Second ELA at q=70 for double-compression curve
    resaved_70 = jpeg_roundtrip(orig, quality=70)
    ela70 = np.abs(a - np.asarray(resaved_70, dtype=np.float32)).mean(axis=2)
    ela70_blocks = ela70.reshape(8, gh, 8, gw).mean(axis=(1, 3))
    ela70_med = float(np.median(ela70_blocks)) + eps

    # Vertical / horizontal gradient jump energy (captures straight splice rectangle edges)
    gx = np.abs(np.diff(gray, axis=1))
    gy = np.abs(np.diff(gray, axis=0))

    spatial_vec = np.array([
        ela_p99,
        float(ela.max()),
        float(ela_blocks.max() / ela_med),
        float(np.percentile(ela_blocks, 95) / ela_med),
        float(ela_blocks.std() / ela_med),
        float(ela_b_std.max() / ela_s_med),
        float(ela_b_std.std() / ela_s_med),
        float(np.max(np.abs(bright_blocks - b_med))),
        float(np.percentile(np.abs(bright_blocks - b_med), 90)),
        float(lap_b_mean.max() / l_med),
        float(lap_b_mean.std() / l_med),
        float(lap_b_std.max() / l_s_med),
        float(ela70.mean()),
        float(ela70.std()),
        float(ela70_blocks.max() / ela70_med),
        float(ela70_blocks.std() / ela70_med),
        float(np.percentile(gx, 98)),
        float(np.percentile(gy, 98)),
    ], dtype=np.float32)

    full_vec = np.concatenate([global_vec, spatial_vec])
    return global_vec, full_vec


# ---------------------------------------------------------------------------
# 3. PyTorch Datasets & Models (SmallCNN Scratch vs MobileNetV3-Small)
# ---------------------------------------------------------------------------
class InvoiceDataset(Dataset):
    def __init__(self, df: pd.DataFrame, img_dir: Path, transform=None) -> None:
        self.paths = [img_dir / fn for fn in df["filename"].tolist()]
        self.labels = df["is_tampered"].to_numpy(dtype=np.float32)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        img = Image.open(self.paths[idx]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, torch.tensor(self.labels[idx], dtype=torch.float32)


class SmallAuditCNN(nn.Module):
    """Lightweight 4-block CNN trained from scratch (CPU benchmark)."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=3, padding=1), nn.BatchNorm2d(24), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(24, 48, kernel_size=3, padding=1), nn.BatchNorm2d(48), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(48, 96, kernel_size=3, padding=1), nn.BatchNorm2d(96), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(96, 128, kernel_size=3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.30),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x)).squeeze(-1)


def build_mobilenetv3_audit() -> tuple[nn.Module, bool]:
    """Load MobileNetV3-Small with pretrained ImageNet weights (graceful offline fallback)."""
    pretrained_ok = False
    try:
        model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
        pretrained_ok = True
    except Exception as exc:
        print(f"[WARN] Could not download pretrained MobileNetV3 weights ({exc}). Falling back to random init.")
        model = mobilenet_v3_small(weights=None)

    # Disable inplace ops so Grad-CAM retain_grad() never hits autograd view errors
    for m in model.modules():
        if isinstance(m, (nn.ReLU, nn.Hardswish)):
            m.inplace = False

    # Freeze early generic filters, fine-tune mid/late texture blocks + head
    for p in model.features[:5].parameters():
        p.requires_grad = False

    in_features = model.classifier[3].in_features
    model.classifier[2] = nn.Dropout(p=0.35)
    model.classifier[3] = nn.Linear(in_features, 1)
    return model, pretrained_ok


def sigmoid_np(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


def predict_cnn_probs(model: nn.Module, loader: DataLoader) -> np.ndarray:
    model.eval()
    probs = []
    with torch.no_grad():
        for xb, _ in loader:
            logits = model(xb).reshape(-1).cpu().numpy()
            probs.append(sigmoid_np(logits))
    return np.concatenate(probs, axis=0)


def train_cnn_pipeline(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    val_y: np.ndarray,
    optimizer: torch.optim.Optimizer,
    scheduler,
    max_epochs: int = 12,
    patience: int = 4,
    tag: str = "CNN",
) -> tuple[nn.Module, pd.DataFrame, int]:
    criterion = nn.BCEWithLogitsLoss()
    best_auc = -1.0
    best_loss = float("inf")
    best_epoch = 1
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    rows = []

    for epoch in range(1, max_epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        n_b = 0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            logits = model(xb).reshape(-1)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            tr_loss_sum += float(loss.item())
            n_b += 1

        va_probs = predict_cnn_probs(model, val_loader)
        va_loss = float(F.binary_cross_entropy(torch.tensor(np.clip(va_probs, 1e-6, 1 - 1e-6)), torch.tensor(val_y, dtype=torch.float32)).item())
        va_auc = float(roc_auc_score(val_y, va_probs))
        scheduler.step(va_loss)

        rows.append({
            "epoch": epoch,
            "train_loss": round(tr_loss_sum / max(n_b, 1), 4),
            "val_loss": round(va_loss, 4),
            "val_auc": round(va_auc, 4),
        })
        print(f"  [{tag}] Epoch {epoch:02d}/{max_epochs} | train_loss={rows[-1]['train_loss']:.4f} | val_loss={va_loss:.4f} | val_auc={va_auc:.4f}")

        # Checkpoint by Val AUC (tie-break by Val Loss)
        improved = (va_auc > best_auc + 0.002) or (abs(va_auc - best_auc) <= 0.002 and va_loss < best_loss - 1e-3)
        if improved:
            best_auc = va_auc
            best_loss = va_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    model.load_state_dict(best_state)
    return model, pd.DataFrame(rows), best_epoch


# ---------------------------------------------------------------------------
# 4. Internal Audit Metrics & Quantitative Grad-CAM Verification
# ---------------------------------------------------------------------------
def recall_at_max_fpr(y_true: np.ndarray, y_prob: np.ndarray, max_fpr: float) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    valid = tpr[fpr <= max_fpr]
    return float(valid.max()) if len(valid) > 0 else 0.0


def find_best_f1_threshold(y_val: np.ndarray, p_val: np.ndarray) -> float:
    prec, rec, thrs = precision_recall_curve(y_val, p_val)
    if len(thrs) == 0:
        return 0.5
    f1s = (2.0 * prec[:-1] * rec[:-1]) / np.maximum(prec[:-1] + rec[:-1], 1e-8)
    return float(thrs[int(np.argmax(f1s))])


def evaluate_audit_model(name: str, y_val: np.ndarray, p_val: np.ndarray, y_te: np.ndarray, p_te: np.ndarray) -> dict:
    p = np.clip(p_te, 1e-7, 1.0 - 1e-7)
    thr = find_best_f1_threshold(y_val, p_val)
    preds_bin = (p >= thr).astype(int)
    return {
        "model": name,
        "roc_auc": round(float(roc_auc_score(y_te, p)), 4),
        "pr_auc": round(float(average_precision_score(y_te, p)), 4),
        "recall_at_10fpr": round(recall_at_max_fpr(y_te, p, 0.10), 4),
        "recall_at_20fpr": round(recall_at_max_fpr(y_te, p, 0.20), 4),
        "f1_val_thr": round(float(f1_score(y_te, preds_bin)), 4),
        "val_thr": round(thr, 3),
        "brier_score": round(float(brier_score_loss(y_te, p)), 5),
    }


def compute_gradcam(model: nn.Module, x_tensor: torch.Tensor, target_layer: nn.Module) -> tuple[np.ndarray, float]:
    """Compute normalized 224x224 Grad-CAM map via safe forward hook + retain_grad()."""
    holder: dict[str, torch.Tensor] = {}

    def hook_fn(_mod, _inp, out):
        holder["act"] = out
        if out.requires_grad:
            out.retain_grad()

    handle = target_layer.register_forward_hook(hook_fn)
    model.eval()
    try:
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logit = model(x_tensor).squeeze()
            prob = float(torch.sigmoid(logit).detach().item())
            logit.backward()
        act = holder["act"]
        grad = act.grad
        if grad is None:
            cam_np = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)
        else:
            weights = grad.mean(dim=(2, 3), keepdim=True)
            cam = F.relu((weights * act).sum(dim=1, keepdim=True))
            cam_up = F.interpolate(cam, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
            cam_np = cam_up.squeeze().detach().cpu().numpy()
            cam_max = float(cam_np.max())
            if cam_max > 1e-8:
                cam_np = (cam_np - cam_np.min()) / (cam_max - cam_np.min() + 1e-8)
    finally:
        handle.remove()
    return cam_np.astype(np.float32), prob


def evaluate_gradcam_localization(
    model: nn.Module,
    test_df: pd.DataFrame,
    eval_tf,
    target_layer: nn.Module,
) -> tuple[pd.DataFrame, list[dict]]:
    scale = IMG_SIZE / CANVAS_SIZE
    tamp_df = test_df[test_df["is_tampered"] == 1].reset_index(drop=True)
    rows = []
    vis_items = []

    for _, r in tamp_df.iterrows():
        img_raw = Image.open(IMG_DIR / r["filename"]).convert("RGB")
        img_224 = img_raw.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
        xt = eval_tf(img_raw).unsqueeze(0)
        cam, prob = compute_gradcam(model, xt, target_layer)

        bx0 = int(round(r["bbox_x0"] * scale))
        by0 = int(round(r["bbox_y0"] * scale))
        bx1 = int(round(r["bbox_x1"] * scale))
        by1 = int(round(r["bbox_y1"] * scale))

        gt_mask = np.zeros((IMG_SIZE, IMG_SIZE), dtype=bool)
        gt_mask[by0:by1, bx0:bx1] = True

        # Peak location
        py, px = np.unravel_index(np.argmax(cam), cam.shape)
        hit_strict = int(bx0 <= px <= bx1 and by0 <= py <= by1)
        tol = 16  # half of a 7x7 cell on 224x224
        hit_tol16 = int((bx0 - tol) <= px <= (bx1 + tol) and (by0 - tol) <= py <= (by1 + tol))

        cam_bin = cam >= 0.45
        inter = int(np.logical_and(cam_bin, gt_mask).sum())
        union = int(np.logical_or(cam_bin, gt_mask).sum())
        iou = float(inter / max(union, 1))

        energy_in_box = float(cam[gt_mask].sum() / (cam.sum() + 1e-8))
        box_area_frac = float(gt_mask.sum() / (IMG_SIZE * IMG_SIZE))

        rows.append({
            "invoice_id": r["invoice_id"],
            "tamper_type": r["tamper_type"],
            "tamper_field": r["tamper_field"],
            "pred_prob": round(prob, 4),
            "hit_strict": hit_strict,
            "hit_tol16": hit_tol16,
            "iou_045": round(iou, 4),
            "energy_in_box": round(energy_in_box, 4),
            "box_area_frac": round(box_area_frac, 4),
        })
        vis_items.append({
            "invoice_id": r["invoice_id"],
            "img": np.asarray(img_224),
            "cam": cam,
            "prob": prob,
            "bbox": (bx0, by0, bx1, by1),
            "tamper_type": r["tamper_type"],
            "hit_tol16": hit_tol16,
        })

    return pd.DataFrame(rows), vis_items


# ---------------------------------------------------------------------------
# 5. Visualization Suite
# ---------------------------------------------------------------------------
def plot_sample_invoices(df: pd.DataFrame, path: Path) -> None:
    picks = [
        ("Authentique (Normal)", df[(df["is_tampered"] == 0) & (df["hard_neg_type"] == "none")].iloc[0]),
        ("Hard Neg: Surligneur", df[df["hard_neg_type"] == "highlighter"].iloc[0]),
        ("Hard Neg: Cachet", df[df["hard_neg_type"] == "stamp_overlap"].iloc[0]),
        ("Fraude: amount_splice", df[df["tamper_type"] == "amount_splice"].iloc[0]),
        ("Fraude: clone_stamp", df[df["tamper_type"] == "clone_stamp"].iloc[0]),
        ("Fraude: recompressed_patch", df[df["tamper_type"] == "recompressed_patch"].iloc[0]),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(12.6, 8.2))
    for ax, (title, row) in zip(axes.flat, picks):
        img = Image.open(IMG_DIR / row["filename"]).convert("RGB")
        ax.imshow(img)
        if row["is_tampered"] == 1:
            x0, y0, x1, y1 = row["bbox_x0"], row["bbox_y0"], row["bbox_x1"], row["bbox_y1"]
            ax.add_patch(patches.Rectangle((x0, y0), x1 - x0, y1 - y0, lw=2, edgecolor="red", facecolor="none"))
        ax.set_title(f"{title}\n({row['supplier_id']} | {row['split']})", fontsize=9.5)
        ax.axis("off")
    fig.suptitle("Echantillons Factures Marocaines (Boite rouge = Zone falsifiee reelle)", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_training_and_roc(
    hist_scnn: pd.DataFrame,
    hist_mnv3: pd.DataFrame,
    y_te: np.ndarray,
    preds_map: dict[str, np.ndarray],
    metrics_df: pd.DataFrame,
    path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))

    axes[0].plot(hist_scnn["epoch"], hist_scnn["val_auc"], marker="o", ms=4, lw=1.8, label="SmallCNN Val AUC")
    axes[0].plot(hist_mnv3["epoch"], hist_mnv3["val_auc"], marker="s", ms=4, lw=2.0, label="MobileNetV3 Val AUC")
    axes[0].set_title("Convergence Validation AUC (Out-Of-Supplier)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("ROC-AUC")
    axes[0].set_ylim(0.45, 1.02)
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8.5)

    for label, p in preds_map.items():
        fpr, tpr, _ = roc_curve(y_te, p)
        auc = roc_auc_score(y_te, p)
        axes[1].plot(fpr, tpr, lw=1.9, label=f"{label} ({auc:.3f})")
    axes[1].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    axes[1].axvline(0.10, color="gray", ls=":", lw=1.2, label="Budget FPR=10%")
    axes[1].set_title("Courbes ROC (Test 2026 - Fournisseurs inedits)")
    axes[1].set_xlabel("FPR (Fausses alertes)")
    axes[1].set_ylabel("TPR (Fraudes detectees)")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=7.8, loc="lower right")

    x = np.arange(len(metrics_df))
    w = 0.36
    axes[2].bar(x - w / 2, metrics_df["recall_at_10fpr"] * 100, width=w, color="#c53030", label="Recall @ 10% FPR")
    axes[2].bar(x + w / 2, metrics_df["recall_at_20fpr"] * 100, width=w, color="#2b6cb0", label="Recall @ 20% FPR")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(metrics_df["model"], rotation=22, ha="right", fontsize=7.8)
    axes[2].set_ylim(0, 108)
    axes[2].set_ylabel("Fraudes captees (%)")
    axes[2].set_title("Efficacite triage Audit (plus haut = mieux)")
    axes[2].grid(axis="y", alpha=0.25)
    axes[2].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_gradcam_grid(vis_items: list[dict], path: Path) -> None:
    """Pick 2 examples per tamper type (highest-confidence TP + hardest/lowest-prob case)."""
    chosen = []
    for ttype in ("amount_splice", "clone_stamp", "recompressed_patch"):
        subset = sorted([v for v in vis_items if v["tamper_type"] == ttype], key=lambda d: d["prob"], reverse=True)
        if len(subset) >= 2:
            chosen.append(subset[0])
            chosen.append(subset[min(len(subset) - 1, len(subset) // 2)])
        elif subset:
            chosen.extend(subset)

    n = min(6, len(chosen))
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 8.6))
    for ax, item in zip(axes.flat, chosen[:n]):
        ax.imshow(item["img"])
        ax.imshow(item["cam"], cmap="jet", alpha=0.42, vmin=0.0, vmax=1.0)
        x0, y0, x1, y1 = item["bbox"]
        ax.add_patch(patches.Rectangle((x0, y0), x1 - x0, y1 - y0, lw=2.2, edgecolor="lime", facecolor="none"))
        tag = "HIT" if item["hit_tol16"] == 1 else "MISS"
        ax.set_title(f"{item['tamper_type']} | P={item['prob']:.2f} | {tag}\n({item['invoice_id']})", fontsize=9.2)
        ax.axis("off")
    fig.suptitle("Grad-CAM MobileNetV3 (Boite verte = Zone falsifiee reelle, Rouge = Focus reseau)", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(path, dpi=145)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 6. Main End-to-End Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    seed_everything(SEED)
    print("=== Projet 03 : Invoice Tampering Detection (MobileNetV3 + Grad-CAM) ===")
    print(f"Device: CPU | PyTorch: {torch.__version__} | Threads: {torch.get_num_threads()}")

    df_meta = generate_invoice_dataset()
    meta_path = PROC_DIR / "invoices_metadata.csv"
    df_meta.to_csv(meta_path, index=False)

    df_tr = df_meta[df_meta["split"] == "train"].reset_index(drop=True)
    df_va = df_meta[df_meta["split"] == "val"].reset_index(drop=True)
    df_te = df_meta[df_meta["split"] == "test"].reset_index(drop=True)

    print(
        f"Invoices generated: {len(df_meta)} | "
        f"Train: {len(df_tr)} ({df_tr['supplier_id'].nunique()} suppliers, tamper={df_tr['is_tampered'].mean():.1%}) | "
        f"Val: {len(df_va)} ({df_va['supplier_id'].nunique()} suppliers, tamper={df_va['is_tampered'].mean():.1%}) | "
        f"Test: {len(df_te)} ({df_te['supplier_id'].nunique()} suppliers, tamper={df_te['is_tampered'].mean():.1%})"
    )
    print("Hard negatives in Authentic:", df_meta[df_meta["is_tampered"] == 0]["hard_neg_type"].value_counts().to_dict())

    # Sample visual sanity check
    fig_samples = OUT_DIR / "01_sample_invoices_grid.png"
    plot_sample_invoices(df_meta, fig_samples)

    # ------------------------------------------------------------------
    # (A) Classical Forensics Feature Extraction (ELA + Local Sharpness)
    # ------------------------------------------------------------------
    print("\nExtracting classical ELA & sharpness forensics features...")
    def build_tab(part_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        g_list, f_list = [], []
        for fn in part_df["filename"].tolist():
            g, f = extract_forensics_features(IMG_DIR / fn, ela_quality=85)
            g_list.append(g)
            f_list.append(f)
        return np.stack(g_list), np.stack(f_list)

    Xg_tr, Xf_tr = build_tab(df_tr)
    Xg_va, Xf_va = build_tab(df_va)
    Xg_te, Xf_te = build_tab(df_te)

    y_tr = df_tr["is_tampered"].to_numpy(dtype=np.int64)
    y_va = df_va["is_tampered"].to_numpy(dtype=np.int64)
    y_te = df_te["is_tampered"].to_numpy(dtype=np.int64)

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    all_metrics: list[dict] = []

    # Baseline 1: Logistic Regression on global stats (scikit-learn 1.10 alpha param)
    lr_pipe = Pipeline([("sc", RobustScaler()), ("lr", LogisticRegression(alpha=2.0, max_iter=1000, random_state=SEED))])
    lr_pipe.fit(Xg_tr, y_tr)
    p_va_lr = lr_pipe.predict_proba(Xg_va)[:, 1]
    p_te_lr = lr_pipe.predict_proba(Xg_te)[:, 1]
    m_lr = evaluate_audit_model("Baseline_LogReg_GlobalELA", y_va, p_va_lr, y_te, p_te_lr)
    all_metrics.append(m_lr)
    with mlflow.start_run(run_name="Baseline_LogReg_GlobalELA"):
        mlflow.log_params({"model": "logreg_global_ela", "n_features": Xg_tr.shape[1]})
        mlflow.log_metrics({k: v for k, v in m_lr.items() if isinstance(v, (int, float))})

    # Baseline 2: XGBoost on spatial 8x8 ELA & local sharpness anomalies
    xgb_ela = xgb.XGBClassifier(
        n_estimators=400, learning_rate=0.04, max_depth=4, min_child_weight=5,
        subsample=0.85, colsample_bytree=0.85, reg_lambda=2.5,
        eval_metric="logloss", early_stopping_rounds=25, random_state=SEED, n_jobs=4,
    )
    xgb_ela.fit(Xf_tr, y_tr, eval_set=[(Xf_va, y_va)], verbose=False)
    p_va_xgb = xgb_ela.predict_proba(Xf_va)[:, 1]
    p_te_xgb = xgb_ela.predict_proba(Xf_te)[:, 1]
    m_xgb = evaluate_audit_model("Baseline_XGB_SpatialELA", y_va, p_va_xgb, y_te, p_te_xgb)
    all_metrics.append(m_xgb)
    with mlflow.start_run(run_name="Baseline_XGB_SpatialELA"):
        mlflow.log_params({"model": "xgb_spatial_ela", "n_features": Xf_tr.shape[1], "best_iter": int(xgb_ela.best_iteration)})
        mlflow.log_metrics({k: v for k, v in m_xgb.items() if isinstance(v, (int, float))})

    # ------------------------------------------------------------------
    # (B) PyTorch DataLoaders (Mild augmentations - keep tamper artifacts intact!)
    # ------------------------------------------------------------------
    train_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ColorJitter(brightness=0.05, contrast=0.05),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    tr_loader = DataLoader(InvoiceDataset(df_tr, IMG_DIR, train_tf), batch_size=32, shuffle=True, drop_last=(len(df_tr) % 32 == 1))
    va_loader = DataLoader(InvoiceDataset(df_va, IMG_DIR, eval_tf), batch_size=32, shuffle=False)
    te_loader = DataLoader(InvoiceDataset(df_te, IMG_DIR, eval_tf), batch_size=32, shuffle=False)

    # ------------------------------------------------------------------
    # (C) Model 3: SmallCNN from Scratch
    # ------------------------------------------------------------------
    print("\nTraining SmallCNN (from scratch)...")
    scnn = SmallAuditCNN()
    scnn_opt = torch.optim.AdamW(scnn.parameters(), lr=1.8e-3, weight_decay=1e-3)
    scnn_sched = torch.optim.lr_scheduler.ReduceLROnPlateau(scnn_opt, mode="min", factor=0.5, patience=2)
    scnn, hist_scnn, best_ep_scnn = train_cnn_pipeline(
        scnn, tr_loader, va_loader, y_va, scnn_opt, scnn_sched, max_epochs=12, patience=4, tag="SmallCNN"
    )
    p_va_scnn = predict_cnn_probs(scnn, va_loader)
    p_te_scnn = predict_cnn_probs(scnn, te_loader)
    m_scnn = evaluate_audit_model("PyTorch_SmallCNN_Scratch", y_va, p_va_scnn, y_te, p_te_scnn)
    all_metrics.append(m_scnn)
    with mlflow.start_run(run_name="PyTorch_SmallCNN_Scratch"):
        mlflow.log_params({"model": "small_cnn_scratch", "best_epoch": best_ep_scnn, "epochs_run": len(hist_scnn)})
        mlflow.log_metrics({k: v for k, v in m_scnn.items() if isinstance(v, (int, float))})

    # ------------------------------------------------------------------
    # (D) Model 4: MobileNetV3-Small Transfer Learning + Grad-CAM
    # ------------------------------------------------------------------
    print("\nTraining MobileNetV3-Small (Transfer Learning)...")
    mnv3, pretrained_ok = build_mobilenetv3_audit()
    backbone_params = [p for p in mnv3.features[5:].parameters() if p.requires_grad]
    head_params = list(mnv3.classifier.parameters())
    mnv3_opt = torch.optim.AdamW([
        {"params": backbone_params, "lr": 2.5e-4},
        {"params": head_params, "lr": 9.0e-4},
    ], weight_decay=2e-3)
    mnv3_sched = torch.optim.lr_scheduler.ReduceLROnPlateau(mnv3_opt, mode="min", factor=0.5, patience=2)

    mnv3, hist_mnv3, best_ep_mnv3 = train_cnn_pipeline(
        mnv3, tr_loader, va_loader, y_va, mnv3_opt, mnv3_sched, max_epochs=10, patience=3, tag="MobileNetV3"
    )
    torch.save(mnv3.state_dict(), OUT_DIR / "best_mobilenetv3_audit.pt")
    hist_mnv3.to_csv(OUT_DIR / "mobilenetv3_history.csv", index=False)

    p_va_mnv3 = predict_cnn_probs(mnv3, va_loader)
    p_te_mnv3 = predict_cnn_probs(mnv3, te_loader)
    m_mnv3 = evaluate_audit_model("PyTorch_MobileNetV3_TL", y_va, p_va_mnv3, y_te, p_te_mnv3)
    all_metrics.append(m_mnv3)
    with mlflow.start_run(run_name="PyTorch_MobileNetV3_TL"):
        mlflow.log_params({
            "model": "mobilenet_v3_small", "pretrained": pretrained_ok,
            "best_epoch": best_ep_mnv3, "epochs_run": len(hist_mnv3),
        })
        mlflow.log_metrics({k: v for k, v in m_mnv3.items() if isinstance(v, (int, float))})

    # Quantitative Grad-CAM Verification against ground-truth tamper bounding boxes
    print("\nComputing quantitative Grad-CAM audit localization on Test tampered invoices...")
    cam_df, vis_items = evaluate_gradcam_localization(mnv3, df_te, eval_tf, mnv3.features[-1])
    cam_df.to_csv(OUT_DIR / "gradcam_localization_metrics.csv", index=False)

    cam_summary = cam_df.groupby("tamper_type").agg(
        count=("invoice_id", "count"),
        mean_pred_prob=("pred_prob", "mean"),
        pointing_strict_pct=("hit_strict", lambda s: round(float(s.mean() * 100), 1)),
        pointing_tol16_pct=("hit_tol16", lambda s: round(float(s.mean() * 100), 1)),
        mean_iou_045=("iou_045", lambda s: round(float(s.mean()), 3)),
        energy_in_box_pct=("energy_in_box", lambda s: round(float(s.mean() * 100), 1)),
        box_area_pct=("box_area_frac", lambda s: round(float(s.mean() * 100), 1)),
    ).reset_index()

    metrics_df = pd.DataFrame(all_metrics)
    metrics_df.to_csv(OUT_DIR / "vision_model_comparison_oot.csv", index=False)

    # Save ranked Audit Triage Queue for Test set
    triage_df = df_te[["invoice_id", "supplier_id", "invoice_date", "amount_ttc_mad", "is_tampered", "tamper_type", "hard_neg_type"]].copy()
    triage_df["xgb_ela_prob"] = np.round(p_te_xgb, 4)
    triage_df["mobilenetv3_prob"] = np.round(p_te_mnv3, 4)
    triage_df = triage_df.sort_values("mobilenetv3_prob", ascending=False).reset_index(drop=True)
    triage_df.to_csv(OUT_DIR / "test_audit_triage_predictions.csv", index=False)

    fig_roc = OUT_DIR / "02_cnn_training_and_roc.png"
    fig_cam = OUT_DIR / "03_gradcam_audit_explanations.png"
    plot_training_and_roc(
        hist_scnn, hist_mnv3, y_te,
        {
            "LogReg_GlobalELA": p_te_lr,
            "XGB_SpatialELA": p_te_xgb,
            "SmallCNN_Scratch": p_te_scnn,
            "MobileNetV3_TL": p_te_mnv3,
        },
        metrics_df,
        fig_roc,
    )
    plot_gradcam_grid(vis_items, fig_cam)

    # Log summary & artifacts to MLflow
    with mlflow.start_run(run_name="Summary_Report_And_Plots"):
        mlflow.log_params({
            "pretrained_loaded": pretrained_ok,
            "best_mnv3_epoch": best_ep_mnv3,
            "gradcam_pointing_strict_pct": round(float(cam_df["hit_strict"].mean() * 100), 1),
            "gradcam_pointing_tol16_pct": round(float(cam_df["hit_tol16"].mean() * 100), 1),
            "gradcam_energy_in_box_pct": round(float(cam_df["energy_in_box"].mean() * 100), 1),
            "avg_gt_box_area_pct": round(float(cam_df["box_area_frac"].mean() * 100), 1),
        })
        for p in (OUT_DIR / "vision_model_comparison_oot.csv", OUT_DIR / "gradcam_localization_metrics.csv", fig_samples, fig_roc, fig_cam):
            mlflow.log_artifact(str(p))

    print("\n--- OOT Test Metrics Comparison (Out-Of-Supplier 2026) ---")
    print(metrics_df.to_string(index=False))
    print(f"\nMobileNetV3 pretrained={pretrained_ok} | Best epoch={best_ep_mnv3}/{len(hist_mnv3)}")
    print("\n--- Grad-CAM Quantitative Localization on Test Tampered Invoices ---")
    print(cam_summary.to_string(index=False))
    print(
        f"Overall Grad-CAM -> Strict Pointing: {cam_df['hit_strict'].mean()*100:.1f}% | "
        f"Tol-16px Pointing: {cam_df['hit_tol16'].mean()*100:.1f}% | "
        f"Energy in GT Box: {cam_df['energy_in_box'].mean()*100:.1f}% vs Avg Box Area: {cam_df['box_area_frac'].mean()*100:.1f}%"
    )
    print(f"\nMLflow runs logged to: {TRACKING_URI} (experiment: {EXPERIMENT_NAME})")
    print(f"Outputs saved in: {OUT_DIR}")


if __name__ == "__main__":
    main()
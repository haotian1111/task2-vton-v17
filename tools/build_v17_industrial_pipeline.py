from __future__ import annotations

import argparse
import json
import math
import shutil
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

from build_bonus_dualmodel_submission import (
    ClipEmbedder,
    compute_metrics,
    crop_box,
    detect_face_box,
    grayscale_ssim,
    histogram_similarity,
    load_rgb,
    load_rows,
    parse_extra_candidate_dirs,
    resolve_input_path,
    skin_ratio,
)
from build_bonus_safe_challenger_selector import (
    avg_preserve_ssim,
    garment_score,
    identity_score,
    print_detail_score,
    upper_edit_ssim,
)


ROOT_DIR = Path(__file__).resolve().parents[1]


DEFAULT_CANDIDATES = (
    ("v6_base", ROOT_DIR / "outputs" / "bonus_multicandidate_v6_submission"),
    ("flux2_seed1", ROOT_DIR / "outputs" / "flux2_klein_tryon_taskb_full"),
    ("flux2_seed2", ROOT_DIR / "outputs" / "flux2_klein_tryon_taskb_full_seed2"),
    ("fashn_v15", ROOT_DIR / "outputs" / "fashn_vton15_taskb"),
    ("fashn_v15_s20", ROOT_DIR / "outputs" / "fashn_vton15_taskb_s20"),
    ("fashn_v15_t50", ROOT_DIR / "outputs" / "fashn_vton15_taskb_t50"),
    ("fashn_full", ROOT_DIR / "outputs" / "fashn_person_taskb_full_multiseed_submission"),
    ("idm_final", ROOT_DIR / "outputs" / "idm_vton_taskb_zip_final_submission"),
    ("idm_multiseed", ROOT_DIR / "outputs" / "idm_vton_taskb_zip_multiseed_submission"),
)

PATCH_DONOR_LABELS = {
    "fashn_v15",
    "fashn_v15_s20",
    "fashn_v15_t50",
    "fashn_full",
    "idm_final",
    "idm_multiseed",
}

FACEFIX_LABELS = {
    "fashn_v15",
    "fashn_v15_s20",
    "fashn_v15_t50",
    "fashn_full",
    "idm_final",
    "idm_multiseed",
}


@dataclass(frozen=True)
class CandidateSpec:
    label: str
    path: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build V17 industrial-style VTO output from V16 plus FASHN/IDM/FLUX candidates. "
            "The selector is global and deterministic: each pair is scored with the same metrics, "
            "then optional face/torso repair variants compete against raw candidates."
        )
    )
    parser.add_argument("--manifest", default=str(ROOT_DIR / "manifests" / "taskb_zip.csv"))
    parser.add_argument(
        "--base-dir",
        default=str(ROOT_DIR / "outputs" / "bonus_safe_challenger_v16_flux_multiseed_submission"),
        help="Current best submission to protect. V17 only replaces it when a candidate passes safety gates.",
    )
    parser.add_argument(
        "--candidate-dir",
        action="append",
        default=[],
        help="Additional candidate directory as label=path. Can be repeated.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(ROOT_DIR / "outputs" / "bonus_industrial_v17_submission"),
    )
    parser.add_argument("--report-path", default=None)
    parser.add_argument("--compare-sheet", default=None)
    parser.add_argument("--candidate-sheet", default=None)
    parser.add_argument("--clip-model-id", default="openai/clip-vit-base-patch32")
    parser.add_argument("--resize", type=int, default=256)
    parser.add_argument("--replace-margin", type=float, default=0.035)
    parser.add_argument("--repair-margin", type=float, default=0.018)
    parser.add_argument("--patch-margin", type=float, default=0.070)
    parser.add_argument("--facefix-margin", type=float, default=0.085)
    parser.add_argument("--polish-margin", type=float, default=0.018)
    parser.add_argument("--raw-garment-gain", type=float, default=0.012)
    parser.add_argument("--raw-print-gain", type=float, default=0.035)
    parser.add_argument("--raw-transfer-gain", type=float, default=0.012)
    parser.add_argument("--identity-tolerance", type=float, default=0.115)
    parser.add_argument("--preserve-tolerance", type=float, default=0.125)
    parser.add_argument("--garment-tolerance", type=float, default=0.075)
    parser.add_argument("--print-tolerance", type=float, default=0.085)
    parser.add_argument("--zip-output", action="store_true")
    parser.add_argument(
        "--disable-repairs",
        action="store_true",
        help="Only compare raw model outputs; skip local face/torso/polish variants.",
    )
    return parser.parse_args()


def load_full_rgb(path: Path) -> np.ndarray:
    with Image.open(path).convert("RGB") as image:
        return np.asarray(image, dtype=np.uint8)


def save_rgb(array: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(array, 0, 255).astype(np.uint8)).save(path)


def resize_like(image: np.ndarray, reference: np.ndarray) -> np.ndarray:
    height, width = reference.shape[:2]
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_LANCZOS4)


def gaussian_soft_mask(mask: np.ndarray, blur_ratio: float = 0.035) -> np.ndarray:
    height, width = mask.shape
    sigma = max(2.0, min(height, width) * blur_ratio)
    blurred = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), sigmaX=sigma, sigmaY=sigma)
    return np.clip(blurred[..., None], 0.0, 1.0)


def soft_torso_mask(reference: np.ndarray) -> np.ndarray:
    height, width = reference.shape[:2]
    face_box = detect_face_box(reference.astype(np.float32))
    if face_box is None:
        top = int(height * 0.24)
        left = int(width * 0.13)
        right = int(width * 0.87)
    else:
        x, y, w, h = face_box
        top = min(height - 2, int(y + h * 0.78))
        shoulder = max(w * 2.25, width * 0.52)
        center = x + w / 2.0
        left = int(max(0, center - shoulder / 2.0))
        right = int(min(width, center + shoulder / 2.0))

    bottom = int(height * 0.86)
    if bottom <= top + 8:
        top = int(height * 0.25)
        bottom = int(height * 0.84)

    mask = np.zeros((height, width), dtype=np.float32)
    center_x = (left + right) / 2.0
    center_y = (top + bottom) / 2.0
    axes = (max(10, int((right - left) * 0.57)), max(10, int((bottom - top) * 0.58)))
    cv2.ellipse(mask, (int(center_x), int(center_y)), axes, 0, 0, 360, 1.0, -1)

    # Keep the upper neckline less aggressive; hard rectangular patches look cheap.
    taper = np.linspace(0.42, 1.0, max(1, bottom - top), dtype=np.float32)
    vertical = np.zeros((height, 1), dtype=np.float32)
    vertical[top:bottom, 0] = taper[: bottom - top]
    mask *= vertical
    return gaussian_soft_mask(mask)


def blend_torso_from_donor(base_image: np.ndarray, donor_image: np.ndarray) -> np.ndarray:
    donor = resize_like(donor_image, base_image)
    mask = soft_torso_mask(base_image)
    blended = base_image.astype(np.float32) * (1.0 - mask) + donor.astype(np.float32) * mask
    return np.clip(blended, 0, 255).astype(np.uint8)


def elliptical_face_mask(shape: tuple[int, int], blur_ratio: float = 0.08) -> np.ndarray:
    height, width = shape
    mask = np.zeros((height, width), dtype=np.float32)
    cv2.ellipse(
        mask,
        (width // 2, height // 2),
        (max(4, int(width * 0.48)), max(4, int(height * 0.50))),
        0,
        0,
        360,
        1.0,
        -1,
    )
    return gaussian_soft_mask(mask, blur_ratio=blur_ratio)


def blend_face_from_source(candidate_image: np.ndarray, source_image: np.ndarray) -> np.ndarray | None:
    candidate_box = detect_face_box(candidate_image.astype(np.float32))
    source_box = detect_face_box(source_image.astype(np.float32))
    if candidate_box is None or source_box is None:
        return None

    cx, cy, cw, ch = candidate_box
    sx, sy, sw, sh = source_box
    pad_cx = int(cw * 0.28)
    pad_cy = int(ch * 0.35)
    pad_sx = int(sw * 0.28)
    pad_sy = int(sh * 0.35)

    c_x1 = max(0, cx - pad_cx)
    c_y1 = max(0, cy - pad_cy)
    c_x2 = min(candidate_image.shape[1], cx + cw + pad_cx)
    c_y2 = min(candidate_image.shape[0], cy + ch + pad_cy)
    s_x1 = max(0, sx - pad_sx)
    s_y1 = max(0, sy - pad_sy)
    s_x2 = min(source_image.shape[1], sx + sw + pad_sx)
    s_y2 = min(source_image.shape[0], sy + sh + pad_sy)

    if c_x2 <= c_x1 + 8 or c_y2 <= c_y1 + 8 or s_x2 <= s_x1 + 8 or s_y2 <= s_y1 + 8:
        return None

    target_patch = candidate_image[c_y1:c_y2, c_x1:c_x2]
    source_patch = source_image[s_y1:s_y2, s_x1:s_x2]
    source_patch = cv2.resize(
        source_patch,
        (target_patch.shape[1], target_patch.shape[0]),
        interpolation=cv2.INTER_LANCZOS4,
    )
    mask = elliptical_face_mask(target_patch.shape[:2])
    out = candidate_image.astype(np.float32).copy()
    out[c_y1:c_y2, c_x1:c_x2] = target_patch.astype(np.float32) * (1.0 - mask) + source_patch.astype(np.float32) * mask
    return np.clip(out, 0, 255).astype(np.uint8)


def mild_polish(image: np.ndarray) -> np.ndarray:
    pil = Image.fromarray(image.astype(np.uint8))
    sharpened = pil.filter(ImageFilter.UnsharpMask(radius=1.15, percent=72, threshold=4))
    sharpened = ImageEnhance.Contrast(sharpened).enhance(1.035)
    sharpened = ImageEnhance.Color(sharpened).enhance(1.012)
    return np.asarray(sharpened, dtype=np.uint8)


def laplacian_sharpness(image: np.ndarray) -> float:
    gray = cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    value = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return 1.0 - math.exp(-value / 900.0)


def exposure_score(image: np.ndarray) -> float:
    gray = cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    mean = float(gray.mean())
    low_clip = float((gray < 0.025).mean())
    high_clip = float((gray > 0.975).mean())
    mean_score = math.exp(-8.0 * abs(mean - 0.48))
    clip_score = math.exp(-4.5 * (low_clip + high_clip))
    return float(0.62 * mean_score + 0.38 * clip_score)


def face_detect_score(image: np.ndarray) -> float:
    box = detect_face_box(image.astype(np.float32))
    if box is None:
        return 0.72
    _, _, w, h = box
    area = (w * h) / max(1, image.shape[0] * image.shape[1])
    if 0.006 <= area <= 0.25:
        return 1.0
    return float(math.exp(-8.0 * min(abs(area - 0.006), abs(area - 0.25))))


def skin_guard(image: np.ndarray) -> float:
    upper = crop_box(image.astype(np.float32), (0.06, 0.04, 0.94, 0.84))
    ratio = skin_ratio(upper)
    if 0.015 <= ratio <= 0.36:
        return 1.0
    return float(math.exp(-5.0 * min(abs(ratio - 0.015), abs(ratio - 0.36))))


def original_garment_reference_score(
    output_name: str,
    person_image: np.ndarray,
    cloth_image: np.ndarray,
    clip_embedder: ClipEmbedder,
) -> float:
    metrics = compute_metrics(
        output_name,
        "original_person",
        person_image,
        cloth_image,
        person_image,
        clip_embedder,
    )
    return garment_score(metrics)


def quality_dict(
    output_name: str,
    label: str,
    output_image: np.ndarray,
    cloth_image: np.ndarray,
    person_image: np.ndarray,
    original_garment: float,
    clip_embedder: ClipEmbedder,
) -> dict[str, float]:
    metrics = compute_metrics(output_name, label, output_image, cloth_image, person_image, clip_embedder)
    garment = garment_score(metrics)
    identity = identity_score(metrics)
    preserve = avg_preserve_ssim(output_image, person_image)
    full_ssim = grayscale_ssim(output_image, person_image)
    edit_ssim = upper_edit_ssim(output_image, person_image)
    print_detail = print_detail_score(output_image, cloth_image)
    transfer_gain = garment - original_garment
    sharp = laplacian_sharpness(output_image)
    exposure = exposure_score(output_image)
    face_ok = face_detect_score(output_image)
    guard = skin_guard(output_image)

    if edit_ssim > 0.970 and transfer_gain < 0.035:
        unchanged_penalty = 0.28
    elif edit_ssim > 0.945 and transfer_gain < 0.010:
        unchanged_penalty = 0.12
    else:
        unchanged_penalty = 0.0

    if transfer_gain >= 0.12:
        transfer_bonus = 0.12
    elif transfer_gain >= 0.04:
        transfer_bonus = 0.06
    else:
        transfer_bonus = 0.0

    aesthetic = 0.48 * sharp + 0.32 * exposure + 0.20 * face_ok
    total = (
        1.34 * garment
        + 1.03 * identity
        + 0.50 * preserve
        + 0.16 * full_ssim
        + 0.44 * print_detail
        + 0.28 * aesthetic
        + 0.20 * guard
        + 0.42 * transfer_gain
        + transfer_bonus
        - unchanged_penalty
    )

    result = {
        "industrial_total": float(total),
        "garment_score": float(garment),
        "identity_score": float(identity),
        "preserve_ssim": float(preserve),
        "full_ssim": float(full_ssim),
        "upper_edit_ssim": float(edit_ssim),
        "print_detail_score": float(print_detail),
        "transfer_gain": float(transfer_gain),
        "sharpness": float(sharp),
        "exposure": float(exposure),
        "face_detect_score": float(face_ok),
        "skin_guard": float(guard),
        "aesthetic_score": float(aesthetic),
        "unchanged_penalty": float(unchanged_penalty),
        "transfer_bonus": float(transfer_bonus),
    }
    result.update({f"raw_{key}": float(value) for key, value in metrics.items()})
    return result


def passes_v17_gate(
    candidate: dict[str, float],
    base: dict[str, float],
    label: str,
    args: argparse.Namespace,
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if label.startswith("patch_"):
        margin = args.patch_margin
    elif label.startswith("facefix_"):
        margin = args.facefix_margin
    elif label.startswith("polish_"):
        margin = args.polish_margin
    else:
        margin = args.replace_margin
    if candidate["industrial_total"] < base["industrial_total"] + margin:
        reasons.append("insufficient_total_margin")
    if not label.startswith(("patch_", "facefix_", "polish_")):
        has_vto_value_gain = (
            candidate["garment_score"] >= base["garment_score"] + args.raw_garment_gain
            or candidate["print_detail_score"] >= base["print_detail_score"] + args.raw_print_gain
            or candidate["transfer_gain"] >= base["transfer_gain"] + args.raw_transfer_gain
        )
        if not has_vto_value_gain:
            reasons.append("insufficient_garment_or_detail_gain")
    if candidate["identity_score"] < base["identity_score"] - args.identity_tolerance:
        reasons.append("identity_drop")
    if candidate["preserve_ssim"] < base["preserve_ssim"] - args.preserve_tolerance:
        reasons.append("preservation_drop")
    if candidate["garment_score"] < base["garment_score"] - args.garment_tolerance:
        reasons.append("garment_drop")
    if candidate["print_detail_score"] < base["print_detail_score"] - args.print_tolerance:
        reasons.append("print_detail_drop")
    if candidate["skin_guard"] < 0.58:
        reasons.append("skin_artifact_guard")
    if candidate["face_detect_score"] < 0.70:
        reasons.append("face_detection_guard")
    if (
        candidate["upper_edit_ssim"] > 0.972
        and candidate["transfer_gain"] <= max(base["transfer_gain"] + 0.020, 0.040)
    ):
        reasons.append("near_unchanged_upper_body")
    return len(reasons) == 0, reasons


def make_candidate_specs(extra_dirs: list[str]) -> list[CandidateSpec]:
    specs = [CandidateSpec("v16_base", Path(""))]
    for label, path in DEFAULT_CANDIDATES:
        if path.exists():
            specs.append(CandidateSpec(label, path))
    for label, path in parse_extra_candidate_dirs(extra_dirs):
        specs.append(CandidateSpec(label, path))
    seen: set[str] = set()
    unique: list[CandidateSpec] = []
    for spec in specs:
        label = spec.label
        if label in seen:
            suffix = 2
            while f"{label}_{suffix}" in seen:
                suffix += 1
            label = f"{label}_{suffix}"
        seen.add(label)
        unique.append(CandidateSpec(label, spec.path))
    return unique


def maybe_write_variant(
    variants_dir: Path,
    output_name: str,
    label: str,
    image: np.ndarray | None,
) -> Path | None:
    if image is None:
        return None
    safe_label = label.replace("/", "_").replace("\\", "_").replace(":", "_")
    path = variants_dir / safe_label / output_name
    save_rgb(image, path)
    return path


def open_panel(path: Path | None, size: tuple[int, int], placeholder: str) -> Image.Image:
    if path is not None and path.exists():
        image = Image.open(path).convert("RGB")
        image.thumbnail(size, Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", size, "white")
        offset = ((size[0] - image.width) // 2, (size[1] - image.height) // 2)
        canvas.paste(image, offset)
        return canvas
    canvas = Image.new("RGB", size, (245, 245, 245))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    bbox = draw.multiline_textbbox((0, 0), placeholder, font=font, align="center")
    x = (size[0] - (bbox[2] - bbox[0])) / 2
    y = (size[1] - (bbox[3] - bbox[1])) / 2
    draw.multiline_text((x, y), placeholder, fill=(90, 90, 90), font=font, align="center")
    return canvas


def build_v17_compare_sheet(
    rows: list[dict[str, str]],
    base_dir: Path,
    output_dir: Path,
    report_rows: list[dict[str, object]],
    compare_path: Path,
) -> None:
    compare_path.parent.mkdir(parents=True, exist_ok=True)
    headers = ["Person", "Cloth", "V16", "V17 selected"]
    font = ImageFont.load_default()
    cell_w, cell_h = 240, 300
    margin, gutter = 18, 12
    header_h, row_label_h = 28, 38
    width = margin * 2 + len(headers) * cell_w + (len(headers) - 1) * gutter
    height = margin * 2 + header_h + len(rows) * (row_label_h + cell_h + gutter)
    sheet = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(sheet)

    for index, header in enumerate(headers):
        x = margin + index * (cell_w + gutter)
        draw.text((x, margin), header, fill="black", font=font)

    report_by_name = {str(item["output_name"]): item for item in report_rows}
    y = margin + header_h
    for row in rows:
        output_name = row["output_name"]
        report = report_by_name[output_name]
        chosen = str(report["chosen_model"])
        base_total = float(report["base_quality"]["industrial_total"])
        chosen_total = float(report["chosen_quality"]["industrial_total"])
        label = f"{row['pair_id']} | {chosen} | delta {chosen_total - base_total:+.3f}"
        draw.text((margin, y), label, fill="black", font=font)
        panel_y = y + 18
        panels = [
            open_panel(resolve_input_path(row["person_path"]), (cell_w, cell_h), "missing\nperson"),
            open_panel(resolve_input_path(row["cloth_path"]), (cell_w, cell_h), "missing\ncloth"),
            open_panel(base_dir / output_name, (cell_w, cell_h), "missing\nV16"),
            open_panel(output_dir / output_name, (cell_w, cell_h), "missing\nV17"),
        ]
        for index, panel in enumerate(panels):
            x = margin + index * (cell_w + gutter)
            sheet.paste(panel, (x, panel_y))
            draw.rectangle([x, panel_y, x + cell_w - 1, panel_y + cell_h - 1], outline=(210, 210, 210))
        y += row_label_h + cell_h + gutter
    sheet.save(compare_path)


def build_candidate_sheet(
    rows: list[dict[str, str]],
    report_rows: list[dict[str, object]],
    candidate_path: Path,
) -> None:
    candidate_path.parent.mkdir(parents=True, exist_ok=True)
    headers = ["Person", "Cloth", "V16", "Best Raw", "Best Repair", "V17"]
    font = ImageFont.load_default()
    cell_w, cell_h = 210, 270
    margin, gutter = 16, 10
    header_h, row_label_h = 26, 38
    width = margin * 2 + len(headers) * cell_w + (len(headers) - 1) * gutter
    height = margin * 2 + header_h + len(rows) * (row_label_h + cell_h + gutter)
    sheet = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(sheet)
    for index, header in enumerate(headers):
        x = margin + index * (cell_w + gutter)
        draw.text((x, margin), header, fill="black", font=font)
    report_by_name = {str(item["output_name"]): item for item in report_rows}
    y = margin + header_h
    for row in rows:
        report = report_by_name[row["output_name"]]
        candidates = report["candidates"]
        raw_items = [
            item for item in candidates.values()
            if not str(item["label"]).startswith(("patch_", "facefix_", "polish_"))
        ]
        repair_items = [
            item for item in candidates.values()
            if str(item["label"]).startswith(("patch_", "facefix_", "polish_"))
        ]
        best_raw = max(raw_items, key=lambda item: float(item["quality"]["industrial_total"])) if raw_items else None
        best_repair = max(repair_items, key=lambda item: float(item["quality"]["industrial_total"])) if repair_items else None
        label = f"{row['pair_id']} | selected: {report['chosen_model']}"
        draw.text((margin, y), label, fill="black", font=font)
        panel_y = y + 18
        panels = [
            open_panel(resolve_input_path(row["person_path"]), (cell_w, cell_h), "missing\nperson"),
            open_panel(resolve_input_path(row["cloth_path"]), (cell_w, cell_h), "missing\ncloth"),
            open_panel(Path(str(candidates["v16_base"]["path"])), (cell_w, cell_h), "missing\nV16"),
            open_panel(Path(str(best_raw["path"])) if best_raw else None, (cell_w, cell_h), "missing\nraw"),
            open_panel(Path(str(best_repair["path"])) if best_repair else None, (cell_w, cell_h), "missing\nrepair"),
            open_panel(Path(str(report["chosen_path"])), (cell_w, cell_h), "missing\nV17"),
        ]
        for index, panel in enumerate(panels):
            x = margin + index * (cell_w + gutter)
            sheet.paste(panel, (x, panel_y))
            draw.rectangle([x, panel_y, x + cell_w - 1, panel_y + cell_h - 1], outline=(210, 210, 210))
        y += row_label_h + cell_h + gutter
    sheet.save(candidate_path)


def export_selected(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def main() -> None:
    args = parse_args()
    manifest_path = Path(args.manifest)
    base_dir = Path(args.base_dir)
    output_dir = Path(args.output_dir)
    report_path = Path(args.report_path) if args.report_path else output_dir / "_v17_industrial_report.json"
    compare_path = (
        Path(args.compare_sheet)
        if args.compare_sheet
        else output_dir.parent / f"{output_dir.name}_compare_vs_v16.png"
    )
    candidate_sheet_path = (
        Path(args.candidate_sheet)
        if args.candidate_sheet
        else output_dir.parent / f"{output_dir.name}_candidate_sheet.png"
    )
    variants_dir = output_dir.parent / f"{output_dir.name}_variants"
    output_dir.mkdir(parents=True, exist_ok=True)
    variants_dir.mkdir(parents=True, exist_ok=True)

    rows = load_rows(manifest_path)
    clip_embedder = ClipEmbedder(args.clip_model_id)
    candidate_specs = make_candidate_specs(args.candidate_dir)

    report_rows: list[dict[str, object]] = []
    chosen_counts: dict[str, int] = {spec.label: 0 for spec in candidate_specs}

    for row in rows:
        output_name = row["output_name"]
        person_image = load_rgb(resolve_input_path(row["person_path"]), args.resize)
        cloth_image = load_rgb(resolve_input_path(row["cloth_path"]), args.resize)
        original_garment = original_garment_reference_score(output_name, person_image, cloth_image, clip_embedder)

        base_path = base_dir / output_name
        if not base_path.exists():
            raise FileNotFoundError(f"missing V16 base output: {base_path}")

        base_full = load_full_rgb(base_path)
        base_eval = load_rgb(base_path, args.resize)
        candidate_records: dict[str, dict[str, object]] = {}

        def add_candidate(label: str, path: Path) -> None:
            if not path.exists():
                return
            output_eval = load_rgb(path, args.resize)
            quality = quality_dict(
                output_name,
                label,
                output_eval,
                cloth_image,
                person_image,
                original_garment,
                clip_embedder,
            )
            candidate_records[label] = {
                "label": label,
                "path": str(path),
                "quality": quality,
                "accepted": label == "v16_base",
                "rejection_reasons": [],
            }

        add_candidate("v16_base", base_path)
        for spec in candidate_specs:
            if spec.label == "v16_base":
                continue
            add_candidate(spec.label, spec.path / output_name)

        if not args.disable_repairs:
            polish_path = maybe_write_variant(variants_dir, output_name, "polish_v16_base", mild_polish(base_full))
            if polish_path is not None:
                add_candidate("polish_v16_base", polish_path)

            for spec in candidate_specs:
                if spec.label == "v16_base" or not spec.path:
                    continue
                raw_path = spec.path / output_name
                if not raw_path.exists():
                    continue
                donor_full = load_full_rgb(raw_path)
                if spec.label in PATCH_DONOR_LABELS:
                    patch_path = maybe_write_variant(
                        variants_dir,
                        output_name,
                        f"patch_{spec.label}_onto_v16",
                        blend_torso_from_donor(base_full, donor_full),
                    )
                    if patch_path is not None:
                        add_candidate(f"patch_{spec.label}_onto_v16", patch_path)
                if spec.label in FACEFIX_LABELS:
                    facefix = blend_face_from_source(donor_full, base_full)
                    facefix_path = maybe_write_variant(
                        variants_dir,
                        output_name,
                        f"facefix_{spec.label}_with_v16",
                        facefix,
                    )
                    if facefix_path is not None:
                        add_candidate(f"facefix_{spec.label}_with_v16", facefix_path)

        base_quality = candidate_records["v16_base"]["quality"]
        accepted: list[tuple[str, float]] = [("v16_base", float(base_quality["industrial_total"]))]
        for label, record in candidate_records.items():
            if label == "v16_base":
                continue
            accepted_flag, reasons = passes_v17_gate(record["quality"], base_quality, label, args)
            record["accepted"] = accepted_flag
            record["rejection_reasons"] = reasons
            if accepted_flag:
                accepted.append((label, float(record["quality"]["industrial_total"])))

        chosen_model = max(accepted, key=lambda item: item[1])[0]
        chosen_record = candidate_records[chosen_model]
        chosen_path = Path(str(chosen_record["path"]))
        export_selected(chosen_path, output_dir / output_name)
        chosen_counts[chosen_model] = chosen_counts.get(chosen_model, 0) + 1

        best_label = max(
            candidate_records,
            key=lambda label: float(candidate_records[label]["quality"]["industrial_total"]),
        )
        report_item = {
            "output_name": output_name,
            "pair_id": row["pair_id"],
            "chosen_model": chosen_model,
            "chosen_path": str(chosen_path),
            "chosen_quality": chosen_record["quality"],
            "base_quality": base_quality,
            "best_model": best_label,
            "best_score": float(candidate_records[best_label]["quality"]["industrial_total"]),
            "original_garment_score": original_garment,
            "candidate_scores": {
                label: float(record["quality"]["industrial_total"])
                for label, record in candidate_records.items()
            },
            "candidates": candidate_records,
        }
        report_rows.append(report_item)
        print(
            f"{output_name}: {chosen_model} | "
            f"v16={base_quality['industrial_total']:.4f} | "
            f"chosen={chosen_record['quality']['industrial_total']:.4f} | "
            f"best={best_label}:{candidate_records[best_label]['quality']['industrial_total']:.4f}"
        )

    report = {
        "manifest": str(manifest_path),
        "base_dir": str(base_dir),
        "output_dir": str(output_dir),
        "variants_dir": str(variants_dir),
        "candidate_dirs": {
            spec.label: str(spec.path)
            for spec in candidate_specs
            if spec.label != "v16_base"
        },
        "thresholds": {
            "replace_margin": args.replace_margin,
            "repair_margin": args.repair_margin,
            "patch_margin": args.patch_margin,
            "facefix_margin": args.facefix_margin,
            "polish_margin": args.polish_margin,
            "raw_garment_gain": args.raw_garment_gain,
            "raw_print_gain": args.raw_print_gain,
            "raw_transfer_gain": args.raw_transfer_gain,
            "identity_tolerance": args.identity_tolerance,
            "preserve_tolerance": args.preserve_tolerance,
            "garment_tolerance": args.garment_tolerance,
            "print_tolerance": args.print_tolerance,
        },
        "chosen_counts": chosen_counts,
        "selections": report_rows,
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    build_v17_compare_sheet(rows, base_dir, output_dir, report_rows, compare_path)
    build_candidate_sheet(rows, report_rows, candidate_sheet_path)

    zip_path = None
    if args.zip_output:
        zip_path = shutil.make_archive(str(output_dir), "zip", root_dir=output_dir)

    print(f"output_dir: {output_dir}")
    print(f"report: {report_path}")
    print(f"compare_sheet: {compare_path}")
    print(f"candidate_sheet: {candidate_sheet_path}")
    if zip_path:
        print(f"zip: {zip_path}")
    print(f"chosen_counts: {chosen_counts}")


if __name__ == "__main__":
    main()

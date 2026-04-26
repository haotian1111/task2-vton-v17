from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from build_bonus_dualmodel_submission import (
    ClipEmbedder,
    compute_metrics,
    crop_box,
    grayscale_ssim,
    load_rgb,
    load_rows,
    parse_extra_candidate_dirs,
    resolve_input_path,
    skin_ratio,
)


ROOT_DIR = Path(__file__).resolve().parents[1]
UPPER_EDIT_BOX = (0.18, 0.10, 0.82, 0.68)
PRINT_OUTPUT_BOX = (0.24, 0.36, 0.76, 0.76)
PRINT_CLOTH_BOX = (0.24, 0.26, 0.76, 0.74)
PRESERVE_BOXES = (
    (0.00, 0.00, 1.00, 0.16),
    (0.00, 0.16, 0.18, 1.00),
    (0.82, 0.16, 1.00, 1.00),
    (0.00, 0.76, 1.00, 1.00),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Use a conservative challenger gate on top of the v6 bonus submission. "
            "Experimental models replace v6 only when they improve garment transfer "
            "without materially damaging identity, background, or composition."
        )
    )
    parser.add_argument("--manifest", default=str(ROOT_DIR / "manifests" / "taskb_zip.csv"))
    parser.add_argument(
        "--base-dir",
        default=str(ROOT_DIR / "outputs" / "bonus_multicandidate_v6_submission"),
        help="Strong baseline submission directory to protect.",
    )
    parser.add_argument(
        "--challenger-dir",
        action="append",
        default=[],
        help="Candidate directory as label=path. Can be repeated.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(ROOT_DIR / "outputs" / "bonus_safe_challenger_v10_submission"),
    )
    parser.add_argument("--report-path", default=None)
    parser.add_argument("--compare-sheet", default=None)
    parser.add_argument("--clip-model-id", default="openai/clip-vit-base-patch32")
    parser.add_argument("--resize", type=int, default=256)
    parser.add_argument(
        "--replace-margin",
        type=float,
        default=0.070,
        help="Minimum safe-total improvement over v6 required before replacing.",
    )
    parser.add_argument(
        "--garment-tolerance",
        type=float,
        default=0.035,
        help="Allowed garment-score drop versus v6. Lower is stricter.",
    )
    parser.add_argument(
        "--transfer-tolerance",
        type=float,
        default=0.030,
        help="Allowed transfer-gain drop versus v6. Helps reject unchanged images.",
    )
    parser.add_argument(
        "--identity-tolerance",
        type=float,
        default=0.080,
        help="Allowed identity-score drop versus v6.",
    )
    parser.add_argument(
        "--preserve-tolerance",
        type=float,
        default=0.090,
        help="Allowed non-clothing preservation drop versus v6.",
    )
    parser.add_argument(
        "--print-tolerance",
        type=float,
        default=0.045,
        help="Allowed print/logo detail drop versus v6.",
    )
    parser.add_argument(
        "--unchanged-ssim-tolerance",
        type=float,
        default=0.018,
        help="Reject challengers that are more unchanged than v6 without transfer gain.",
    )
    parser.add_argument(
        "--max-unchanged-ssim",
        type=float,
        default=0.965,
        help="Reject nearly unchanged upper-body edits unless transfer gain is clearly better.",
    )
    parser.add_argument(
        "--zip-output",
        action="store_true",
        help="Also write <output-dir>.zip for submission.",
    )
    return parser.parse_args()


def garment_score(metrics: dict[str, float]) -> float:
    return (
        0.40 * metrics["garment_clip"]
        + 1.10 * metrics["garment_hist"]
        + 0.75 * metrics["garment_skin"]
    )


def identity_score(metrics: dict[str, float]) -> float:
    return (
        0.30 * metrics["face_clip"]
        + 0.55 * metrics["face_hist"]
        + 0.80 * metrics["face_ssim"]
        + 0.20 * metrics["upper_clip"]
    )


def avg_preserve_ssim(output_image: np.ndarray, person_image: np.ndarray) -> float:
    values = []
    for box in PRESERVE_BOXES:
        values.append(grayscale_ssim(crop_box(output_image, box), crop_box(person_image, box)))
    return float(np.mean(values))


def upper_edit_ssim(output_image: np.ndarray, person_image: np.ndarray) -> float:
    return grayscale_ssim(crop_box(output_image, UPPER_EDIT_BOX), crop_box(person_image, UPPER_EDIT_BOX))


def skin_guard(output_image: np.ndarray) -> float:
    upper = crop_box(output_image, (0.08, 0.05, 0.92, 0.82))
    ratio = skin_ratio(upper)
    if 0.02 <= ratio <= 0.34:
        return 1.0
    return float(math.exp(-5.0 * min(abs(ratio - 0.02), abs(ratio - 0.34))))


def edge_density(image: np.ndarray) -> float:
    uint8 = np.clip(image, 0, 255).astype(np.uint8)
    gray = cv2.cvtColor(uint8, cv2.COLOR_RGB2GRAY)
    gray = cv2.equalizeHist(gray)
    edges = cv2.Canny(gray, threshold1=70, threshold2=150)
    return float((edges > 0).mean())


def contrast_density(image: np.ndarray) -> float:
    uint8 = np.clip(image, 0, 255).astype(np.uint8)
    gray = cv2.cvtColor(uint8, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (0, 0), sigmaX=3.0)
    high_freq = cv2.absdiff(gray, blur)
    return float((high_freq > 24).mean())


def ratio_similarity(value_a: float, value_b: float) -> float:
    if value_a <= 1e-6 and value_b <= 1e-6:
        return 1.0
    return float(min(value_a, value_b) / max(value_a, value_b, 1e-6))


def print_detail_score(output_image: np.ndarray, cloth_image: np.ndarray) -> float:
    output_crop = crop_box(output_image, PRINT_OUTPUT_BOX)
    cloth_crop = crop_box(cloth_image, PRINT_CLOTH_BOX)
    cloth_edge = edge_density(cloth_crop)
    cloth_contrast = contrast_density(cloth_crop)

    # Plain garments should not be penalized for lacking high-frequency details.
    if cloth_edge < 0.030 and cloth_contrast < 0.035:
        return 1.0

    output_edge = edge_density(output_crop)
    output_contrast = contrast_density(output_crop)
    edge_score = ratio_similarity(output_edge, cloth_edge)
    contrast_score = ratio_similarity(output_contrast, cloth_contrast)
    detail_presence = min(1.0, 0.5 * (output_edge / max(cloth_edge, 1e-6)) + 0.5 * (output_contrast / max(cloth_contrast, 1e-6)))
    return float(0.42 * edge_score + 0.38 * contrast_score + 0.20 * detail_presence)


def candidate_quality(
    metrics: dict[str, float],
    output_image: np.ndarray,
    person_image: np.ndarray,
    cloth_image: np.ndarray,
    original_garment_score: float,
) -> dict[str, float]:
    garment = garment_score(metrics)
    identity = identity_score(metrics)
    preserve = avg_preserve_ssim(output_image, person_image)
    full_ssim = grayscale_ssim(output_image, person_image)
    guard = skin_guard(output_image)
    print_detail = print_detail_score(output_image, cloth_image)
    transfer_gain = garment - original_garment_score
    edit_ssim = upper_edit_ssim(output_image, person_image)

    total = (
        1.30 * garment
        + 0.95 * identity
        + 0.40 * preserve
        + 0.12 * full_ssim
        + 0.20 * guard
        + 0.38 * print_detail
        + 0.35 * transfer_gain
    )
    return {
        "safe_total": float(total),
        "garment_score": float(garment),
        "identity_score": float(identity),
        "preserve_ssim": float(preserve),
        "full_ssim": float(full_ssim),
        "skin_guard": float(guard),
        "print_detail_score": float(print_detail),
        "transfer_gain": float(transfer_gain),
        "upper_edit_ssim": float(edit_ssim),
    }


def passes_gate(
    challenger: dict[str, float],
    base: dict[str, float],
    args: argparse.Namespace,
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if challenger["safe_total"] < base["safe_total"] + args.replace_margin:
        reasons.append("insufficient_total_margin")
    if challenger["garment_score"] < base["garment_score"] - args.garment_tolerance:
        reasons.append("garment_drop")
    if challenger["transfer_gain"] < base["transfer_gain"] - args.transfer_tolerance:
        reasons.append("transfer_gain_drop")
    if challenger["identity_score"] < base["identity_score"] - args.identity_tolerance:
        reasons.append("identity_drop")
    if challenger["preserve_ssim"] < base["preserve_ssim"] - args.preserve_tolerance:
        reasons.append("preservation_drop")
    if challenger["print_detail_score"] < base["print_detail_score"] - args.print_tolerance:
        reasons.append("print_detail_drop")
    if (
        challenger["upper_edit_ssim"] > base["upper_edit_ssim"] + args.unchanged_ssim_tolerance
        and challenger["transfer_gain"] <= base["transfer_gain"] + args.transfer_tolerance
    ):
        reasons.append("insufficient_visible_edit")
    if (
        challenger["upper_edit_ssim"] > args.max_unchanged_ssim
        and challenger["transfer_gain"] <= max(base["transfer_gain"] + args.transfer_tolerance, 0.035)
    ):
        reasons.append("near_unchanged_upper_body")
    if challenger["skin_guard"] < 0.55:
        reasons.append("skin_artifact_guard")
    return len(reasons) == 0, reasons


def export_image(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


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
    draw.multiline_text((x, y), placeholder, fill=(80, 80, 80), font=font, align="center")
    return canvas


def build_compare_sheet(
    rows: list[dict[str, str]],
    base_dir: Path,
    output_dir: Path,
    report_rows: list[dict[str, object]],
    compare_path: Path,
) -> None:
    compare_path.parent.mkdir(parents=True, exist_ok=True)
    headers = ["Person", "Cloth", "v6 base", "v10 selected"]
    font = ImageFont.load_default()
    cell_w, cell_h = 220, 286
    margin, gutter = 18, 12
    header_h, row_label_h = 26, 36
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
        chosen = str(report_by_name[output_name]["chosen_model"])
        label = f"{row['pair_id']} | selected: {chosen}"
        draw.text((margin, y), label, fill="black", font=font)
        panel_y = y + 18
        panels = [
            open_panel(resolve_input_path(row["person_path"]), (cell_w, cell_h), "missing\nperson"),
            open_panel(resolve_input_path(row["cloth_path"]), (cell_w, cell_h), "missing\ncloth"),
            open_panel(base_dir / output_name, (cell_w, cell_h), "missing\nv6"),
            open_panel(output_dir / output_name, (cell_w, cell_h), "missing\nv10"),
        ]
        for index, panel in enumerate(panels):
            x = margin + index * (cell_w + gutter)
            sheet.paste(panel, (x, panel_y))
            draw.rectangle([x, panel_y, x + cell_w - 1, panel_y + cell_h - 1], outline=(210, 210, 210))
        y += row_label_h + cell_h + gutter

    sheet.save(compare_path)


def main() -> None:
    args = parse_args()
    manifest_path = Path(args.manifest)
    base_dir = Path(args.base_dir)
    output_dir = Path(args.output_dir)
    report_path = Path(args.report_path) if args.report_path else output_dir / "_safe_challenger_report.json"
    compare_path = (
        Path(args.compare_sheet)
        if args.compare_sheet
        else output_dir.parent / f"{output_dir.name}_compare_vs_v6.png"
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    rows = load_rows(manifest_path)
    clip_embedder = ClipEmbedder(args.clip_model_id)
    challenger_specs = parse_extra_candidate_dirs(args.challenger_dir)
    if not challenger_specs:
        raise ValueError("At least one --challenger-dir is required.")

    report_rows: list[dict[str, object]] = []
    chosen_counts: dict[str, int] = {"v6_base": 0}
    chosen_counts.update({label: 0 for label, _ in challenger_specs})

    for row in rows:
        output_name = row["output_name"]
        person_image = load_rgb(resolve_input_path(row["person_path"]), args.resize)
        cloth_image = load_rgb(resolve_input_path(row["cloth_path"]), args.resize)
        original_metrics = compute_metrics(
            output_name,
            "original_person",
            person_image,
            cloth_image,
            person_image,
            clip_embedder,
        )
        original_garment = garment_score(original_metrics)

        base_path = base_dir / output_name
        if not base_path.exists():
            raise FileNotFoundError(f"missing base output: {base_path}")
        base_image = load_rgb(base_path, args.resize)
        base_metrics = compute_metrics(output_name, "v6_base", base_image, cloth_image, person_image, clip_embedder)
        base_quality = candidate_quality(base_metrics, base_image, person_image, cloth_image, original_garment)

        candidates: dict[str, dict[str, object]] = {
            "v6_base": {
                "path": str(base_path),
                "metrics": base_metrics,
                "quality": base_quality,
                "accepted": True,
                "rejection_reasons": [],
            }
        }

        accepted_challengers: list[tuple[str, float]] = []
        for label, candidate_dir in challenger_specs:
            candidate_path = candidate_dir / output_name
            if not candidate_path.exists():
                candidates[label] = {
                    "path": str(candidate_path),
                    "missing": True,
                    "accepted": False,
                    "rejection_reasons": ["missing_output"],
                }
                continue
            candidate_image = load_rgb(candidate_path, args.resize)
            metrics = compute_metrics(output_name, label, candidate_image, cloth_image, person_image, clip_embedder)
            quality = candidate_quality(metrics, candidate_image, person_image, cloth_image, original_garment)
            accepted, reasons = passes_gate(quality, base_quality, args)
            candidates[label] = {
                "path": str(candidate_path),
                "metrics": metrics,
                "quality": quality,
                "accepted": accepted,
                "rejection_reasons": reasons,
            }
            if accepted:
                accepted_challengers.append((label, quality["safe_total"]))

        chosen_model = "v6_base"
        chosen_path = base_path
        if accepted_challengers:
            chosen_model = max(accepted_challengers, key=lambda item: item[1])[0]
            chosen_path = Path(str(candidates[chosen_model]["path"]))

        export_image(chosen_path, output_dir / output_name)
        chosen_counts[chosen_model] += 1
        candidate_scores = {
            label: float(data["quality"]["safe_total"])
            for label, data in candidates.items()
            if "quality" in data
        }
        report_item = {
            "output_name": output_name,
            "pair_id": row["pair_id"],
            "chosen_model": chosen_model,
            "original_garment_score": original_garment,
            "base_quality": base_quality,
            "candidate_scores": candidate_scores,
            "candidates": candidates,
        }
        report_rows.append(report_item)

        best_label = max(candidate_scores, key=lambda label: candidate_scores[label])
        print(
            f"{output_name}: {chosen_model} | "
            f"base={base_quality['safe_total']:.4f} | "
            f"best={best_label}:{candidate_scores[best_label]:.4f}"
        )

    report = {
        "manifest": str(manifest_path),
        "base_dir": str(base_dir),
        "output_dir": str(output_dir),
        "challenger_dirs": {label: str(path) for label, path in challenger_specs},
        "thresholds": {
            "replace_margin": args.replace_margin,
            "garment_tolerance": args.garment_tolerance,
            "transfer_tolerance": args.transfer_tolerance,
            "identity_tolerance": args.identity_tolerance,
            "preserve_tolerance": args.preserve_tolerance,
            "print_tolerance": args.print_tolerance,
            "unchanged_ssim_tolerance": args.unchanged_ssim_tolerance,
            "max_unchanged_ssim": args.max_unchanged_ssim,
        },
        "chosen_counts": chosen_counts,
        "selections": report_rows,
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    build_compare_sheet(rows, base_dir, output_dir, report_rows, compare_path)

    zip_path = None
    if args.zip_output:
        zip_path = shutil.make_archive(str(output_dir), "zip", root_dir=output_dir)

    print(f"output_dir: {output_dir}")
    print(f"report: {report_path}")
    print(f"compare_sheet: {compare_path}")
    if zip_path:
        print(f"zip: {zip_path}")
    print(f"chosen_counts: {chosen_counts}")


if __name__ == "__main__":
    main()

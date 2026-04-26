from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from transformers import CLIPImageProcessor, CLIPModel, CLIPVisionModelWithProjection


ROOT_DIR = Path(__file__).resolve().parents[1]
UPPER_BODY_BOX = (0.18, 0.10, 0.82, 0.72)
GARMENT_OUTPUT_BOX = (0.20, 0.18, 0.80, 0.78)
GARMENT_REF_BOX = (0.12, 0.10, 0.88, 0.90)
FACE_FALLBACK_BOX = (0.30, 0.04, 0.70, 0.34)
PRESERVE_BOXES = (
    (0.00, 0.00, 1.00, 0.14),
    (0.00, 0.14, 0.18, 1.00),
    (0.82, 0.14, 1.00, 1.00),
    (0.00, 0.76, 1.00, 1.00),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate VTO output directories on a manifest.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument(
        "--candidate-dir",
        action="append",
        required=True,
        help="Candidate as label=path. Can be repeated.",
    )
    parser.add_argument("--output-dir", default=str(ROOT_DIR / "reports" / "vitonhd_eval"))
    parser.add_argument("--report-name", default=None)
    parser.add_argument("--clip-model-id", default="openai/clip-vit-base-patch32")
    parser.add_argument(
        "--no-clip",
        action="store_true",
        help="Use fast histogram/SSIM proxy metrics instead of loading CLIP.",
    )
    parser.add_argument("--resize", type=int, default=256)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--compare-count", type=int, default=12)
    return parser.parse_args()


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def parse_candidates(values: list[str]) -> list[tuple[str, Path]]:
    candidates: list[tuple[str, Path]] = []
    for value in values:
        if "=" in value:
            label, path = value.split("=", 1)
        else:
            path = value
            label = Path(value).name
        label = label.strip()
        if not label:
            raise ValueError(f"empty candidate label in {value!r}")
        candidates.append((label, Path(path.strip())))
    return candidates


def load_rgb(path: Path, resize: int | None = None) -> np.ndarray:
    with Image.open(path).convert("RGB") as image:
        if resize is not None:
            image = image.resize((resize, resize), Image.Resampling.LANCZOS)
        return np.asarray(image, dtype=np.float32)


def crop_box(image: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray:
    height, width = image.shape[:2]
    x1 = max(0, min(width - 1, int(box[0] * width)))
    y1 = max(0, min(height - 1, int(box[1] * height)))
    x2 = max(x1 + 1, min(width, int(box[2] * width)))
    y2 = max(y1 + 1, min(height, int(box[3] * height)))
    return image[y1:y2, x1:x2]


def gray_ssim(image_a: np.ndarray, image_b: np.ndarray) -> float:
    a = cv2.resize(np.clip(image_a, 0, 255).astype(np.uint8), (128, 128), interpolation=cv2.INTER_AREA)
    b = cv2.resize(np.clip(image_b, 0, 255).astype(np.uint8), (128, 128), interpolation=cv2.INTER_AREA)
    a_gray = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    b_gray = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY)
    return float(structural_similarity(a_gray, b_gray, data_range=255))


def rgb_psnr(image_a: np.ndarray, image_b: np.ndarray) -> float:
    a = cv2.resize(np.clip(image_a, 0, 255).astype(np.uint8), (256, 256), interpolation=cv2.INTER_AREA)
    b = cv2.resize(np.clip(image_b, 0, 255).astype(np.uint8), (256, 256), interpolation=cv2.INTER_AREA)
    return float(peak_signal_noise_ratio(a, b, data_range=255))


def hist_features(image: np.ndarray, bins: int = 16) -> np.ndarray:
    flat = image.reshape(-1, 3)
    feats = []
    for channel in range(3):
        hist, _ = np.histogram(flat[:, channel], bins=bins, range=(0, 255), density=True)
        feats.append(hist)
    gray_hist, _ = np.histogram(flat.mean(axis=1), bins=bins, range=(0, 255), density=True)
    feats.append(gray_hist)
    return np.concatenate(feats)


def hist_similarity(image_a: np.ndarray, image_b: np.ndarray, scale: float = 80.0) -> float:
    return float(math.exp(-scale * float(np.abs(hist_features(image_a) - hist_features(image_b)).mean())))


def skin_ratio(image: np.ndarray) -> float:
    uint8 = np.clip(image, 0, 255).astype(np.uint8)
    hsv = cv2.cvtColor(uint8, cv2.COLOR_RGB2HSV)
    skin_like = (
        (hsv[:, :, 0] >= 0)
        & (hsv[:, :, 0] <= 25)
        & (hsv[:, :, 1] >= 30)
        & (hsv[:, :, 1] <= 180)
        & (hsv[:, :, 2] >= 60)
    )
    return float(skin_like.mean())


def skin_similarity(image_a: np.ndarray, image_b: np.ndarray) -> float:
    return float(math.exp(-2.0 * abs(skin_ratio(image_a) - skin_ratio(image_b))))


def face_crop(image: np.ndarray) -> np.ndarray:
    uint8 = np.clip(image, 0, 255).astype(np.uint8)
    gray = cv2.cvtColor(uint8, cv2.COLOR_RGB2GRAY)
    cascade = cv2.CascadeClassifier(str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"))
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(24, 24))
    if len(faces) == 0:
        return crop_box(image, FACE_FALLBACK_BOX)
    x, y, w, h = max(faces, key=lambda box: box[2] * box[3])
    pad_x = int(w * 0.25)
    pad_y = int(h * 0.30)
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(image.shape[1], x + w + pad_x)
    y2 = min(image.shape[0], y + h + pad_y)
    return image[y1:y2, x1:x2]


class ClipEmbedder:
    def __init__(self, model_id: str, device: str) -> None:
        self.device = torch.device(device if device != "cuda" or torch.cuda.is_available() else "cpu")
        self.processor = CLIPImageProcessor.from_pretrained(model_id)
        try:
            self.model = CLIPVisionModelWithProjection.from_pretrained(model_id, use_safetensors=True).to(self.device)
            self.model_kind = "vision"
        except Exception:
            self.model = CLIPModel.from_pretrained(model_id, use_safetensors=True).to(self.device)
            self.model_kind = "clip"
        self.model.eval()
        self.cache: dict[str, np.ndarray] = {}

    def encode(self, key: str, image: np.ndarray) -> np.ndarray:
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        pil_image = Image.fromarray(np.clip(image, 0, 255).astype(np.uint8))
        inputs = self.processor(images=pil_image, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            if self.model_kind == "vision":
                outputs = self.model(**inputs)
                features = outputs.image_embeds if hasattr(outputs, "image_embeds") else outputs.pooler_output
            else:
                features = self.model.get_image_features(**inputs)
                if hasattr(features, "image_embeds"):
                    features = features.image_embeds
                elif hasattr(features, "pooler_output"):
                    features = features.pooler_output
                    if features.shape[-1] == self.model.visual_projection.in_features:
                        features = self.model.visual_projection(features)
            features = features / features.norm(dim=-1, keepdim=True)
        vector = features[0].detach().cpu().numpy().astype(np.float32)
        self.cache[key] = vector
        return vector


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-8)
    return float(np.dot(a, b) / denom)


def avg_preserve_ssim(output: np.ndarray, person: np.ndarray) -> float:
    return float(np.mean([gray_ssim(crop_box(output, box), crop_box(person, box)) for box in PRESERVE_BOXES]))


def score_from_metrics(metrics: dict[str, float], paired: bool) -> float:
    garment_score = metrics["garment_score"]
    identity_score = metrics["identity_score"]
    preserve_score = metrics["preserve_ssim"]
    realism_proxy = 0.50 * metrics["output_gt_clip"] + 0.50 * metrics["full_ssim_gt"] if paired else 0.0

    if paired:
        return float(
            0.30 * metrics["full_ssim_gt"]
            + 0.18 * metrics["upper_ssim_gt"]
            + 0.20 * garment_score
            + 0.17 * identity_score
            + 0.10 * preserve_score
            + 0.05 * realism_proxy
        )

    edit = 1.0 - metrics["upper_edit_ssim"]
    visible_edit = min(1.0, max(0.0, (edit - 0.04) / 0.26))
    copy_penalty = max(0.0, (metrics["upper_edit_ssim"] - 0.94) / 0.06)
    return float(
        0.35 * garment_score
        + 0.25 * identity_score
        + 0.20 * preserve_score
        + 0.15 * visible_edit
        - 0.10 * copy_penalty
    )


def evaluate_one(
    output_name: str,
    label: str,
    output_path: Path,
    person_path: Path,
    cloth_path: Path,
    gt_path: Path | None,
    clip: ClipEmbedder | None,
    resize: int,
    mode: str,
) -> dict[str, float | str]:
    output = load_rgb(output_path, resize)
    person = load_rgb(person_path, resize)
    cloth = load_rgb(cloth_path, resize)
    gt = load_rgb(gt_path, resize) if gt_path is not None and gt_path.exists() else None
    paired = gt is not None

    garment_output = crop_box(output, GARMENT_OUTPUT_BOX)
    garment_ref = crop_box(cloth, GARMENT_REF_BOX)
    face_output = face_crop(output)
    face_person = face_crop(person)

    garment_hist = hist_similarity(garment_output, garment_ref)
    garment_skin = skin_similarity(garment_output, garment_ref)
    if clip is None:
        garment_clip = hist_similarity(garment_output, garment_ref, scale=45.0)
        face_clip = hist_similarity(face_output, face_person, scale=70.0)
        upper_clip_person = hist_similarity(crop_box(output, UPPER_BODY_BOX), crop_box(person, UPPER_BODY_BOX), scale=45.0)
    else:
        garment_clip = cosine(
            clip.encode(f"{output_name}:{label}:garment_output", garment_output),
            clip.encode(f"{output_name}:cloth_ref:{cloth_path}", cloth),
        )
        face_clip = cosine(
            clip.encode(f"{output_name}:{label}:face_output", face_output),
            clip.encode(f"{output_name}:person_face:{person_path}", face_person),
        )
        upper_clip_person = cosine(
            clip.encode(f"{output_name}:{label}:upper_output", crop_box(output, UPPER_BODY_BOX)),
            clip.encode(f"{output_name}:person_upper:{person_path}", crop_box(person, UPPER_BODY_BOX)),
        )

    identity_score = float(0.45 * face_clip + 0.35 * gray_ssim(face_output, face_person) + 0.20 * hist_similarity(face_output, face_person, scale=100.0))
    garment_score = float(0.50 * garment_clip + 0.35 * garment_hist + 0.15 * garment_skin)
    preserve_ssim = avg_preserve_ssim(output, person)
    upper_edit_ssim = gray_ssim(crop_box(output, UPPER_BODY_BOX), crop_box(person, UPPER_BODY_BOX))

    if paired and gt is not None:
        full_ssim_gt = gray_ssim(output, gt)
        upper_ssim_gt = gray_ssim(crop_box(output, UPPER_BODY_BOX), crop_box(gt, UPPER_BODY_BOX))
        psnr_gt = rgb_psnr(output, gt)
        if clip is None:
            output_gt_clip = hist_similarity(output, gt, scale=45.0)
        else:
            output_gt_clip = cosine(
                clip.encode(f"{output_name}:{label}:output_full", output),
                clip.encode(f"{output_name}:gt_full:{gt_path}", gt),
            )
    else:
        full_ssim_gt = float("nan")
        upper_ssim_gt = float("nan")
        psnr_gt = float("nan")
        output_gt_clip = float("nan")

    metrics: dict[str, float | str] = {
        "output_name": output_name,
        "model": label,
        "mode": mode,
        "garment_clip": float(garment_clip),
        "garment_hist": float(garment_hist),
        "garment_skin": float(garment_skin),
        "garment_score": garment_score,
        "face_clip": float(face_clip),
        "identity_score": identity_score,
        "upper_clip_person": float(upper_clip_person),
        "preserve_ssim": float(preserve_ssim),
        "upper_edit_ssim": float(upper_edit_ssim),
        "full_ssim_gt": float(full_ssim_gt),
        "upper_ssim_gt": float(upper_ssim_gt),
        "psnr_gt": float(psnr_gt),
        "output_gt_clip": float(output_gt_clip),
    }
    metrics["vto_score"] = score_from_metrics(metrics, paired=paired)  # type: ignore[arg-type]
    return metrics


def mean(values: list[float]) -> float:
    values = [value for value in values if not math.isnan(value)]
    if not values:
        return float("nan")
    return float(np.mean(values))


def write_csv(path: Path, rows: list[dict[str, float | str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_summary(rows: list[dict[str, float | str]]) -> list[dict[str, float | str]]:
    by_model: dict[str, list[dict[str, float | str]]] = defaultdict(list)
    for row in rows:
        by_model[str(row["model"])].append(row)

    metric_names = [
        "vto_score",
        "garment_score",
        "garment_clip",
        "garment_hist",
        "identity_score",
        "preserve_ssim",
        "upper_edit_ssim",
        "full_ssim_gt",
        "upper_ssim_gt",
        "psnr_gt",
        "output_gt_clip",
    ]
    summary: list[dict[str, float | str]] = []
    for model, items in sorted(by_model.items()):
        record: dict[str, float | str] = {"model": model, "count": len(items)}
        for metric in metric_names:
            record[metric] = mean([float(item[metric]) for item in items])
        summary.append(record)
    summary.sort(key=lambda item: float(item["vto_score"]), reverse=True)
    return summary


def write_markdown(path: Path, manifest: Path, summary: list[dict[str, float | str]], missing: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# VTON Evaluation Report",
        "",
        f"- Manifest: `{manifest}`",
        f"- Evaluated models: {len(summary)}",
        f"- Missing outputs: {len(missing)}",
        "",
        "## Summary",
        "",
        "| Rank | Model | Count | VTO Score | Garment | Identity | Preserve | Upper Edit SSIM | GT SSIM | GT PSNR |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rank, row in enumerate(summary, start=1):
        lines.append(
            "| {rank} | {model} | {count} | {vto:.4f} | {garment:.4f} | {identity:.4f} | "
            "{preserve:.4f} | {edit:.4f} | {ssim:.4f} | {psnr:.2f} |".format(
                rank=rank,
                model=row["model"],
                count=int(row["count"]),
                vto=float(row["vto_score"]),
                garment=float(row["garment_score"]),
                identity=float(row["identity_score"]),
                preserve=float(row["preserve_ssim"]),
                edit=float(row["upper_edit_ssim"]),
                ssim=float(row["full_ssim_gt"]) if not math.isnan(float(row["full_ssim_gt"])) else float("nan"),
                psnr=float(row["psnr_gt"]) if not math.isnan(float(row["psnr_gt"])) else float("nan"),
            )
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- `VTO Score` is a weighted project score, not a paper-standard metric.",
            "- Paired VITON-HD scores include `GT SSIM/PSNR`, but these can reward unchanged images because the source person already wears the target garment.",
            "- Unpaired/shuffled scores rely more on garment similarity, person preservation, and visible-edit checks.",
            "- `Upper Edit SSIM` close to 1.0 means the upper body barely changed; that is good for paired reconstruction but suspicious for unpaired try-on.",
        ]
    )
    if missing:
        lines.extend(["", "## Missing Outputs", ""])
        for item in missing[:50]:
            lines.append(f"- `{item['model']}` missing `{item['output_name']}`")
        if len(missing) > 50:
            lines.append(f"- ... {len(missing) - 50} more")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_compare_sheet(
    path: Path,
    manifest_rows: list[dict[str, str]],
    candidates: list[tuple[str, Path]],
    scored_rows: list[dict[str, float | str]],
    limit: int,
) -> None:
    if limit <= 0:
        return
    score_lookup = {(str(row["model"]), str(row["output_name"])): row for row in scored_rows}
    selected = manifest_rows[:limit]
    thumb_w, thumb_h = 192, 256
    labels = ["person", "cloth", *[label for label, _ in candidates]]
    sheet = Image.new("RGB", (thumb_w * len(labels), thumb_h * len(selected) + 36), "white")
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("arial.ttf", 13)
    except OSError:
        font = ImageFont.load_default()
    for col, label in enumerate(labels):
        draw.text((col * thumb_w + 6, 8), label, fill=(0, 0, 0), font=font)
    for row_idx, row in enumerate(selected):
        y = 36 + row_idx * thumb_h
        sources = [Path(row["person_path"]), Path(row["cloth_path"])]
        for col, src in enumerate(sources):
            if src.exists():
                with Image.open(src).convert("RGB") as image:
                    image.thumbnail((thumb_w, thumb_h), Image.Resampling.LANCZOS)
                    sheet.paste(image, (col * thumb_w + (thumb_w - image.width) // 2, y + (thumb_h - image.height) // 2))
        for cidx, (label, directory) in enumerate(candidates, start=2):
            out_path = directory / row["output_name"]
            if not out_path.exists():
                continue
            with Image.open(out_path).convert("RGB") as image:
                image.thumbnail((thumb_w, thumb_h), Image.Resampling.LANCZOS)
                x = cidx * thumb_w + (thumb_w - image.width) // 2
                sheet.paste(image, (x, y + (thumb_h - image.height) // 2))
            score = score_lookup.get((label, row["output_name"]), {}).get("vto_score")
            if score is not None:
                draw.text((cidx * thumb_w + 6, y + 6), f"{float(score):.3f}", fill=(180, 0, 0), font=font)
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def main() -> None:
    args = parse_args()
    manifest_path = Path(args.manifest)
    output_dir = Path(args.output_dir)
    report_name = args.report_name or manifest_path.stem
    rows = load_rows(manifest_path)
    candidates = parse_candidates(args.candidate_dir)
    clip = None if args.no_clip else ClipEmbedder(args.clip_model_id, args.device)

    scored: list[dict[str, float | str]] = []
    missing: list[dict[str, str]] = []
    for row in rows:
        output_name = row["output_name"]
        person_path = Path(row["person_path"])
        cloth_path = Path(row["cloth_path"])
        gt_path = Path(row["gt_path"]) if row.get("gt_path") else None
        for label, directory in candidates:
            output_path = directory / output_name
            if not output_path.exists():
                missing.append({"model": label, "output_name": output_name, "path": str(output_path)})
                continue
            metrics = evaluate_one(
                output_name=output_name,
                label=label,
                output_path=output_path,
                person_path=person_path,
                cloth_path=cloth_path,
                gt_path=gt_path,
                clip=clip,
                resize=args.resize,
                mode=row.get("mode", ""),
            )
            scored.append(metrics)
            print(f"{label} {output_name}: {float(metrics['vto_score']):.4f}", flush=True)

    if not scored:
        raise RuntimeError("No outputs were evaluated. Check candidate directories and output_name values.")

    summary = build_summary(scored)
    csv_path = output_dir / f"{report_name}_per_image.csv"
    summary_path = output_dir / f"{report_name}_summary.csv"
    json_path = output_dir / f"{report_name}_summary.json"
    markdown_path = output_dir / f"{report_name}_report.md"
    compare_path = output_dir / f"{report_name}_compare.png"
    write_csv(csv_path, scored)
    write_csv(summary_path, summary)
    json_path.write_text(json.dumps({"summary": summary, "missing": missing}, indent=2), encoding="utf-8")
    write_markdown(markdown_path, manifest_path, summary, missing)
    make_compare_sheet(compare_path, rows, candidates, scored, args.compare_count)

    print(f"per_image_csv: {csv_path}")
    print(f"summary_csv: {summary_path}")
    print(f"summary_json: {json_path}")
    print(f"report_md: {markdown_path}")
    print(f"compare_sheet: {compare_path}")


if __name__ == "__main__":
    main()

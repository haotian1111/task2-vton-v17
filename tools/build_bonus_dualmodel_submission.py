from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from skimage.metrics import structural_similarity
from transformers import CLIPModel, CLIPProcessor


ROOT_DIR = Path(__file__).resolve().parents[1]
GARMENT_BOX = (0.18, 0.18, 0.82, 0.90)
UPPER_BODY_BOX = (0.18, 0.08, 0.82, 0.62)
FACE_CASCADE = cv2.CascadeClassifier(
    str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml")
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a deterministic two-model bonus submission by scoring IDM-VTON and FASHN outputs."
    )
    parser.add_argument(
        "--manifest",
        default=str(ROOT_DIR / "manifests" / "taskb_zip.csv"),
        help="Manifest CSV with person_path, cloth_path, and output_name columns.",
    )
    parser.add_argument(
        "--idm-dir",
        default=str(ROOT_DIR / "outputs" / "idm_vton_taskb_zip_final_submission"),
        help="Submission-style IDM output directory.",
    )
    parser.add_argument(
        "--fashn-dir",
        default=str(ROOT_DIR / "outputs" / "fashn_person_taskb_zip"),
        help="Submission-style FASHN output directory.",
    )
    parser.add_argument(
        "--extra-fashn-dir",
        action="append",
        default=[],
        help=(
            "Additional FASHN candidate directory. May be provided as label=path "
            "or just path. Can be repeated."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=str(ROOT_DIR / "outputs" / "bonus_dualmodel_v1_submission"),
        help="Directory to write the chosen final images.",
    )
    parser.add_argument(
        "--report-path",
        default=None,
        help="Optional JSON report path. Defaults to <output-dir>/_selection_report.json.",
    )
    parser.add_argument(
        "--clip-model-id",
        default="openai/clip-vit-base-patch32",
        help="Hugging Face CLIP model id used for image embeddings.",
    )
    parser.add_argument(
        "--resize",
        type=int,
        default=256,
        help="Working resolution for local histogram and SSIM features.",
    )
    parser.add_argument(
        "--garment-clip-weight",
        type=float,
        default=0.20,
        help="Weight for CLIP garment fidelity.",
    )
    parser.add_argument(
        "--garment-hist-weight",
        type=float,
        default=1.00,
        help="Weight for garment histogram fidelity.",
    )
    parser.add_argument(
        "--garment-skin-weight",
        type=float,
        default=0.80,
        help="Weight for penalizing skin-color leakage inside the garment region.",
    )
    parser.add_argument(
        "--face-clip-weight",
        type=float,
        default=0.20,
        help="Weight for CLIP face preservation.",
    )
    parser.add_argument(
        "--face-hist-weight",
        type=float,
        default=0.50,
        help="Weight for face histogram preservation.",
    )
    parser.add_argument(
        "--face-ssim-weight",
        type=float,
        default=0.60,
        help="Weight for face SSIM preservation.",
    )
    parser.add_argument(
        "--upper-clip-weight",
        type=float,
        default=0.60,
        help="Weight for CLIP upper-body preservation.",
    )
    parser.add_argument(
        "--upper-ssim-weight",
        type=float,
        default=0.00,
        help="Weight for upper-body SSIM preservation.",
    )
    parser.add_argument(
        "--margin",
        type=float,
        default=0.005,
        help="Required score margin before switching away from IDM.",
    )
    return parser.parse_args()


def load_rows(manifest_path: Path) -> list[dict[str, str]]:
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def resolve_input_path(path_value: str) -> Path:
    path = Path(path_value)
    if path.exists():
        return path

    normalized = path_value.replace("\\", "/")
    for prefix in ("D:/project/DL", "D:\\project\\DL"):
        prefix_norm = prefix.replace("\\", "/")
        if normalized.startswith(prefix_norm):
            suffix = normalized[len(prefix_norm) :].lstrip("/")
            candidate = ROOT_DIR / Path(suffix)
            if candidate.exists():
                return candidate

    return path


def load_rgb(path: Path, resize_to: int) -> np.ndarray:
    with Image.open(path).convert("RGB") as image:
        return np.asarray(image.resize((resize_to, resize_to), Image.Resampling.LANCZOS), dtype=np.float32)


def crop_box(image: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray:
    height, width, _ = image.shape
    x1 = max(0, min(width - 1, int(box[0] * width)))
    y1 = max(0, min(height - 1, int(box[1] * height)))
    x2 = max(x1 + 1, min(width, int(box[2] * width)))
    y2 = max(y1 + 1, min(height, int(box[3] * height)))
    return image[y1:y2, x1:x2]


def detect_face_box(image: np.ndarray) -> tuple[int, int, int, int] | None:
    uint8 = np.clip(image, 0, 255).astype(np.uint8)
    gray = cv2.cvtColor(uint8, cv2.COLOR_RGB2GRAY)
    faces = FACE_CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(28, 28))
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda box: box[2] * box[3])
    return int(x), int(y), int(w), int(h)


def crop_face(image: np.ndarray) -> np.ndarray:
    box = detect_face_box(image)
    if box is None:
        return crop_box(image, (0.28, 0.05, 0.72, 0.42))

    x, y, w, h = box
    pad_x = int(w * 0.25)
    pad_y = int(h * 0.30)
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(image.shape[1], x + w + pad_x)
    y2 = min(image.shape[0], y + h + pad_y)
    return image[y1:y2, x1:x2]


def histogram_features(image: np.ndarray, bins: int = 16) -> np.ndarray:
    flat = image.reshape(-1, 3)
    features: list[np.ndarray] = []
    for channel in range(3):
        hist, _ = np.histogram(flat[:, channel], bins=bins, range=(0, 255), density=True)
        features.append(hist)
    gray_hist, _ = np.histogram(flat.mean(axis=1), bins=bins, range=(0, 255), density=True)
    features.append(gray_hist)
    return np.concatenate(features)


def histogram_distance(image_a: np.ndarray, image_b: np.ndarray) -> float:
    return float(np.abs(histogram_features(image_a) - histogram_features(image_b)).mean())


def histogram_similarity(image_a: np.ndarray, image_b: np.ndarray, scale: float) -> float:
    return math.exp(-scale * histogram_distance(image_a, image_b))


def resize_for_similarity(image_a: np.ndarray, image_b: np.ndarray, size: int = 128) -> tuple[np.ndarray, np.ndarray]:
    a = cv2.resize(np.clip(image_a, 0, 255).astype(np.uint8), (size, size), interpolation=cv2.INTER_AREA)
    b = cv2.resize(np.clip(image_b, 0, 255).astype(np.uint8), (size, size), interpolation=cv2.INTER_AREA)
    return a, b


def grayscale_ssim(image_a: np.ndarray, image_b: np.ndarray) -> float:
    a, b = resize_for_similarity(image_a, image_b)
    a_gray = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    b_gray = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY)
    return float(structural_similarity(a_gray, b_gray, data_range=255))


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


def skin_coverage_similarity(output_crop: np.ndarray, cloth_crop: np.ndarray) -> float:
    # Large skin-color changes in the torso area often indicate missing fabric or arm leakage.
    return math.exp(-2.0 * abs(skin_ratio(output_crop) - skin_ratio(cloth_crop)))


class ClipEmbedder:
    def __init__(self, model_id: str) -> None:
        self.processor = CLIPProcessor.from_pretrained(model_id)
        self.model = CLIPModel.from_pretrained(model_id, use_safetensors=True)
        self.model.eval()
        self._cache: dict[str, np.ndarray] = {}

    def encode(self, key: str, image: np.ndarray) -> np.ndarray:
        cached = self._cache.get(key)
        if cached is not None:
            return cached

        pil_image = Image.fromarray(np.clip(image, 0, 255).astype(np.uint8))
        inputs = self.processor(images=pil_image, return_tensors="pt")
        with torch.inference_mode():
            features = self.model.get_image_features(**inputs)
            if hasattr(features, "image_embeds"):
                features = features.image_embeds
            elif hasattr(features, "pooler_output"):
                features = features.pooler_output
                if features.shape[-1] == self.model.visual_projection.in_features:
                    features = self.model.visual_projection(features)
            features = features / features.norm(dim=-1, keepdim=True)
        vector = features[0].detach().cpu().numpy().astype(np.float32)
        self._cache[key] = vector
        return vector


def cosine_similarity(vector_a: np.ndarray, vector_b: np.ndarray) -> float:
    return float(np.dot(vector_a, vector_b) / (np.linalg.norm(vector_a) * np.linalg.norm(vector_b)))


def compute_metrics(
    output_name: str,
    model_name: str,
    output_image: np.ndarray,
    cloth_image: np.ndarray,
    person_image: np.ndarray,
    clip_embedder: ClipEmbedder,
) -> dict[str, float]:
    garment_crop = crop_box(output_image, GARMENT_BOX)
    cloth_crop = crop_box(cloth_image, GARMENT_BOX)
    face_output = crop_face(output_image)
    face_person = crop_face(person_image)
    upper_output = crop_box(output_image, UPPER_BODY_BOX)
    upper_person = crop_box(person_image, UPPER_BODY_BOX)

    garment_clip = cosine_similarity(
        clip_embedder.encode(f"{output_name}:{model_name}:garment_output", garment_crop),
        clip_embedder.encode(f"{output_name}:cloth:garment_ref", cloth_image),
    )
    garment_hist = histogram_similarity(garment_crop, cloth_crop, scale=80.0)
    garment_skin = skin_coverage_similarity(garment_crop, cloth_crop)
    face_clip = cosine_similarity(
        clip_embedder.encode(f"{output_name}:{model_name}:face_output", face_output),
        clip_embedder.encode(f"{output_name}:person:face_ref", face_person),
    )
    face_hist = histogram_similarity(face_output, face_person, scale=100.0)
    face_ssim = grayscale_ssim(face_output, face_person)
    upper_clip = cosine_similarity(
        clip_embedder.encode(f"{output_name}:{model_name}:upper_output", upper_output),
        clip_embedder.encode(f"{output_name}:person:upper_ref", upper_person),
    )
    upper_ssim = grayscale_ssim(upper_output, upper_person)

    return {
        "garment_clip": garment_clip,
        "garment_hist": garment_hist,
        "garment_skin": garment_skin,
        "face_clip": face_clip,
        "face_hist": face_hist,
        "face_ssim": face_ssim,
        "upper_clip": upper_clip,
        "upper_ssim": upper_ssim,
    }


def weighted_total(metrics: dict[str, float], args: argparse.Namespace) -> float:
    return (
        args.garment_clip_weight * metrics["garment_clip"]
        + args.garment_hist_weight * metrics["garment_hist"]
        + args.garment_skin_weight * metrics["garment_skin"]
        + args.face_clip_weight * metrics["face_clip"]
        + args.face_hist_weight * metrics["face_hist"]
        + args.face_ssim_weight * metrics["face_ssim"]
        + args.upper_clip_weight * metrics["upper_clip"]
        + args.upper_ssim_weight * metrics["upper_ssim"]
    )


def export_image(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def parse_extra_candidate_dirs(values: list[str]) -> list[tuple[str, Path]]:
    specs: list[tuple[str, Path]] = []
    for index, value in enumerate(values, start=1):
        if "=" in value:
            label, path_value = value.split("=", 1)
            label = label.strip()
            path_value = path_value.strip()
        else:
            path_value = value
            label = Path(value).name or f"extra_fashn_{index}"
        if not label:
            label = f"extra_fashn_{index}"
        specs.append((label, Path(path_value)))
    return specs


def main() -> None:
    args = parse_args()
    manifest_path = Path(args.manifest)
    idm_dir = Path(args.idm_dir)
    fashn_dir = Path(args.fashn_dir)
    output_dir = Path(args.output_dir)
    report_path = Path(args.report_path) if args.report_path else output_dir / "_selection_report.json"
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    rows = load_rows(manifest_path)
    clip_embedder = ClipEmbedder(args.clip_model_id)
    candidate_specs = [("idm", idm_dir), ("fashn", fashn_dir)]
    candidate_specs.extend(parse_extra_candidate_dirs(args.extra_fashn_dir))

    selections: list[dict[str, object]] = []
    chosen_counts: dict[str, int] = {label: 0 for label, _ in candidate_specs}

    for row in rows:
        output_name = row["output_name"]
        person_image = load_rgb(resolve_input_path(row["person_path"]), args.resize)
        cloth_image = load_rgb(resolve_input_path(row["cloth_path"]), args.resize)

        candidate_results: dict[str, dict[str, object]] = {}
        for label, candidate_dir in candidate_specs:
            candidate_path = candidate_dir / output_name
            if not candidate_path.exists():
                raise FileNotFoundError(f"missing candidate output for {label}: {candidate_path}")
            candidate_output = load_rgb(candidate_path, args.resize)
            metrics = compute_metrics(output_name, label, candidate_output, cloth_image, person_image, clip_embedder)
            total = weighted_total(metrics, args)
            candidate_results[label] = {
                "path": candidate_path,
                "total": total,
                "metrics": metrics,
            }

        idm_total = float(candidate_results["idm"]["total"])
        best_label = max(candidate_results, key=lambda label: float(candidate_results[label]["total"]))
        best_score = float(candidate_results[best_label]["total"])

        chosen_model = "idm"
        chosen_score = idm_total
        score_margin = best_score - idm_total
        if best_label != "idm" and score_margin > args.margin:
            chosen_model = best_label
            chosen_score = best_score

        chosen_path = Path(candidate_results[chosen_model]["path"])
        export_image(chosen_path, output_dir / output_name)
        chosen_counts[chosen_model] += 1

        candidate_scores = {
            label: float(result["total"])
            for label, result in candidate_results.items()
        }
        candidate_metrics = {
            label: result["metrics"]
            for label, result in candidate_results.items()
        }
        selection = {
            "output_name": output_name,
            "chosen_model": chosen_model,
            "chosen_score": chosen_score,
            "score_margin_vs_idm": score_margin,
            "idm_total": idm_total,
            "fashn_total": float(candidate_results["fashn"]["total"]),
            "candidate_scores": candidate_scores,
            "candidate_metrics": candidate_metrics,
            "idm_metrics": candidate_results["idm"]["metrics"],
            "fashn_metrics": candidate_results["fashn"]["metrics"],
        }
        selections.append(selection)
        print(
            f"{output_name}: {chosen_model} | "
            f"idm={idm_total:.4f} | best={best_label}:{best_score:.4f} | margin={score_margin:.4f}"
        )

    report = {
        "manifest": str(manifest_path),
        "idm_dir": str(idm_dir),
        "fashn_dir": str(fashn_dir),
        "extra_fashn_dirs": {
            label: str(path)
            for label, path in parse_extra_candidate_dirs(args.extra_fashn_dir)
        },
        "output_dir": str(output_dir),
        "clip_model_id": args.clip_model_id,
        "weights": {
            "garment_clip_weight": args.garment_clip_weight,
            "garment_hist_weight": args.garment_hist_weight,
            "garment_skin_weight": args.garment_skin_weight,
            "face_clip_weight": args.face_clip_weight,
            "face_hist_weight": args.face_hist_weight,
            "face_ssim_weight": args.face_ssim_weight,
            "upper_clip_weight": args.upper_clip_weight,
            "upper_ssim_weight": args.upper_ssim_weight,
            "margin": args.margin,
        },
        "chosen_counts": chosen_counts,
        "selections": selections,
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"output_dir: {output_dir}")
    print(f"report: {report_path}")
    print(f"chosen_counts: {chosen_counts}")


if __name__ == "__main__":
    main()

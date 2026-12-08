from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qhrl.class_contract import CLASS_NAMES, validate_shiprs_class_contract  # noqa: E402


DEFAULT_DATASET_ROOT = ROOT / "outputs" / "dataset"
DEFAULT_BASELINE_WEIGHTS = ROOT / "runs" / "yolo11n-baseline-scratch-640" / "weights" / "last.pt"
DEFAULT_OUTPUT_DIR = ROOT / "analysis" / "qhir_v2_allclass"
ALL_CLASS_IDS = tuple(CLASS_NAMES)
CLASS_POLICY = "ALL_CLASSES"
IMAGE_SUFFIXES = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}

MATCH_IOU_THRESHOLD = 0.50
LOW_IOU_THRESHOLD = 0.75
HIGH_CONF_FP_THRESHOLD = 0.25
DEFAULT_CHUNK_SIZE = 64

SCORE_WEIGHTS = {
    "missed_all_gt": 1.5,
    "low_iou_matched_all_gt": 1.0,
    "class_wrong_matched_all_gt": 1.0,
    "high_conf_fp": 0.5,
}

FIELDNAMES = [
    "image",
    "label",
    "total_gt",
    "prediction_count",
    "matched_gt_iou50",
    "missed_all_gt",
    "low_iou_matched_all_gt",
    "class_wrong_matched_all_gt",
    "high_conf_fp",
    "image_hard_score",
]


def f4(value: float | int) -> float:
    return round(float(value), 4)


def compute_qhir_hard_score(
    missed_all_gt: int,
    low_iou_matched_all_gt: int,
    class_wrong_matched_all_gt: int,
    high_conf_fp: int,
) -> float:
    """Compute the frozen QHIR-v2 all-class image hard score."""
    return f4(
        SCORE_WEIGHTS["missed_all_gt"] * missed_all_gt
        + SCORE_WEIGHTS["low_iou_matched_all_gt"] * low_iou_matched_all_gt
        + SCORE_WEIGHTS["class_wrong_matched_all_gt"] * class_wrong_matched_all_gt
        + SCORE_WEIGHTS["high_conf_fp"] * high_conf_fp
    )


def collect_split_images(dataset_root: Path, split: str) -> list[Path]:
    if split != "train":
        raise ValueError("QHIR-v2-allclass mining must use train split only")
    split_dir = dataset_root / "images" / split
    if not split_dir.exists():
        raise FileNotFoundError(f"split image directory not found: {split_dir}")
    return sorted(path for path in split_dir.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)


def label_path_from_image(image_path: Path, dataset_root: Path) -> Path:
    relative = image_path.relative_to(dataset_root)
    parts = list(relative.parts)
    if not parts or parts[0] != "images":
        raise ValueError(f"image path is not under dataset images directory: {image_path}")
    parts[0] = "labels"
    return (dataset_root / Path(*parts)).with_suffix(".txt")


def yolo_label_to_xyxy(fields: list[str], image_size: tuple[int, int]) -> tuple[float, float, float, float]:
    image_w, image_h = image_size
    x_center, y_center, width, height = map(float, fields[1:5])
    x1 = (x_center - width / 2.0) * image_w
    y1 = (y_center - height / 2.0) * image_h
    x2 = (x_center + width / 2.0) * image_w
    y2 = (y_center + height / 2.0) * image_h
    return x1, y1, x2, y2


def load_labels(label_path: Path, image_size: tuple[int, int]) -> list[dict[str, object]]:
    """Load GT labels and mirror Ultralytics duplicate-label removal."""
    if not label_path.exists():
        return []
    labels: list[dict[str, object]] = []
    seen: set[tuple[str, ...]] = set()
    for line in label_path.read_text(encoding="utf-8").splitlines():
        fields = line.strip().split()
        if len(fields) < 5:
            continue
        key = tuple(fields[:5])
        if key in seen:
            continue
        seen.add(key)
        class_id = int(float(fields[0]))
        if class_id not in ALL_CLASS_IDS:
            raise AssertionError(f"class id outside ShipRS contract in {label_path}: {class_id}")
        labels.append(
            {
                "gt_index": len(labels),
                "class_id": class_id,
                "box": yolo_label_to_xyxy(fields, image_size),
            }
        )
    return labels


def box_iou(box1: tuple[float, float, float, float], box2: tuple[float, float, float, float]) -> float:
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter = inter_w * inter_h
    area1 = max(0.0, box1[2] - box1[0]) * max(0.0, box1[3] - box1[1])
    area2 = max(0.0, box2[2] - box2[0]) * max(0.0, box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0


def predictions_from_result(result) -> list[dict[str, object]]:
    if result.boxes is None or len(result.boxes) == 0:
        return []
    xyxy = result.boxes.xyxy.detach().cpu().tolist()
    classes = result.boxes.cls.detach().cpu().tolist()
    confidences = result.boxes.conf.detach().cpu().tolist()
    return [
        {
            "pred_index": pred_index,
            "box": tuple(map(float, box)),
            "class_id": int(class_id),
            "confidence": float(confidence),
        }
        for pred_index, (box, class_id, confidence) in enumerate(zip(xyxy, classes, confidences))
    ]


def greedy_match_predictions(
    labels: list[dict[str, object]],
    predictions: list[dict[str, object]],
    iou_threshold: float = MATCH_IOU_THRESHOLD,
) -> tuple[dict[int, dict[str, object]], set[int]]:
    matched_gt: set[int] = set()
    matched_predictions: set[int] = set()
    matches: dict[int, dict[str, object]] = {}

    for prediction in sorted(predictions, key=lambda item: float(item["confidence"]), reverse=True):
        best_label = None
        best_iou = 0.0
        for label in labels:
            gt_index = int(label["gt_index"])
            if gt_index in matched_gt:
                continue
            iou = box_iou(label["box"], prediction["box"])
            if iou > best_iou:
                best_iou = iou
                best_label = label
        if best_label is None or best_iou < iou_threshold:
            continue
        gt_index = int(best_label["gt_index"])
        pred_index = int(prediction["pred_index"])
        matched_gt.add(gt_index)
        matched_predictions.add(pred_index)
        matches[gt_index] = {**prediction, "iou": best_iou}

    return matches, matched_predictions


def score_image(
    image_path: Path,
    label_path: Path,
    labels: list[dict[str, object]],
    predictions: list[dict[str, object]],
) -> dict[str, object]:
    matches, matched_predictions = greedy_match_predictions(labels, predictions, MATCH_IOU_THRESHOLD)
    missed_all_gt = sum(1 for label in labels if int(label["gt_index"]) not in matches)
    low_iou_matched_all_gt = sum(
        1
        for label in labels
        if int(label["gt_index"]) in matches and float(matches[int(label["gt_index"])]["iou"]) < LOW_IOU_THRESHOLD
    )
    class_wrong_matched_all_gt = sum(
        1
        for label in labels
        if int(label["gt_index"]) in matches
        and int(matches[int(label["gt_index"])]["class_id"]) != int(label["class_id"])
    )
    high_conf_fp = sum(
        1
        for prediction in predictions
        if int(prediction["pred_index"]) not in matched_predictions
        and float(prediction["confidence"]) >= HIGH_CONF_FP_THRESHOLD
    )
    hard_score = compute_qhir_hard_score(
        missed_all_gt=missed_all_gt,
        low_iou_matched_all_gt=low_iou_matched_all_gt,
        class_wrong_matched_all_gt=class_wrong_matched_all_gt,
        high_conf_fp=high_conf_fp,
    )
    return {
        "image": str(image_path),
        "label": str(label_path),
        "total_gt": len(labels),
        "prediction_count": len(predictions),
        "matched_gt_iou50": len(matches),
        "missed_all_gt": missed_all_gt,
        "low_iou_matched_all_gt": low_iou_matched_all_gt,
        "class_wrong_matched_all_gt": class_wrong_matched_all_gt,
        "high_conf_fp": high_conf_fp,
        "image_hard_score": hard_score,
    }


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def write_mining_metadata(
    path: Path,
    weights: Path,
    split: str,
    output_csv: Path,
    batch: int,
    chunk_size: int,
    imgsz: int = 640,
    prediction_conf: float = 0.25,
    nms_iou: float = 0.70,
    max_det: int = 300,
) -> None:
    metadata = {
        "method": "QHIR-v2-allclass-mining",
        "class_policy": CLASS_POLICY,
        "class_names": [CLASS_NAMES[class_id] for class_id in ALL_CLASS_IDS],
        "class_ids": list(ALL_CLASS_IDS),
        "mining_source_method": "YOLO11n clean baseline final checkpoint",
        "mining_source_weights": str(weights),
        "checkpoint_selection": "fixed final epoch; no validation checkpoint selection",
        "split_used_for_selection": split,
        "val_test_used_for_selection": False,
        "match_iou_threshold": MATCH_IOU_THRESHOLD,
        "low_iou_threshold": LOW_IOU_THRESHOLD,
        "high_conf_fp_threshold": HIGH_CONF_FP_THRESHOLD,
        "imgsz": imgsz,
        "prediction_conf": prediction_conf,
        "nms_iou": nms_iou,
        "max_det": max_det,
        "inference_batch": batch,
        "chunk_size": chunk_size,
        "duplicate_labels_removed": True,
        "hard_score_formula": (
            "1.5*missed_all_gt + 1.0*low_iou_matched_all_gt + "
            "1.0*class_wrong_matched_all_gt + 0.5*high_conf_fp"
        ),
        "generator_script": Path(__file__).name,
        "hard_score_csv": str(output_csv),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def chunk_paths(paths: list[Path], chunk_size: int) -> list[list[Path]]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    return [paths[start : start + chunk_size] for start in range(0, len(paths), chunk_size)]


def clear_cuda_cache(device: str) -> None:
    if str(device).lower() == "cpu":
        return
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        return


def mine_hard_images(
    dataset_root: Path,
    weights: Path,
    output_csv: Path,
    split: str,
    imgsz: int,
    conf: float,
    nms_iou: float,
    max_det: int,
    device: str,
    batch: int,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    max_images: int | None = None,
) -> list[dict[str, object]]:
    from ultralytics import YOLO

    image_paths = collect_split_images(dataset_root, split)
    if max_images is not None:
        image_paths = image_paths[:max_images]
    if not image_paths:
        raise FileNotFoundError(f"no {split} images found under {dataset_root}")
    if not weights.exists():
        raise FileNotFoundError(f"baseline final checkpoint not found: {weights}")
    if weights.name != "last.pt":
        raise AssertionError(f"QHIR-v2-allclass requires last.pt, got: {weights.name}")

    model = YOLO(str(weights))
    rows: list[dict[str, object]] = []
    for chunk in chunk_paths(image_paths, chunk_size=chunk_size):
        source = [str(path) for path in chunk]
        results = model.predict(
            source=source,
            imgsz=imgsz,
            conf=conf,
            iou=nms_iou,
            max_det=max_det,
            device=device,
            batch=batch,
            stream=True,
            verbose=False,
            save=False,
        )
        for result_index, result in enumerate(results):
            image_path = chunk[result_index]
            with Image.open(image_path) as image:
                image_size = image.size
            label_path = label_path_from_image(image_path, dataset_root)
            labels = load_labels(label_path, image_size)
            rows.append(score_image(image_path, label_path, labels, predictions_from_result(result)))
        clear_cuda_cache(device)

    write_csv(output_csv, rows)
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the frozen QHIR-v2 all-class train mining protocol.")
    parser.add_argument("--device", default="0")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_root = DEFAULT_DATASET_ROOT.resolve()
    weights = DEFAULT_BASELINE_WEIGHTS.resolve()
    output_dir = DEFAULT_OUTPUT_DIR.resolve()
    output_csv = output_dir / "qhir_v2_allclass_train_hard_images.csv"
    metadata_json = output_dir / "qhir_v2_allclass_mining_meta.json"

    validate_shiprs_class_contract(dataset_root / "data.yaml")
    print("[ClassContract] PASS: 24 classes, ALL_CLASSES scoring")
    rows = mine_hard_images(
        dataset_root=dataset_root,
        weights=weights,
        output_csv=output_csv,
        split="train",
        imgsz=640,
        conf=0.25,
        nms_iou=0.70,
        max_det=300,
        device=args.device,
        batch=args.batch,
        chunk_size=args.chunk_size,
        max_images=None,
    )
    write_mining_metadata(
        metadata_json,
        weights,
        "train",
        output_csv,
        args.batch,
        args.chunk_size,
        imgsz=640,
        prediction_conf=0.25,
        nms_iou=0.70,
        max_det=300,
    )

    print(f"method = QHIR-v2-allclass-mining")
    print(f"class_policy = {CLASS_POLICY}")
    print(f"class_ids = {ALL_CLASS_IDS}")
    print(f"mining_source_weights = {weights}")
    print("split_used_for_selection = train")
    print("val_test_used_for_selection = False")
    print(f"mined_images = {len(rows)}")
    print(f"hard_score_csv = {output_csv}")
    print(f"metadata_json = {metadata_json}")


if __name__ == "__main__":
    main()

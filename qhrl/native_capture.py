from __future__ import annotations
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

# Evaluation settings used by scripts/evaluate.py.
IMAGE_SIZE = 640
BATCH_SIZE = 8

def xyxy_to_xywh(values: Sequence[float]) -> list[float]:
    if len(values) != 4:
        raise ValueError("xyxy must contain four values.")
    x1, y1, x2, y2 = (float(value) for value in values)
    if x2 < x1 or y2 < y1:
        raise ValueError("xyxy coordinates are inverted.")
    return [x1, y1, x2 - x1, y2 - y1]


def _plain_ratio_pad(value: Any) -> list[list[float]]:
    try:
        ratio, pad = value
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid ratio_pad: {value!r}") from exc
    if isinstance(ratio, (int, float)) and isinstance(pad, (int, float)):
        # RT-DETR uses stretch resizing and exposes its two axis ratios as a
        # flat pair rather than the nested (ratio, padding) LetterBox record.
        return [[float(ratio), float(pad)], [0.0, 0.0]]
    try:
        ratio_values = [float(item) for item in ratio]
        pad_values = [float(item) for item in pad]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid ratio_pad: {value!r}") from exc
    if len(ratio_values) != 2 or len(pad_values) != 2:
        raise ValueError(f"Invalid ratio_pad: {value!r}")
    return [ratio_values, pad_values]


def build_capture_validator(base_validator: type) -> type:
    class NativeValidationSpaceCaptureValidator(base_validator):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.native_geometry: list[dict[str, Any]] = []
            self.native_predictions: list[dict[str, Any]] = []

        def update_metrics(self, preds: Any, batch: Mapping[str, Any]) -> None:
            for sample_index, prediction in enumerate(preds):
                prepared_batch = self._prepare_batch(sample_index, batch)
                prepared_prediction = self._prepare_pred(prediction)
                file_name = Path(prepared_batch["im_file"]).name
                native_shape = [int(value) for value in prepared_batch["imgsz"]]
                original_shape = [
                    int(value) for value in prepared_batch["ori_shape"]
                ]
                self.native_geometry.append(
                    {
                        "file_name": file_name,
                        "native_shape": native_shape,
                        "original_shape": original_shape,
                        "ratio_pad": _plain_ratio_pad(prepared_batch["ratio_pad"]),
                        "gt_bboxes_xyxy": prepared_batch["bboxes"]
                        .detach()
                        .cpu()
                        .tolist(),
                        "gt_classes": [
                            int(value)
                            for value in prepared_batch["cls"]
                            .detach()
                            .cpu()
                            .tolist()
                        ],
                    }
                )
                for bbox, score, class_id in zip(
                    prepared_prediction["bboxes"].detach().cpu().tolist(),
                    prepared_prediction["conf"].detach().cpu().tolist(),
                    prepared_prediction["cls"].detach().cpu().tolist(),
                ):
                    self.native_predictions.append(
                        {
                            "file_name": file_name,
                            "bbox_xyxy": [float(value) for value in bbox],
                            "score": float(score),
                            "class_id": int(class_id),
                        }
                    )
            super().update_metrics(preds, batch)

        def finalize_metrics(self) -> None:
            super().finalize_metrics()
            capture_file = Path(self.save_dir) / "native_capture.json"
            capture_file.write_text(
                json.dumps(
                    {
                        "coordinate_space": "native_validation_tensor_pixels",
                        "geometry": self.native_geometry,
                        "predictions": self.native_predictions,
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

    NativeValidationSpaceCaptureValidator.__name__ = (
        f"NativeValidationSpace{base_validator.__name__}"
    )
    return NativeValidationSpaceCaptureValidator


def build_native_space_artifacts(
    *,
    capture: Mapping[str, Any],
    canonical_annotation: Mapping[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    canonical_images = list(canonical_annotation.get("images", []))
    canonical_by_name = {
        str(image["file_name"]): image for image in canonical_images
    }
    if len(canonical_by_name) != len(canonical_images):
        raise ValueError("Canonical annotation contains duplicate image names.")

    geometry_rows = list(capture.get("geometry", []))
    geometry_by_name: dict[str, Mapping[str, Any]] = {}
    for row in geometry_rows:
        file_name = str(row["file_name"])
        if file_name in geometry_by_name:
            raise ValueError(f"duplicate geometry image: {file_name}")
        if file_name not in canonical_by_name:
            raise ValueError(f"unknown image in geometry: {file_name}")
        geometry_by_name[file_name] = row
    missing_geometry = sorted(set(canonical_by_name) - set(geometry_by_name))
    if missing_geometry:
        raise ValueError(f"missing geometry images: {missing_geometry[:5]}")

    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    for canonical_image in canonical_images:
        file_name = str(canonical_image["file_name"])
        row = geometry_by_name[file_name]
        native_height, native_width = (int(value) for value in row["native_shape"])
        original_height, original_width = (
            int(value) for value in row["original_shape"]
        )
        if (
            original_height != int(canonical_image["height"])
            or original_width != int(canonical_image["width"])
        ):
            raise ValueError(f"original shape mismatch for {file_name}")
        image_id = int(canonical_image["id"])
        images.append(
            {
                "id": image_id,
                "file_name": file_name,
                "width": native_width,
                "height": native_height,
                "original_width": original_width,
                "original_height": original_height,
                "ratio_pad": _plain_ratio_pad(row["ratio_pad"]),
            }
        )
        gt_boxes = list(row["gt_bboxes_xyxy"])
        gt_classes = list(row["gt_classes"])
        if len(gt_boxes) != len(gt_classes):
            raise ValueError(f"GT box/class count mismatch for {file_name}")
        for bbox_xyxy, class_id in zip(gt_boxes, gt_classes):
            bbox = xyxy_to_xywh(bbox_xyxy)
            annotations.append(
                {
                    "id": len(annotations) + 1,
                    "image_id": image_id,
                    "category_id": int(class_id) + 1,
                    "bbox": bbox,
                    "area": bbox[2] * bbox[3],
                    "iscrowd": 0,
                }
            )

    predictions: list[dict[str, Any]] = []
    for row in capture.get("predictions", []):
        file_name = str(row["file_name"])
        if file_name not in canonical_by_name:
            raise ValueError(f"unknown image in predictions: {file_name}")
        predictions.append(
            {
                "image_id": int(canonical_by_name[file_name]["id"]),
                "category_id": int(row["class_id"]) + 1,
                "bbox": xyxy_to_xywh(row["bbox_xyxy"]),
                "score": float(row["score"]),
            }
        )

    geometry = {
        "protocol": "Ultralytics native validation geometry v1",
        "coordinate_space": "native_validation_tensor_pixels",
        "imgsz": IMAGE_SIZE,
        "batch": BATCH_SIZE,
        "rect": True,
        "images": images,
        "annotations": annotations,
        "categories": list(canonical_annotation.get("categories", [])),
    }
    return geometry, predictions

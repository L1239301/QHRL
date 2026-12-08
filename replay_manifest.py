from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qhrl.class_contract import CLASS_NAMES, validate_shiprs_class_contract  # noqa: E402


DEFAULT_DATASET_ROOT = ROOT / "outputs" / "dataset"
DEFAULT_ANALYSIS_DIR = ROOT / "analysis" / "qhir_v2_allclass"
DEFAULT_DATASET_OUTPUT_DIR = ROOT / "datasets" / "qhir_v2_allclass"
DEFAULT_HARD_SCORE_CSV = DEFAULT_ANALYSIS_DIR / "qhir_v2_allclass_train_hard_images.csv"
DEFAULT_BASELINE_WEIGHTS = ROOT / "runs" / "yolo11n-baseline-scratch-640" / "weights" / "last.pt"
ALL_CLASS_IDS = tuple(CLASS_NAMES)
CLASS_POLICY = "ALL_CLASSES"
IMAGE_SUFFIXES = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}
REPLAY_TWICE = 191
REPLAY_THRICE = 188


def collect_train_images(dataset_root: Path) -> list[Path]:
    train_dir = dataset_root / "images" / "train"
    if not train_dir.exists():
        raise FileNotFoundError(f"train image directory not found: {train_dir}")
    return sorted(path for path in train_dir.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)


def read_hard_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"QHIR-v2 all-class hard-score csv not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise AssertionError(f"QHIR-v2 all-class hard-score csv is empty: {path}")
    return rows


def hard_score(row: dict[str, object]) -> float:
    return float(row.get("image_hard_score", 0.0) or 0.0)


def assign_qhir_replay_counts(
    rows: list[dict[str, object]],
    replay_twice: int = REPLAY_TWICE,
    replay_thrice: int = REPLAY_THRICE,
) -> list[dict[str, object]]:
    if replay_twice < 0 or replay_thrice < 0:
        raise ValueError("replay counts must be non-negative")
    if replay_twice + replay_thrice > len(rows):
        raise ValueError("requested repeated images exceed available train images")

    images = [str(row["image"]) for row in rows]
    if len(images) != len(set(images)):
        raise AssertionError("QHIR-v2 hard-score csv contains duplicate image rows")

    ranked = sorted(rows, key=lambda row: (-hard_score(row), str(row["image"])))
    replay3 = {str(row["image"]) for row in ranked[:replay_thrice]}
    replay2 = {str(row["image"]) for row in ranked[replay_thrice : replay_thrice + replay_twice]}
    ranks = {str(row["image"]): rank for rank, row in enumerate(ranked, start=1)}

    assigned = []
    for row in rows:
        image = str(row["image"])
        replay_count = 3 if image in replay3 else 2 if image in replay2 else 1
        assigned.append({**row, "qhir_rank": ranks[image], "replay_count": replay_count})
    return assigned


def order_hard_rows_by_train_images(rows: list[dict[str, str]], train_images: list[Path]) -> list[dict[str, str]]:
    row_by_image = {str(Path(row["image"])): row for row in rows}
    train_image_texts = [str(path) for path in train_images]
    train_image_set = set(train_image_texts)
    missing = [image for image in train_image_texts if image not in row_by_image]
    extras = [image for image in row_by_image if image not in train_image_set]
    if missing:
        raise AssertionError(f"hard-score csv missing train image: {missing[0]}")
    if extras:
        raise AssertionError(f"hard-score csv contains non-train image: {extras[0]}")
    return [row_by_image[image] for image in train_image_texts]


def build_replay_entries(rows: list[dict[str, object]]) -> list[str]:
    entries: list[str] = []
    for row in rows:
        entries.extend([str(row["image"])] * int(row["replay_count"]))
    return entries


def write_text_list(path: Path, entries: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(entries) + "\n", encoding="utf-8")


def write_summary_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    preferred = ["image", "label", "qhir_rank", "replay_count", "image_hard_score"]
    for key in preferred:
        if any(key in row for row in rows) and key not in fieldnames:
            fieldnames.append(key)
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def metadata_record(train_list: Path, hard_score_csv: Path, baseline_weights: Path) -> dict[str, object]:
    return {
        "method": "QHIR-v2-allclass",
        "class_policy": CLASS_POLICY,
        "class_names": [CLASS_NAMES[class_id] for class_id in ALL_CLASS_IDS],
        "class_ids": list(ALL_CLASS_IDS),
        "split_used_for_selection": "train",
        "val_test_used_for_selection": False,
        "manual_class_filtering": False,
        "mining_source_method": "YOLO11n clean baseline final checkpoint",
        "mining_source_split": "train",
        "mining_source_weights": str(baseline_weights),
        "checkpoint_selection": "fixed final epoch; no validation checkpoint selection",
        "hard_score_csv": str(hard_score_csv),
        "hard_score_formula": (
            "1.5*missed_all_gt + 1.0*low_iou_matched_all_gt + "
            "1.0*class_wrong_matched_all_gt + 0.5*high_conf_fp"
        ),
        "replay_twice": REPLAY_TWICE,
        "replay_thrice": REPLAY_THRICE,
        "expected_train_entries": 2765,
        "expected_replay_distribution": {"1": 1819, "2": 191, "3": 188},
        "generator_script": Path(__file__).name,
        "train_list": str(train_list),
    }


def write_metadata_json(path: Path, train_list: Path, hard_score_csv: Path, baseline_weights: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(metadata_record(train_list, hard_score_csv, baseline_weights), indent=2) + "\n",
        encoding="utf-8",
    )


def write_metadata_csv(path: Path, train_list: Path, hard_score_csv: Path, baseline_weights: Path) -> None:
    record = metadata_record(train_list, hard_score_csv, baseline_weights)
    row = {
        **record,
        "class_names": "|".join(record["class_names"]),
        "class_ids": ",".join(str(class_id) for class_id in record["class_ids"]),
        "expected_replay_distribution": json.dumps(record["expected_replay_distribution"], separators=(",", ":")),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)


def write_qhir_data_yaml(path: Path, dataset_root: Path, train_list: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    names_block = "\n".join(f"  {class_id}: '{name}'" for class_id, name in CLASS_NAMES.items())
    text = (
        f"path: {dataset_root.as_posix()}\n"
        f"train: {train_list.as_posix()}\n"
        "val: images/val\n"
        "test: images/test\n"
        "nc: 24\n"
        "names:\n"
        f"{names_block}\n"
    )
    path.write_text(text, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create the frozen QHIR-v2 all-class replay dataset.")
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--analysis-dir", type=Path, default=DEFAULT_ANALYSIS_DIR)
    parser.add_argument("--dataset-output-dir", type=Path, default=DEFAULT_DATASET_OUTPUT_DIR)
    parser.add_argument("--hard-score-csv", type=Path, default=DEFAULT_HARD_SCORE_CSV)
    parser.add_argument("--baseline-weights", type=Path, default=DEFAULT_BASELINE_WEIGHTS)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_root = args.dataset_root.resolve()
    analysis_dir = args.analysis_dir.resolve()
    dataset_output_dir = args.dataset_output_dir.resolve()
    hard_score_csv = args.hard_score_csv.resolve()
    baseline_weights = args.baseline_weights.resolve()

    if baseline_weights.name != "last.pt":
        raise AssertionError(f"QHIR-v2-allclass requires last.pt, got: {baseline_weights.name}")
    validate_shiprs_class_contract(dataset_root / "data.yaml")
    print("[ClassContract] PASS: 24 classes, ALL_CLASSES scoring")
    train_images = collect_train_images(dataset_root)
    hard_rows = order_hard_rows_by_train_images(read_hard_rows(hard_score_csv), train_images)
    assigned_rows = assign_qhir_replay_counts(hard_rows, REPLAY_TWICE, REPLAY_THRICE)
    entries = build_replay_entries(assigned_rows)

    train_list = dataset_output_dir / "train_qhir_v2_allclass.txt"
    data_yaml = dataset_output_dir / "data_qhir_v2_allclass.yaml"
    summary_csv = analysis_dir / "train_qhir_v2_allclass_summary.csv"
    metadata_csv = analysis_dir / "qhir_v2_allclass_dataset_meta.csv"
    metadata_json = analysis_dir / "qhir_v2_allclass_dataset_meta.json"

    write_text_list(train_list, entries)
    write_qhir_data_yaml(data_yaml, dataset_root, train_list)
    write_summary_csv(summary_csv, assigned_rows)
    write_metadata_csv(metadata_csv, train_list, hard_score_csv, baseline_weights)
    write_metadata_json(metadata_json, train_list, hard_score_csv, baseline_weights)

    distribution = Counter(int(row["replay_count"]) for row in assigned_rows)
    print("method = QHIR-v2-allclass")
    print(f"class_policy = {CLASS_POLICY}")
    print(f"class_ids = {ALL_CLASS_IDS}")
    print(f"mining_source_weights = {baseline_weights}")
    print("selection_split = train")
    print("val_test_used_for_selection = False")
    print(f"original_train_images = {len(train_images)}")
    print(f"qhir_train_entries = {len(entries)}")
    print(f"unique_qhir_images = {len(assigned_rows)}")
    print(f"replay_distribution = {dict(sorted(distribution.items()))}")
    print(f"train_list = {train_list}")
    print(f"data_yaml = {data_yaml}")
    print(f"summary_csv = {summary_csv}")
    print(f"metadata_json = {metadata_json}")


if __name__ == "__main__":
    main()

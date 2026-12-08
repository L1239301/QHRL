from __future__ import annotations

import re
from pathlib import Path

import yaml

DEFAULT_DATA_YAML = Path(__file__).resolve().parents[1] / "outputs/dataset/data.yaml"
EXPECTED_NUM_CLASSES = 24

CLASS_NAMES: dict[int, str] = {
    0: "Ship",
    1: "Warship",
    2: "Submarine",
    3: "Aircraft carrier",
    4: "Cruiser",
    5: "Destroyer",
    6: "Frigate",
    7: "Patrol",
    8: "Landing",
    9: "Commander",
    10: "Auxiliary Ships",
    11: "Merchant",
    12: "Container Ship",
    13: "RoRo",
    14: "Cargo",
    15: "Barge",
    16: "Tugboat",
    17: "Ferry",
    18: "Yacht",
    19: "Sailboat",
    20: "Fishing Vessel",
    21: "Oil Tanker",
    22: "Hovercraft",
    23: "Motorboat",
}

SIZE_WEAK_NAMES = (
    "Ship",
    "Merchant",
    "Barge",
    "Tugboat",
    "Ferry",
    "Sailboat",
    "Fishing Vessel",
    "Motorboat",
)

QHIR_FOCUS_NAMES = (
    "Ship",
    "Patrol",
    "Merchant",
    "Barge",
    "Ferry",
    "Sailboat",
    "Fishing Vessel",
    "Motorboat",
)


def class_ids_for_names(class_names: dict[int, str], target_names: tuple[str, ...]) -> tuple[int, ...]:
    """Resolve class ids from names so experiment policies do not hand-code bare ids."""
    name_to_id = {name: class_id for class_id, name in class_names.items()}
    missing = [name for name in target_names if name not in name_to_id]
    if missing:
        raise KeyError(f"class names missing from dataset contract: {missing}")
    return tuple(name_to_id[name] for name in target_names)


SIZE_WEAK_IDS = class_ids_for_names(CLASS_NAMES, SIZE_WEAK_NAMES)
QHIR_FOCUS_IDS = class_ids_for_names(CLASS_NAMES, QHIR_FOCUS_NAMES)


def load_class_names(data_yaml: Path = DEFAULT_DATA_YAML) -> list[str]:
    """Load class names from a YOLO data.yaml as a list indexed by class id."""
    data_yaml = Path(data_yaml)
    if not data_yaml.exists():
        raise FileNotFoundError(f"data yaml not found: {data_yaml}")

    data = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    names = data.get("names") if isinstance(data, dict) else None
    if isinstance(names, dict):
        class_names = [str(names[i]) for i in range(len(names))]
    elif isinstance(names, list):
        class_names = [str(name) for name in names]
    else:
        raise TypeError(f"unsupported names format in {data_yaml}: {type(names)}")

    if len(class_names) != EXPECTED_NUM_CLASSES:
        raise AssertionError(f"expected {EXPECTED_NUM_CLASSES} classes, got {len(class_names)}")
    return class_names


def names_to_ids(class_names: list[str], target_names: tuple[str, ...]) -> tuple[int, ...]:
    """Resolve ids from a class-name list."""
    name_to_id = {name: class_id for class_id, name in enumerate(class_names)}
    missing = [name for name in target_names if name not in name_to_id]
    if missing:
        raise AssertionError(f"missing class names in data yaml: {missing}")
    return tuple(name_to_id[name] for name in target_names)


def get_size_weak_ids(data_yaml: Path = DEFAULT_DATA_YAML) -> tuple[int, ...]:
    """Return SIZE_WEAK ids resolved from the provided data.yaml."""
    return names_to_ids(load_class_names(data_yaml), SIZE_WEAK_NAMES)


def get_qhir_focus_ids(data_yaml: Path = DEFAULT_DATA_YAML) -> tuple[int, ...]:
    """Return QHIR_FOCUS ids resolved from the provided data.yaml."""
    return names_to_ids(load_class_names(data_yaml), QHIR_FOCUS_NAMES)


def load_dataset_class_names(data_yaml: Path = DEFAULT_DATA_YAML) -> dict[int, str]:
    """Read the simple ShipRS data.yaml names block and return id-to-name mapping."""
    data_yaml = Path(data_yaml)
    if not data_yaml.exists():
        raise FileNotFoundError(f"data yaml not found: {data_yaml}")

    try:
        return {class_id: name for class_id, name in enumerate(load_class_names(data_yaml))}
    except Exception:
        pass

    names: dict[int, str] = {}
    pattern = re.compile(r"^\s*(\d+):\s*['\"]?(.+?)['\"]?\s*$")
    for line in data_yaml.read_text(encoding="utf-8").splitlines():
        match = pattern.match(line)
        if match:
            names[int(match.group(1))] = match.group(2)
    return names


def _require_exact_names(dataset_names: dict[int, str]) -> None:
    if dataset_names != CLASS_NAMES:
        expected = ", ".join(f"{i}:{name}" for i, name in CLASS_NAMES.items())
        actual = ", ".join(f"{i}:{name}" for i, name in sorted(dataset_names.items()))
        raise AssertionError(f"ShipRS class contract mismatch. expected [{expected}], got [{actual}]")


def validate_shiprs_class_contract(data_yaml: Path = DEFAULT_DATA_YAML) -> dict[str, object]:
    """Validate dataset class ids and return the experiment class-policy report."""
    dataset_names = load_dataset_class_names(data_yaml)
    _require_exact_names(dataset_names)

    size_weak_ids = class_ids_for_names(dataset_names, SIZE_WEAK_NAMES)
    qhir_focus_ids = class_ids_for_names(dataset_names, QHIR_FOCUS_NAMES)

    if 7 in size_weak_ids or 16 not in size_weak_ids:
        raise AssertionError("SIZE_WEAK must include Tugboat=16 and exclude Patrol=7")
    if 7 not in qhir_focus_ids or 16 in qhir_focus_ids:
        raise AssertionError("QHIR_FOCUS must include Patrol=7 and exclude Tugboat=16")

    return {
        "data_yaml": str(Path(data_yaml)),
        "class_count": len(dataset_names),
        "size_weak_names": SIZE_WEAK_NAMES,
        "size_weak_ids": size_weak_ids,
        "qhir_focus_names": QHIR_FOCUS_NAMES,
        "qhir_focus_ids": qhir_focus_ids,
        "val_test_used_for_selection": False,
    }


def assert_shiprs_class_contract(data_yaml: Path = DEFAULT_DATA_YAML) -> None:
    """Fail fast when class ids or policy membership drift from the ShipRS contract."""
    report = validate_shiprs_class_contract(data_yaml)
    print("[ClassContract] PASS")
    print(f"SIZE_WEAK_NAMES = {report['size_weak_names']}")
    print(f"SIZE_WEAK_IDS = {report['size_weak_ids']}")
    print(f"QHIR_FOCUS_NAMES = {report['qhir_focus_names']}")
    print(f"QHIR_FOCUS_IDS = {report['qhir_focus_ids']}")

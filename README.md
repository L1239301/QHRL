# QHRL YOLO

Core training and evaluation code for **QHRL-YOLO: Fine-grained ship detection in optical remote sensing imagery with quality-guided hard image replay and local residual refinement** (Sensors manuscript sensors-4698244).

## Contents

- `qhrl/lrdi.py`: the P3/P4 LRDI-Refine modules, extracted from the author implementation without changing their class bodies. The internal class names `WBFPNP3` and `WBFPNP4` correspond to LRDI-Refine.
- `qhrl/replay_mining.py` and `replay_manifest.py`: Train-only residual scoring and whole-image replay allocation. Historical internal names `QHIR-v2-allclass` refer to QH-Replay.
- `configs/`: model definitions and recorded Baseline, QH-only, LRDI-only and full-model training settings.
- `scripts/`: portable data preparation, training, mining and evaluation entry points.
- `data/`: audited split definitions, small converted annotation records, fixed replay lists and the frozen clean-Test evaluation coordinate frame. Original images are downloaded separately.

This compact release covers the core method on ShipRSImageNet. It does not package external detector implementations, all exploratory experiments, trained weights, or a complete automation of every table in the manuscript. Recorded primary checkpoints and dedicated clean-Validation paired experiments are distinct studies. See `configs/recorded_protocols.json` for the settings represented here.

## Environment

Use Python 3.10 and install PyTorch/torchvision for your CUDA installation. The author environment currently contains PyTorch 2.8.0+cu128 and torchvision 0.23.0+cu128. The remaining observed versions are in `configs/environment_observed.json`.

```bash
python -m pip install -r requirements.txt
```

Ultralytics is pinned to **8.4.37**. `qhrl/runtime.py` registers the two custom layers and the required model-parser channel rule in memory. It does not replace the installed library files. Use the supplied entry points so this registration occurs before model construction or loading.

## Prepare images and the audited splits

Download [ShipRSImageNet](https://github.com/zzndream/ShipRSImageNet). Point `--images-root` to one local copy of its image files; filenames are matched recursively. The package supplies the converted 24-class HBB YOLO label records used by these split lists. Images are not included.

```bash
python scripts/prepare_data.py --images-root /path/to/ShipRSImageNet/images
```

This creates `outputs/dataset`, using hard links where possible and copying otherwise. The clean Train/Validation/Test lists contain **2198/547/681** images. The fixed original replay list has **2765** entries and **2198** unique images. It preserves repeat order and multiplicities.

The separate historical 550-image Validation list is retained to describe the original primary checkpoint-selection protocol. It is not the clean Validation split. Configurations in `configs/training` explicitly select one of these memberships. An independent clean Test was not available to retrospectively validate the original Test-informed platform choice.

## Train

Run one configuration at a time. The training budget is the single visible `EPOCHS = 300` constant in `scripts/train.py`. Settings are copied from actual training records. Training starts from scratch, with batch size 8 and 640-pixel inputs.

```bash
python scripts/train.py --config configs/training/baseline_seed42.yaml --device 0
python scripts/train.py --config configs/training/qh_only_seed42.yaml --device 0
python scripts/train.py --config configs/training/lrdi_only_seed42.yaml --device 0
python scripts/train.py --config configs/training/full_seed42.yaml --device 0
```

The provided full-model configuration uses clean Validation. For a new clean-Validation Baseline run, change the configuration's `validation` field from `historical` to `clean` before training. Such a new run uses a different selection protocol from the retained historical Baseline checkpoints. A new training run is not guaranteed to reproduce an archived rounded score exactly.

## Generate a new replay policy

The fixed replay lists allow training without rerunning the miner. To regenerate a policy, train the baseline and supply its final-epoch `last.pt`. Mining uses Train only, prediction confidence 0.25, NMS IoU 0.70, and the archived residual matching/allocation rules.

```bash
python scripts/mine_replay.py --weights outputs/runs/baseline_seed42_300ep/weights/last.pt --device 0
```

The newly generated YAML and list are written under `outputs/new_replay`; the distributed fixed manifest is not overwritten. To use the generated policy, pass `--data outputs/new_replay/qh_generated_clean.yaml` to `scripts/train.py`.

## Evaluate

Supply a checkpoint from your training run. This code release does not include model weights.

```bash
python scripts/evaluate.py --weights outputs/runs/full_seed42_300ep/weights/best.pt --device 0
```

The evaluator reports native AP separately from standard COCO AP. It captures unrounded post-NMS predictions, verifies labels against the frozen 681-image/3384-object clean-Test geometry, and maps predictions to that coordinate frame. Standard COCO evaluation uses unmodified `pycocotools` defaults, including `maxDets = [1, 10, 100]`; the native prediction cap is 300. These AP values are not interchangeable. The script does not calculate the manuscript's shared-threshold Precision/Recall, timing benchmark, or every archived diagnostic.

## Sources

The compact modules and evaluation functions are extracted from the author experiment code. Portable command-line wrappers and runtime registration were added for this release. The dependency framework is [Ultralytics](https://github.com/ultralytics/ultralytics), version 8.4.37. The existing AGPL-3.0 license is retained in `LICENSE`. ShipRSImageNet images and original annotations are credited to the dataset authors and downloaded from their repository.

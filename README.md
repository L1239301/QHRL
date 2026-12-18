# QHRL

Core implementation of **QHRL** for fine-grained ship detection in optical remote sensing imagery. This repository provides QH-Replay and LRDI-Refine for ShipRSImageNet.

## Quick start

Use Python 3.10 with PyTorch and torchvision for your CUDA installation. See the [tested environment](configs/environment_observed.json).

From the repository root, install the dependencies and prepare a local copy of [ShipRSImageNet](https://github.com/zzndream/ShipRSImageNet).

```bash
python -m pip install -r requirements.txt
python scripts/prepare_data.py --images-root /path/to/ShipRSImageNet/images
python scripts/train.py --config configs/training/full_seed42.yaml --device 0
python scripts/evaluate.py --weights /path/to/best.pt --device 0
```

Use the checkpoint produced by your training run. Evaluation reports standard COCO AP and native AP separately.

## Experiment files

- [Training configurations](configs/training/) and [recorded protocols](configs/recorded_protocols.json) specify the settings and validation split for each run.
- [Data files](data/) contain audited splits, labels, and fixed replay manifests. The [replay mining script](scripts/mine_replay.py) generates a new manifest from a baseline checkpoint.

Released under the [AGPL-3.0 license](LICENSE).

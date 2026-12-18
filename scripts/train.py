"""Train one configuration. Edit the single EPOCHS constant to change the budget."""
import argparse
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
EPOCHS=300


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True,
                        help='Training YAML from configs/training or your own configuration')
    parser.add_argument('--dataset-root',type=Path,default=ROOT/'outputs/dataset')
    parser.add_argument('--data',type=Path,help='Explicit generated dataset YAML, e.g. a newly mined replay policy')
    parser.add_argument('--device',default='0')
    args=parser.parse_args()

    import yaml
    case=yaml.safe_load(args.config.read_text(encoding='utf-8'))
    from qhrl.runtime import configure
    configure(case['seed'])
    from ultralytics import YOLO
    policy=case['replay'] or 'baseline'
    data=args.data.resolve() if args.data else args.dataset_root.resolve()/f'{policy}_{case["validation"]}.yaml'
    if not data.is_file():raise FileNotFoundError(f'Run prepare_data.py first: {data}')
    model=YOLO(str(ROOT/case['model']),task='detect')
    options=dict(case['train'])
    options.update(epochs=EPOCHS,seed=case['seed'],data=str(data),device=args.device,
                   project=str(ROOT/'outputs/runs'),name=f'{args.config.stem}_{EPOCHS}ep',
                   exist_ok=False,resume=False)
    model.train(**options)


if __name__=='__main__':main()

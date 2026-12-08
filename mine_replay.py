"""Generate a fresh replay manifest from a baseline final checkpoint using Train only."""
import argparse
from pathlib import Path
import sys
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights',type=Path,required=True,help='Baseline final-epoch last.pt')
    parser.add_argument('--dataset-root',type=Path,default=ROOT/'outputs/dataset')
    parser.add_argument('--output',type=Path,default=ROOT/'outputs/new_replay')
    parser.add_argument('--device',default='0')
    args=parser.parse_args()
    from qhrl.runtime import configure
    configure(42)
    from qhrl.replay_mining import mine_hard_images,write_mining_metadata
    from qhrl.replay_manifest import assign_qhir_replay_counts,build_replay_entries,write_summary_csv
    args.output.mkdir(parents=True,exist_ok=True)
    score_file=args.output/'train_residual_scores.csv'
    rows=mine_hard_images(args.dataset_root.resolve(),args.weights.resolve(),score_file,
                          'train',640,0.25,0.70,300,args.device,8,chunk_size=64)
    assigned=assign_qhir_replay_counts(rows)
    entries=build_replay_entries(assigned)
    if len(entries)!=2765:raise ValueError('Expected the fixed 2198 + 567 replay-entry budget.')
    manifest=(args.output/'train_replay.txt').resolve()
    manifest.write_text('\n'.join(entries)+'\n',encoding='utf-8')
    write_summary_csv(args.output/'ranked_replay.csv',assigned)
    write_mining_metadata(args.output/'mining_protocol.json',args.weights,'train',score_file,8,64)
    for validation in ['clean','historical']:
        path=args.dataset_root.resolve()/f'qh_original_{validation}.yaml'
        data=yaml.safe_load(path.read_text(encoding='utf-8'));data['train']=manifest.as_posix()
        (args.output/f'qh_generated_{validation}.yaml').write_text(yaml.safe_dump(data,sort_keys=False),encoding='utf-8')
    print('Fresh replay files saved to',args.output)
    print('To train with this newly mined policy, use its generated YAML explicitly as the training data.')


if __name__=='__main__':main()

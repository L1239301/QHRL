"""Bind public image files to the supplied split lists and YOLO annotations."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    import yaml
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images-root',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=ROOT/'outputs/dataset')
    args=parser.parse_args()
    source=args.images_root.resolve()
    destination=args.output.resolve()
    if not source.is_dir():raise FileNotFoundError(source)
    if destination==source or source.is_relative_to(destination) or destination.is_relative_to(source):
        raise ValueError('Choose separate image-source and prepared-output directories.')
    labels=json.loads((ROOT/'data/yolo_labels.json').read_text(encoding='utf-8'))
    required={Path(s).name for s in labels}
    indexed={}
    ambiguous=set()
    for p in source.rglob('*'):
        if p.is_file() and p.name in required:
            if p.name in indexed and not os.path.samefile(indexed[p.name],p):ambiguous.add(p.name)
            else:indexed[p.name]=p
    missing=required-indexed.keys()
    if missing:raise FileNotFoundError(f'{len(missing)} required images are missing, e.g. {sorted(missing)[:5]}')
    if ambiguous:raise ValueError(f'Use one dataset image source, avoiding duplicated copies: {sorted(ambiguous)[:5]}')
    for relative,annotation in labels.items():
        target=destination/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():
            if target.read_bytes()!=indexed[target.name].read_bytes():raise FileExistsError(target)
        else:
            try:os.link(indexed[target.name],target)
            except OSError:shutil.copy2(indexed[target.name],target)
        label=destination/relative.replace('images/','labels/',1)
        label=label.with_suffix('.txt');label.parent.mkdir(parents=True,exist_ok=True)
        if label.exists() and label.read_text(encoding='utf-8')!=annotation:raise FileExistsError(label)
        label.write_text(annotation,encoding='utf-8')
    lists={}
    for category in ['splits','replay']:
        for manifest in sorted((ROOT/'data'/category).glob('*.txt')):
            lines=[(destination/s).as_posix() for s in manifest.read_text(encoding='utf-8').splitlines() if s]
            target=destination/'manifests'/category/manifest.name
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_text('\n'.join(lines)+'\n',encoding='utf-8')
            lists[category+'/'+manifest.stem]=target.as_posix()
    names={int(k):v for k,v in json.loads((ROOT/'data/classes.json').read_text(encoding='utf-8')).items()}
    for validation,key in [('clean','val'),('historical','val_historical_550')]:
        for policy in ['baseline']+[p.stem for p in (ROOT/'data/replay').glob('*.txt')]:
            data={'path':destination.as_posix(),
                  'train':lists['splits/train'] if policy=='baseline' else lists['replay/'+policy],
                  'val':lists['splits/'+key],'test':lists['splits/test'],'nc':24,'names':names}
            (destination/f'{policy}_{validation}.yaml').write_text(yaml.safe_dump(data,sort_keys=False),encoding='utf-8')
    shutil.copy2(destination/'baseline_clean.yaml',destination/'data.yaml')
    print('Prepared clean Train/Validation/Test = 2198/547/681.')
    print('Historical 550-image Validation is separate; see configs/recorded_protocols.json.')
    print(destination)


if __name__=='__main__':main()

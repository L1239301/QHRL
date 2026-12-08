"""Evaluate a user-supplied checkpoint under the documented native and standard COCO protocols."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights',type=Path,required=True)
    parser.add_argument('--data',type=Path,default=ROOT/'outputs/dataset/baseline_clean.yaml')
    parser.add_argument('--device',default='0')
    parser.add_argument('--name',default='checkpoint_test')
    args=parser.parse_args()
    if not args.weights.is_file():raise FileNotFoundError(args.weights)
    from qhrl.runtime import configure
    configure(42)
    from ultralytics import YOLO
    from qhrl.native_capture import build_capture_validator
    from qhrl.score_capture import score_clean_shiprs_capture
    model=YOLO(str(args.weights.resolve()),task='detect')
    metrics=model.val(data=str(args.data.resolve()),split='test',imgsz=640,batch=8,workers=0,
                      device=args.device,conf=0.001,iou=0.7,max_det=300,rect=True,half=False,
                      plots=False,verbose=False,save_json=False,project=str(ROOT/'outputs/evaluation'),
                      name=args.name,exist_ok=False,validator=build_capture_validator(model._smart_load('validator')))
    raw=json.loads((Path(metrics.save_dir)/'native_capture.json').read_text(encoding='utf-8'))
    scored=score_clean_shiprs_capture(raw)
    result={'native_AP50':float(metrics.box.map50)*100,'native_AP50_95':float(metrics.box.map)*100,
            'standard_COCO_AP50':scored['AP50'],'standard_COCO_AP50_95':scored['AP50_95'],
            'native_max_detections':300,'standard_COCO_maxDets':[1,10,100]}
    target=Path(metrics.save_dir)/'metrics.json'
    target.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()

import json
from contextlib import redirect_stdout
from pycocotools.cocoeval import COCOeval

def evaluate(ground_truth, payload, output_log):
    predictions = json.loads(payload)
    if not predictions:
        raise ValueError('Prediction record is empty')
    for row in predictions:
        if row['image_id'] not in ground_truth.imgs or row['category_id'] not in ground_truth.cats:
            raise ValueError(f'Prediction lies outside evaluation IDs: {row}')
    with redirect_stdout(output_log):
        evaluation = COCOeval(ground_truth, ground_truth.loadRes(predictions), 'bbox')
        assert evaluation.params.maxDets == [1, 10, 100]
        evaluation.evaluate()
        evaluation.accumulate()
        evaluation.summarize()
    return {
        name: round(float(stat) * 100, 8)
        for name, stat in zip(('AP50_95', 'AP50', 'AP75', 'AP_small', 'AP_medium', 'AP_large'), evaluation.stats[:6])
    }

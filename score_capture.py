import hashlib, io, json
from pycocotools.coco import COCO
from qhrl.coco_evaluation import evaluate
from qhrl.native_capture import build_native_space_artifacts

def score_clean_shiprs_capture(raw):
    from collections import defaultdict

    import numpy as np

    from qhrl.geometry import GEOMETRY, test_geometry

    frozen, _ = test_geometry()
    canonical = {
        'images': [
            dict(id=image['id'], file_name=image['file_name'],
                 height=image['original_height'], width=image['original_width'])
            for image in frozen['images']
        ],
        'categories': frozen['categories'],
    }
    captured, predictions = build_native_space_artifacts(capture=raw, canonical_annotation=canonical)
    transforms = {}
    for actual, expected in zip(captured['images'], frozen['images']):
        if any(actual[k] != expected[k] for k in ('id', 'file_name', 'original_width', 'original_height')):
            raise ValueError(f"Clean Test image geometry mismatch for {expected['file_name']}")
        # Removing six images can change rectangular batch padding. The
        # Ultralytics ratio is (height, width), and padding is (left, top).
        (from_y, from_x), (from_left, from_top) = actual['ratio_pad']
        (to_y, to_x), (to_left, to_top) = expected['ratio_pad']
        values = (from_y, from_x, from_left, from_top, to_y, to_x, to_left, to_top)
        if not np.isfinite(values).all() or min(from_y, from_x, to_y, to_x) <= 0:
            raise ValueError(f"Invalid resize or padding for {expected['file_name']}")
        scale_x, scale_y = to_x / from_x, to_y / from_y
        transforms[actual['id']] = (scale_x, scale_y, to_left - from_left * scale_x, to_top - from_top * scale_y)

    def to_frozen(row):
        scale_x, scale_y, dx, dy = transforms[row['image_id']]
        x, y, w, h = row['bbox']
        return {**row, 'bbox': [x * scale_x + dx, y * scale_y + dy, w * scale_x, h * scale_y]}

    def grouped_boxes(annotations):
        groups = defaultdict(list)
        for row in annotations:
            groups[row['image_id'], row['category_id']].append(row['bbox'])
        return groups

    actual_boxes = grouped_boxes(to_frozen(row) for row in captured['annotations'])
    expected_boxes = grouped_boxes(frozen['annotations'])
    if actual_boxes.keys() != expected_boxes.keys() or any(
        len(actual_boxes[key]) != len(boxes)
        or not np.allclose(sorted(actual_boxes[key]), sorted(boxes), rtol=0, atol=1e-3)
        for key, boxes in expected_boxes.items()
    ):
        raise ValueError('The clean Test labels differ from the frozen COCO ground truth.')

    truth = COCO()
    truth.dataset = frozen
    truth.dataset.setdefault('info', {})
    truth.createIndex()
    metrics = evaluate(truth, json.dumps([to_frozen(row) for row in predictions]), io.StringIO())
    return {'coco_geometry_binding': hashlib.sha256(GEOMETRY.read_bytes()).hexdigest(), **metrics}

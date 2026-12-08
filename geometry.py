import json
from pathlib import Path

GEOMETRY=Path(__file__).resolve().parents[1]/'data/test_geometry.json'


def test_geometry():
    frozen=json.loads(GEOMETRY.read_text(encoding='utf-8'))
    if len(frozen['images'])!=681 or len(frozen['annotations'])!=3384:
        raise ValueError('Unexpected clean Test geometry.')
    return frozen,{im['file_name']:im['id'] for im in frozen['images']}


"""Read-only audit of README numbers, local assets and recorded provenance."""
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / '09_semantic_fpn_coco'
REPORT = ROOT / 'report'
ASSETS = REPORT / 'assets'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def value(number, digits=2, percent=False):
    return f'{number * (100 if percent else 1):.{digits}f}'.replace('.', ',') + ('%' if percent else '')


text = (REPORT / 'README.md').read_text(encoding='utf-8')
rows = [[cell.strip().replace('**', '') for cell in line.strip('|').split('|')]
        for line in text.splitlines() if line.startswith('|')]
splits = {name: (REPO / '07_fpn_expanded/splits' / f'{name}.txt').read_text().split()
          for name in ('train', 'val', 'test')}
assert [len(splits[name]) for name in ('train', 'val', 'test')] == [700, 30, 30]
assert all(set(splits[a]).isdisjoint(splits[b]) for a, b in (('train', 'val'), ('train', 'test'), ('val', 'test')))
manifest = read(REPO / '07_fpn_expanded/splits/prepared.json')
counts = np.zeros(7, dtype=np.int64)
lookup = np.zeros(256, dtype=np.uint8)
lookup[[5, 9, 11, 16, 18, 20]] = np.arange(1, 7)
lookup[255] = 255
for image_id in splits['test']:
    raw = np.array(Image.open(REPO / '01_raw_data/VOCdevkit/VOC2012/SegmentationClass' / f'{image_id}.png'))
    mapped = lookup[raw]
    counts += np.bincount(mapped[mapped != 255], minlength=7)
assert counts.tolist() == manifest['stats']['test']['pixel_counts']
supplement = read(ASSETS / 'test_statistics.json')
validation = read(REPORT / 'ab_comparison.json')['validation']
provenance = read(ASSETS / 'test_predictions/provenance.json')
class_names = supplement['class_order']
result = {}
for index, (mode, label) in enumerate((('head_only', 'Head-only'), ('full_finetune', 'Full fine-tuning'))):
    stored = read(ROOT / 'test' / mode / 'metrics.json')
    metrics = stored['metrics']
    assert stored['provenance']['split_hashes'] == manifest['split_hashes']
    assert sha(ROOT / 'runs/seed_42' / mode / 'best.pt') == stored['provenance']['checkpoint_sha256']
    assert stored['provenance']['checkpoint_sha256'] == provenance['modes'][mode]['checkpoint_sha256']
    assert metrics == provenance['modes'][mode]['replay_metrics']
    assert metrics['valid_pixels'] == int(counts.sum())
    fw = float(counts @ np.asarray(metrics['iou']) / counts.sum())
    assert abs(fw - supplement['metrics'][mode]['fwiou']) < 1e-12
    expected = [label, value(validation[mode]['val_miou'], percent=True), value(metrics['miou'], percent=True),
                value(fw, percent=True), value(metrics['loss'], digits=4), str(stored['provenance']['best_epoch'])]
    assert expected in rows, expected
    for class_index, name in enumerate(class_names):
        match = next(row for row in rows if row[0] == name)
        assert match[index + 1] == value(metrics['iou'][class_index], percent=True), match
    comparison = next(row for row in rows if row[0] == 'Bài này — ' + label)
    assert comparison[-1] == value(metrics['miou'], percent=True)
    result[mode] = dict(test_miou=metrics['miou'], test_fwiou=fw, best_epoch=stored['provenance']['best_epoch'])
assert provenance['selected_ids'] == splits['test'][:4]
figure_sources = read(ASSETS / 'test_predictions/figure_sources.json')
assert sha(ASSETS / 'results_ab_test_segmentation.png') == figure_sources['figure_sha256']
for relative, expected_hash in figure_sources['source_sha256'].items():
    assert sha(REPO / relative) == expected_hash, relative
for relative, expected_hash in read(ASSETS / 'results_statistics.json')['source_sha256'].items():
    assert sha(REPO / relative) == expected_hash, relative
images = re.findall(r'<img\b[^>]*\bsrc="([^"]+)"', text)
for relative in images:
    assert relative.startswith('./assets/')
    with Image.open(REPORT / relative) as image:
        image.verify()
for url in re.findall(r'(?<!!)\[[^\]]+\]\(([^)]+)\)', text):
    if not url.startswith(('https://', 'http://', '#')):
        assert (REPORT / url.split('#')[0]).exists(), url
assert 'results_ab_test_segmentation.png' in text and 'src="./assets/results_ab_segmentation.png"' not in text
reference_section = text.split('## References', 1)[1]
references = re.findall(r'^(\d+)\. ', reference_section, re.M)
assert references == [str(index) for index in range(1, len(references) + 1)]
charts = re.findall(r'```mermaid\r?\n([\s\S]*?)```', text)
assert len(charts) == 4
for number, chart in enumerate(charts, 3):
    (Path(__file__).parent / f'audit_{number}.mmd').write_text(chart, encoding='utf-8')
print(json.dumps(dict(status='passed', split_sizes={key: len(ids) for key, ids in splits.items()},
                      metrics=result, local_images=len(images), mermaid_charts=len(charts),
                      reference_count=len(references), selected_test_ids=provenance['selected_ids']), ensure_ascii=False))

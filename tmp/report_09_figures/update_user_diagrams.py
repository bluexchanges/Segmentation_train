from pathlib import Path
from html import escape
import re
from lxml import etree as ET

assets = Path('09_semantic_fpn_coco/report/assets')
bottom = assets / 'Bottom pathway.drawio.svg'
s = bottom.read_text(encoding='utf-8')
for stride, channels in [(8, 512), (16, 1024), (32, 2048)]:
    old = f'{stride}*256 channels'
    assert s.count(old) == 2, old
    s = s.replace(old, f'{stride}*{channels} channels')
bottom.write_text(s, encoding='utf-8')

# Only the central M column carries top-down information. Remove the
# unintended vertical arrows between C levels and between P outputs.
top = assets / 'Top-down pathway.drawio.svg'
svg = ET.fromstring(top.read_bytes())
model = ET.fromstring(svg.get('content').encode('utf-8'))
edge_ids = {f'JEyHuiR1onccF8lagq_8-{n}' for n in [25, 26, 27, 28, 29, 30]}
for element in list(model.iter('mxCell')):
    if element.get('id') in edge_ids:
        element.getparent().remove(element)
removed = []
for element in list(svg.iter()):
    if element.get('data-cell-id') in edge_ids:
        removed.append(element.get('data-cell-id'))
        element.getparent().remove(element)
assert set(removed) == edge_ids
svg.set('content', ET.tostring(model, encoding='unicode'))
top.write_bytes(ET.tostring(svg, encoding='utf-8'))

readme = Path('09_semantic_fpn_coco/report/README.md')
text = readme.read_text(encoding='utf-8')
blocks = list(re.finditer(r'```mermaid\n.*?\n```', text, re.S))
assert len(blocks) == 4
replacements = [
    ('bottom_up_drawio.png', 520, 'Bottom-up pathway của ResNet50: các stage và đầu ra C2–C5'),
    ('top_down_drawio.png', 900, 'Top-down pathway và lateral connections: hợp nhất tại M5–M2 rồi tạo P5–P2'),
    ('feature_aggregation_drawio.png', 850, 'Bốn nhánh semantic đưa đặc trưng về 128 kênh ở tỷ lệ 1/4 rồi cộng từng phần tử'),
    ('pixel_prediction_drawio.png', 450, 'Conv 1×1, bilinear ×4, softmax, mask nhãn và ảnh kết quả'),
]
for block, (filename, width, alt) in reversed(list(zip(blocks, replacements))):
    image = f'<p align="center">\n  <img src="./assets/{filename}" width="{width}" alt="{escape(alt, quote=True)}" />\n</p>'
    text = text[:block.start()] + image + text[block.end():]
text = text.replace('./assets/semantic_head_paper.png', './assets/semantic_head_drawio.png')
text = text.replace('width="800" alt="Nhánh semantic của Panoptic FPN:', 'width="1100" alt="Nhánh semantic của Panoptic FPN:')
text = text.replace('Nguồn hình: Figure 3, [Panoptic Feature Pyramid Networks](https://arxiv.org/abs/1901.02446).',
    'Hình vẽ lại từ Figure 3, [Panoptic Feature Pyramid Networks](https://arxiv.org/abs/1901.02446), với C = 7 cho bài toán này.')
text = text.replace('Các bản draw.io', 'Các bản draw.io')
needle = '*Sơ đồ 6. Tạo mask phân đoạn bảy lớp và hiển thị kết quả trên ảnh gốc.*'
sources = '''

Các bản vẽ có thể mở lại bằng draw.io để chỉnh sửa: [Bottom-up](./assets/Bottom%20pathway.drawio.svg), [Top-down](./assets/Top-down%20pathway.drawio.svg), [Semantic head](./assets/Semantic%20Segmentation%20Head.drawio.svg), [Feature aggregation](./assets/Feature%20aggregation.drawio.svg) và [Pixel-wise prediction](./assets/Pixel-wise%20prediction.drawio.svg).'''
assert needle in text
text = text.replace(needle, needle + sources)
readme.write_text(text, encoding='utf-8', newline='\r\n')
print('Updated README: 4 Mermaid diagrams and 1 head image replaced; editable source links added.')
print('Corrected C3-C5 channels and removed 6 unintended vertical C/P arrows.')

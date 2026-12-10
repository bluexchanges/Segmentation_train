const fs = require('fs');
const vm = require('vm');
const path = 'C:/Users/ADMIN/.codex/visualizations/2026/12/06/01a24c3d-e0ce-7de3-8d0f-12f0bc040540/fwiou-test.html';
const html = fs.readFileSync(path, 'utf8');
const ids = ['fw-model','fw-metric','fw-rows','fw-total','fw-score','fw-name'];
const nodes = Object.fromEntries(ids.map(id => [id, {value:'', textContent:'', innerHTML:'', addEventListener(type, callback) {this[type] = callback;}}]));
const root = { querySelector(selector) { const result = nodes[selector.slice(1)]; if (!result) throw new Error(selector); return result; }};
const document = { getElementById(id) {if (id !== 'fwiou-test-explainer') throw new Error(id);return root;} };
const window = {addEventListener(){}};
vm.runInNewContext(html.match(/<script>([\s\S]*?)<\/script>/)[1], {document, window, Intl, Object});
for (const [mode, metric, expected] of [['head_only','fwiou','77,46%'],['full_finetune','fwiou','76,57%'],['head_only','miou','60,31%'],['full_finetune','miou','62,11%']]) {
  nodes['fw-model'].value = mode;
  nodes['fw-metric'].value = metric;
  nodes['fw-model'].change();
  if (nodes['fw-score'].textContent !== expected) throw new Error(JSON.stringify({mode,metric,actual:nodes['fw-score'].textContent,expected}));
  if ((nodes['fw-rows'].innerHTML.match(/<tr>/g)||[]).length !== 7) throw new Error('Missing class rows');
  console.log(mode + ' ' + metric + ': ' + expected);
}
const data = JSON.parse(fs.readFileSync('09_semantic_fpn_coco/report/assets/test_statistics.json', 'utf8'));
const count = data.test_pixel_counts.reduce((a,b)=>a+b,0);
console.log('Background A contribution: ' + (data.test_pixel_counts[0] / count * data.metrics.head_only.iou[0] * 100).toFixed(4));
console.log('HTML bytes: ' + Buffer.byteLength(html));

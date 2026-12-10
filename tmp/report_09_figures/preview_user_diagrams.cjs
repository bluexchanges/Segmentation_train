const fs = require('fs');
const path = require('path');
const {pathToFileURL} = require('url');
const {chromium} = require('C:/Users/ADMIN/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright');
(async () => {
  const browser = await chromium.launch({headless:true, executablePath:'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe'});
  try {
    const page = await browser.newPage({viewport:{width:1600,height:1200},deviceScaleFactor:2});
    const names = ['Bottom pathway','Top-down pathway','Semantic Segmentation Head','Feature aggregation','Pixel-wise prediction'];
    const outputs = ['bottom_up_drawio','top_down_drawio','semantic_head_drawio','feature_aggregation_drawio','pixel_prediction_drawio'];
    for (let i=0;i<names.length;i++) {
      const file=path.resolve('09_semantic_fpn_coco/report/assets',names[i]+'.drawio.svg');
      await page.goto(pathToFileURL(file).href);
      await page.locator('svg').screenshot({path:path.resolve('09_semantic_fpn_coco/report/assets',`${outputs[i]}.png`)});
      console.log(names[i]+': rendered');
    }
  } finally {await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});

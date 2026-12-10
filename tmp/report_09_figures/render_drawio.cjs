const fs = require('fs');
const path = require('path');
const {chromium} = require('C:/Users/ADMIN/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright');
(async () => {
  const assets = path.resolve('09_semantic_fpn_coco/report/assets');
  const xml = fs.readFileSync(path.join(assets, 'semantic_head_english.drawio'), 'utf8');
  const browser = await chromium.launch({headless:true, executablePath:'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe'});
  try {
    const page = await browser.newPage({viewport:{width:1700,height:1100},deviceScaleFactor:2});
    const errors=[];
    page.on('pageerror', error => errors.push(error.message));
    await page.setContent('<html><body style="margin:20px;background:white"><div class="mxgraph" id="diagram" style="width:1650px;max-width:none"></div></body></html>');
    await page.evaluate(xml => {
      window.mxLoadResources=false;
      window.mxLoadStylesheets=false;
      document.getElementById('diagram').setAttribute('data-mxgraph', JSON.stringify({xml,nav:false,resize:true,toolbar:'',border:16,'dark-mode':false}));
    }, xml);
    await page.addScriptTag({path:path.resolve('tmp/report_09_figures/drawio-viewer-static.min.js')});
    await page.waitForFunction(() => document.querySelector('#diagram svg')?.querySelectorAll('path,rect,text,foreignObject').length > 15);
    await page.locator('#diagram').screenshot({path:path.join(assets,'semantic_head_english.png')});
    const svg = await page.locator('#diagram svg').first().evaluate(element => {
      const exported=element.cloneNode(true);
      exported.setAttribute('xmlns','http://www.w3.org/2000/svg');
      return exported.outerHTML;
    });
    fs.writeFileSync(path.join(assets,'semantic_head_english.svg'),svg);
    console.log(JSON.stringify({render:'passed',viewerErrors:errors,svgElements:await page.locator('#diagram svg').first().locator('path,rect,text,foreignObject').count(),bounds:await page.locator('#diagram').boundingBox()}));
  } finally {await browser.close();}
})().catch(error=>{console.error(error.message);process.exitCode=1;});

const fs = require('fs');
const path = require('path');
const { chromium } = require('C:/Users/ADMIN/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright');
(async () => {
  const base = __dirname;
  const browser = await chromium.launch({headless: true, executablePath: 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe'});
  try {
    const page = await browser.newPage({viewport: {width: 1500, height: 1600}, deviceScaleFactor: 1});
    await page.setContent('<html><body style="margin:16px;background:white"></body></html>');
    await page.addScriptTag({path: path.join(base, 'mermaid-11.4.1.min.js')});
    const figure = process.argv[2] || 'fpn_aligned';
    const code = fs.readFileSync(path.join(base, figure + '.mmd'), 'utf8');
    await page.evaluate(async code => {
      mermaid.initialize({startOnLoad:false, theme:'default', securityLevel:'strict', fontFamily:'Arial'});
      await mermaid.parse(code);
      const {svg} = await mermaid.render('fpn_aligned', code);
      document.body.innerHTML=svg;
    }, code);
    await page.locator('svg').screenshot({path:path.join(base,figure + '_preview.png')});
    const size = await page.locator('svg').boundingBox();
    console.log(JSON.stringify({parse:'passed', rendered:'passed', size}));
  } finally { await browser.close(); }
})().catch(e => {console.error(e.message);process.exitCode=1;});

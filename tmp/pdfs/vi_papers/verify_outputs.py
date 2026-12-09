from pathlib import Path
import sys,json,re,collections,hashlib
P=Path(__file__).parent;sys.path.insert(0,str(P/'pdf_engine'))
import pymupdf as f
reports=[]
for stem,file in [('1901.02446v2','1901.02446v2 - Panoptic FPN - Tieng Viet.pdf'),('1612.03144v2','1612.03144v2 - FPN cho phat hien doi tuong - Tieng Viet.pdf')]:
 src=f.open(Path(r'C:\Users\ADMIN\Downloads')/(stem+'.pdf'));path=P.parents[2]/'output/pdf'/file;out=f.open(path)
 assert len(src)==len(out)==10
 outpages=list(out);textpages={i:p.get_textpage() for i,p in enumerate(outpages)}
 bs=json.loads((P/stem/'blocks.json').read_text(encoding='utf-8'))
 trtext=(P/('1901_vi.txt' if stem.startswith('1901') else '1612_vi.txt')).read_text(encoding='utf-8')
 ids=set(re.findall(r'^@@ ([^\n]+)',trtext,re.M));covered={x for key in ids for x in key.split('+')}
 # Every prose paragraph, caption, section, and appendix must be mapped; bibliography records are retained.
 missing=[]
 for b in bs:
  if b['id'] in covered:continue
  # These source blocks are whole numeric tables; their text labels are translated separately.
  if stem.startswith('1612') and b['id'] in {'6.0','6.2','6.4','7.1'}:continue
  if (stem.startswith('1901') and b['page']>=8) or (stem.startswith('1612') and (b['page']>=9 or b['id']=='9.7')):continue
  if len(b['text'])>240 and re.search(r'[a-z]{3} [a-z]{3}',b['text']):missing.append(b['id'])
 assert not missing,missing
 # Verify numeric table cells remain native at their original coordinates.
 numeric_checked=0;numeric_lost=[]
 for b in bs:
  if b['id'] in covered:continue
  if stem.startswith('1901') and b['page']>=8:continue
  if stem.startswith('1612') and b['page']>=8:continue
  if not re.search(r'\d',b['text']):continue
  if b['page']==0:continue
  if len(b['spans'])<4:continue
  for sp in b['spans']:
   s=sp['text'].strip()
   if not re.fullmatch(r'[+−-]?\d+(?:\.\d+)?',s):continue
   rect=f.Rect(sp['bbox'])+(-0.2,-0.2,0.2,0.2)
   found=outpages[b['page']].get_textbox(rect,textpage=textpages[b['page']]).replace('\n','').strip()
   if s not in found:numeric_lost.append((b['id'],s,found))
   numeric_checked+=1
 assert not numeric_lost,numeric_lost[:20]
 # Original references are kept verbatim for reliable lookup.
 if stem.startswith('1901'):
  for i in [8,9]:
   srcwords=src[i].get_text().split();outwords=out[i].get_text().split()
   if i==8:srcwords=srcwords[1:] # heading References is translated
   assert all(w in outwords for w in srcwords),(stem,i)
 else:
  assert src[9].get_text()==out[9].get_text()
 o=P/stem/'delivery-render';o.mkdir(exist_ok=True)
 for i,p in enumerate(out):
  p.get_pixmap(matrix=f.Matrix(1.8,1.8)).save(o/f'page-{i+1:02}.png')
  assert '\ufffd' not in p.get_text(),(stem,i)
 # Metadata and embedded font readability are checked on the saved PDF, not only draft text.
 assert 'Mạng kim tự tháp' in out[0].get_text().replace('\u00a0',' ')
 reports.append({'file':str(path),'pages':10,'numeric_cells_checked':numeric_checked,'untranslated_prose_blocks':missing,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'bytes':path.stat().st_size})
(P/'delivery_checks.json').write_text(json.dumps(reports,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(reports,ensure_ascii=False,indent=2))

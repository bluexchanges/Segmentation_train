from pathlib import Path
import sys,json,re
P=Path(__file__).parent;sys.path.insert(0,str(P/'pdf_engine'))
import pymupdf as f
for stem in ['1901.02446v2','1612.03144v2']:
 doc=f.open(Path(r'C:\Users\ADMIN\Downloads')/(stem+'.pdf'))
 folder=P/stem;folder.mkdir(exist_ok=True)
 blocks=[];lines=[]
 for pi,page in enumerate(doc):
  page.get_pixmap(matrix=f.Matrix(1.4,1.4)).save(folder/f'page-{pi+1:02}.png')
  lines.append(f'\n=== PAGE {pi+1} ===')
  for bi,b in enumerate(page.get_text('dict')['blocks']):
   if b['type']!=0:continue
   spans=[s for ln in b['lines'] for s in ln['spans']]
   text='\n'.join(''.join(s['text'] for s in ln['spans']) for ln in b['lines'])
   item={'id':f'{pi+1}.{bi}','page':pi,'bbox':b['bbox'],'text':text,'spans':spans,'lines':b['lines']}
   blocks.append(item)
   lines.append(f"[{item['id']} {','.join(str(round(v)) for v in b['bbox'])} {spans[0]['font']} {spans[0]['size']:.1f}] "+text.replace('\n',' | '))
 (folder/'blocks.json').write_text(json.dumps(blocks,ensure_ascii=False),encoding='utf-8')
 (folder/'blocks.txt').write_text('\n'.join(lines),encoding='utf-8')
 print(stem,len(blocks),'blocks',sum(len(b['text']) for b in blocks),'chars')
print(f.Page.insert_htmlbox.__doc__)
print(f.Page.apply_redactions.__doc__)

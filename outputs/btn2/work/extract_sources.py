from pathlib import Path
from zipfile import ZipFile
from lxml import etree as E
import json, hashlib
from docx import Document

OUT=Path(__file__).parent
FILES={'old':Path(r'C:\Users\ADMIN\Downloads\Báo cáo BTN2 - Nhóm 1 - 175102 - KNM.docx'),'template':Path(r'C:\Users\ADMIN\Downloads\BTN2N.docx'),'slides':Path(r'F:\KNM-7\KNM.pptx')}
ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main','a':'http://schemas.openxmlformats.org/drawingml/2006/main'}
for key,path in FILES.items():
    lines=[]
    with ZipFile(path) as z:
        if key=='slides':
            names=sorted([n for n in z.namelist() if n.startswith('ppt/slides/slide') and n.endswith('.xml')],key=lambda s:int(s.split('slide')[-1].split('.')[0]))
            for n in names:
                root=E.fromstring(z.read(n))
                lines.append('\n### '+n)
                for p in root.findall('.//a:p',ns):
                    t=''.join(p.itertext()) if False else ''.join(p.xpath('.//a:t/text()',namespaces=ns))
                    if t:lines.append(t)
        else:
            root=E.fromstring(z.read('word/document.xml'))
            for i,el in enumerate(root.find('w:body',ns)):
                tag=E.QName(el).localname
                if tag=='p':
                    t=''.join(el.xpath('.//w:t/text()',namespaces=ns))
                    sty=el.xpath('./w:pPr/w:pStyle/@w:val',namespaces=ns)
                    lines.append(f'P{i} [{",".join(sty)}] '+t)
                elif tag=='tbl':
                    lines.append(f'TABLE{i}')
                    for row in el.findall('w:tr',ns):lines.append(' | '.join(''.join(c.xpath('.//w:t/text()',namespaces=ns)) for c in row.findall('w:tc',ns)))
            for n in z.namelist():
                if n.startswith(('word/header','word/footer')) and n.endswith('.xml'):
                    lines.append(n+' '+''.join(E.fromstring(z.read(n)).xpath('.//w:t/text()',namespaces=ns)))
            doc=Document(path)
            meta={'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'sections':[],'styles':[],'package':[]}
            for s in doc.sections:meta['sections'].append({k:str(getattr(s,k)) for k in ['page_width','page_height','top_margin','bottom_margin','left_margin','right_margin','header_distance','footer_distance','start_type']})
            for i,p in enumerate(doc.paragraphs):
                if p.text:meta['styles'].append({'i':i,'text':p.text[:100],'style':p.style.name,'pPr':E.tostring(p._p.pPr).decode() if p._p.pPr is not None else '', 'runs':[{ 'text':r.text[:60],'rPr':E.tostring(r._r.rPr).decode() if r._r.rPr is not None else ''} for r in p.runs]})
            for n in z.namelist():meta['package'].append({'path':n,'size':len(z.read(n)),'sha256':hashlib.sha256(z.read(n)).hexdigest()})
            (OUT/(key+'_meta.json')).write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/(key+'.txt')).write_text('\n'.join(lines),encoding='utf-8')
    print(key,len(lines),'lines')

from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from lxml import etree as E
from copy import deepcopy
import re,json,hashlib
src=Path(r'C:\Users\ADMIN\Downloads\Báo cáo BTN2 - Nhóm 1 - 175102 - KNM.docx')
dst=Path(r'F:\resnet18_voc_seg\outputs\btn2\Bao cao BTN2 - Nhom 1 - Muc luc da can.docx')
W='http://schemas.openxmlformats.org/wordprocessingml/2006/main';n={'w':W};q=lambda x:'{'+W+'}'+x
def node(name,**attrs):
 x=E.Element(q(name))
 for k,v in attrs.items():x.set(q(k),str(v))
 return x
def prop(p,name,**attrs):
 x=p.find('w:'+name,n)
 if x is None:x=node(name);p.append(x)
 for k,v in attrs.items():x.set(q(k),str(v))
 return x
with ZipFile(src) as z:infos=z.infolist();parts={x:z.read(x) for x in z.namelist()}
rt=E.fromstring(parts['word/document.xml']);body=rt.find('w:body',n)
ps=body.findall('w:p',n);changed=[]
for i,p in enumerate(ps):
 text=''.join(p.xpath('.//w:t/text()',namespaces=n))
 m=re.fullmatch(r'\s*(.+?)\s*\.{3,}\s*(\d+)\s*',text)
 if not m:continue
 label,page=m.groups();label=label.strip()
 label=re.sub(r'^(\d+)\.\s*',r'\1. ',label)
 label=re.sub(r'\s{2,}',' ',label)
 pr=p.find('w:pPr',n)
 if pr is None:pr=node('pPr');p.insert(0,pr)
 for old in pr.findall('w:tabs',n):pr.remove(old)
 tabs=node('tabs')
 # Clear inherited stops, then use one right-aligned dotted tab at the margin.
 for pos in range(720,9360,720):tabs.append(node('tab',val='clear',pos=pos))
 tabs.append(node('tab',val='right',leader='dot',pos=9360));pr.append(tabs)
 prop(pr,'jc',val='left');prop(pr,'ind',left=360 if re.match(r'^\d+\.',label) else 0,right=0,firstLine=0)
 rp=p.find('w:r/w:rPr',n)
 rp=deepcopy(rp) if rp is not None else node('rPr')
 for child in list(p):
  if child.tag!=q('pPr'):p.remove(child)
 for txt,is_tab in [(label,False),('',True),(page,False)]:
  r=node('r');r.append(deepcopy(rp))
  if is_tab:r.append(node('tab'))
  else:t=node('t');t.text=txt;r.append(t)
  p.append(r)
 changed.append({'paragraph':i,'title':label,'page':page})
assert len(changed)==18,len(changed)
parts['word/document.xml']=E.tostring(rt,encoding='UTF-8',xml_declaration=True,standalone=True)
with ZipFile(dst,'w',ZIP_DEFLATED) as z:
 for info in infos:z.writestr(info,parts[info.filename])
with ZipFile(src) as a,ZipFile(dst) as b:
 assert [x for x in a.namelist() if a.read(x)!=b.read(x)]==['word/document.xml']
 ar=E.fromstring(a.read('word/document.xml'));br=E.fromstring(b.read('word/document.xml'))
 ap=ar.find('w:body',n);bp=br.find('w:body',n)
 editable={ps[x['paragraph']] for x in changed}
 indices=[i for i,c in enumerate(body) if c in editable]
 for i,(x,y) in enumerate(zip(ap,bp)):
  if i not in indices:assert E.tostring(x)==E.tostring(y),i
Path(__file__).with_name('toc_fix_audit.json').write_text(json.dumps(changed,ensure_ascii=False,indent=2),encoding='utf-8')
print(dst)
print('18 entries aligned; all non-TOC elements and other package parts preserved.')

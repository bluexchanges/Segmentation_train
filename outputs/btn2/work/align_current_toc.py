from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from lxml import etree as E
from copy import deepcopy
import sys,re
P=Path(__file__).parent;src=Path(r'C:\Users\ADMIN\Downloads\Bao cao BTN2 - Nhom 1 - 175102 - KNM.docx')
out=P.parent/'BTN2 - Nhom 1 - Da can muc luc.docx'
W='http://schemas.openxmlformats.org/wordprocessingml/2006/main';n={'w':W};q=lambda x:'{'+W+'}'+x
def el(name,**attrs):
 a=E.Element(q(name))
 for k,v in attrs.items():a.set(q(k),str(v))
 return a
def prop(p,name,**attrs):
 a=p.find('w:'+name,n)
 if a is None:a=el(name);p.append(a)
 for k,v in attrs.items():a.set(q(k),str(v))
 return a
def entries(rt):
 ps=rt.find('w:body',n).findall('w:p',n);start=next(i for i,p in enumerate(ps) if ''.join(p.xpath('.//w:t/text()',namespaces=n)).strip()=='MỤC LỤC')+1
 end=next(i for i in range(start+1,len(ps)) if ''.join(ps[i].xpath('.//w:t/text()',namespaces=n)).strip()=='LỜI MỞ ĐẦU')
 return ps[start:end]
with ZipFile(src) as z:parts={a:z.read(a) for a in z.namelist()};infos=z.infolist()
rt=E.fromstring(parts['word/document.xml']);es=entries(rt)
assert len(es)==29,len(es)
if '--finish' in sys.argv:
 with ZipFile(P/'toc-current-qa.docx') as z:updated=entries(E.fromstring(z.read('word/document.xml')))
 assert len(updated)==len(es)
 for old,new in zip(es,updated):old.getparent().replace(old,deepcopy(new))
 es=entries(rt)
for p in es:
 text=''.join(p.xpath('.//w:t/text()',namespaces=n)).strip()
 pr=p.find('w:pPr',n)
 if pr is None:pr=el('pPr');p.insert(0,pr)
 for a in pr.findall('w:tabs',n):pr.remove(a)
 tabs=el('tabs')
 for pos in sorted(set(range(720,9360,720))|{8494}):tabs.append(el('tab',val='clear',pos=pos))
 tabs.append(el('tab',val='right',leader='dot',pos=9360));pr.append(tabs)
 prop(pr,'jc',val='left');prop(pr,'ind',left=240 if re.match(r'^\d+\.',text) else 0,firstLine=0,right=0)
 prop(pr,'spacing',before=0,after=60,line=240,lineRule='auto')
 for a in pr.findall('w:keepNext',n):pr.remove(a)
 for r in p.findall('.//w:r',n):
  rp=r.find('w:rPr',n)
  if rp is None:rp=el('rPr');r.insert(0,rp)
  prop(rp,'rFonts',ascii='Times New Roman',hAnsi='Times New Roman',eastAsia='Times New Roman',cs='Times New Roman')
  prop(rp,'sz',val=22);prop(rp,'szCs',val=22);prop(rp,'b',val=0);prop(rp,'i',val=0);prop(rp,'color',val='000000')
 # Remove manual padding around the genuine page-number tab.
 for t in p.findall('.//w:t',n):
  if t.text:t.text=t.text.rstrip() if not re.fullmatch(r'\s*\d+\s*',t.text) else t.text.strip()
# End the contents page before the introduction.
for br in es[-1].findall('.//w:br',n):
 if br.get(q('type'))=='page':br.getparent().remove(br)
r=el('r');r.append(el('br',type='page'));es[-1].append(r)
parts['word/document.xml']=E.tostring(rt,encoding='UTF-8',xml_declaration=True,standalone=True)
with ZipFile(out,'w',ZIP_DEFLATED) as z:
 for info in infos:z.writestr(info,parts[info.filename])
with ZipFile(src) as a,ZipFile(out) as b:
 assert [x for x in a.namelist() if a.read(x)!=b.read(x)]==['word/document.xml']
 ar=E.fromstring(a.read('word/document.xml'));br=E.fromstring(b.read('word/document.xml'));skip=set(entries(ar))
 for x,y in zip(ar.find('w:body',n),br.find('w:body',n)):
  if x not in skip:assert E.tostring(x)==E.tostring(y)
print(out)

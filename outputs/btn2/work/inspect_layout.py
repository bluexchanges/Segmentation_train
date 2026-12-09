from pathlib import Path
from zipfile import ZipFile
from lxml import etree as E
from docx import Document
import json
p=Path(__file__).parent
ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
doc=Document(r'C:\Users\ADMIN\Downloads\BTN2N.docx')
for i in [0,1,5,7,8,9,10,20,21,43,45,54,59,180,181,182,183,243,358,378,396,401]:
    el=list(doc._element.body)[i]
    if E.QName(el).localname!='p':continue
    print(i,''.join(el.xpath('.//w:t/text()'))[:85])
    print(' pPr',[(E.QName(c).localname,dict(c.attrib)) for c in el.find('w:pPr',ns)] if el.find('w:pPr',ns) is not None else '')
    rs=el.findall('w:r',ns)
    print(' rPr',E.tostring(rs[0].find('w:rPr',ns),encoding='unicode').split('>')[1:] if rs and rs[0].find('w:rPr',ns) is not None else '')
print('TABLES',len(doc.tables))
for j,t in enumerate(doc.tables):
    print(j,len(t.rows),len(t.columns),[c.width for c in t.columns],E.tostring(t._tbl.tblPr,encoding='unicode').split('>')[1:])
print('FIELDS')
with ZipFile(r'C:\Users\ADMIN\Downloads\BTN2N.docx') as z:
 for n in z.namelist():
  if n.endswith('.xml') and n.startswith('word/'):
   root=E.fromstring(z.read(n));f=root.xpath('.//w:instrText/text()|.//w:fldSimple/@w:instr',namespaces=ns)
   if f:print(n,f)

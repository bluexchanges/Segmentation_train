from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from lxml import etree as E
from copy import deepcopy
import hashlib,json
P=Path(__file__).parent
target=P.parent/'Bao cao BTN2 - Nhom 1 - 175102 - KNM.docx'
reference=Path(r'C:\Users\ADMIN\Downloads\BTN2N.docx')
ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main','r':'http://schemas.openxmlformats.org/officeDocument/2006/relationships'}
with ZipFile(target) as z:parts={n:z.read(n) for n in z.namelist()};infos=z.infolist()
with ZipFile(P/'qa2.docx') as z:
    refreshed=E.fromstring(z.read('word/document.xml'))
    footer=z.read('word/footer1.xml')
original=E.fromstring(parts['word/document.xml'])
# Restore the unchanged original section, including its original relationship IDs.
b=refreshed.find('w:body',ns)
for s in b.findall('w:sectPr',ns):b.remove(s)
b.append(deepcopy(original.find('w:body/w:sectPr',ns)))
refs=set(refreshed.xpath('//@r:id|//@r:embed|//@r:link',namespaces=ns))
rels=E.fromstring(parts['word/_rels/document.xml.rels'])
assert refs.issubset({r.get('Id') for r in rels}),refs
assert refs==set(original.xpath('//@r:id|//@r:embed|//@r:link',namespaces=ns)),refs
parts['word/document.xml']=E.tostring(refreshed,xml_declaration=True,encoding='UTF-8',standalone=True)
parts['word/footer1.xml']=footer
with ZipFile(target,'w',ZIP_DEFLATED) as z:
    for info in infos:z.writestr(info,parts[info.filename])
with ZipFile(reference) as a,ZipFile(target) as z:
    changed=[n for n in a.namelist() if a.read(n)!=z.read(n)]
    assert set(changed).issubset({'word/document.xml','word/header1.xml','word/footer1.xml','word/settings.xml'}),changed
    assert E.tostring(E.fromstring(a.read('word/document.xml')).find('w:body/w:sectPr',ns))==E.tostring(refreshed.find('w:body/w:sectPr',ns))
txt='\n'.join(refreshed.xpath('//w:t/text()',namespaces=ns))
assert all(x not in txt for x in ['đánh giá đề xuất','điểm tự đánh giá đề xuất','Trần Thế Thành','One4All'])
tables=refreshed.findall('.//w:tbl',ns)
ratings=[]
for t in tables:
    hdr=''.join(t[2].itertext()) if False else ''.join(t.find('w:tr',ns).xpath('.//w:t/text()',namespaces=ns))
    if 'Người được đánh giá' in hdr:
        rows=t.findall('w:tr',ns);assert len(rows)==7
        ratings.append(t)
assert len(ratings)==7,len(ratings)
data=json.loads((P/'scores.json').read_text(encoding='utf-8'))
from decimal import Decimal
for j in range(7):
    vals=[Decimal(data['scores'][i][j]) for i in range(7) if i!=j]
    assert len(vals)==6 and sum(vals)/6==Decimal(data['averages'][j])
assert hashlib.sha256(reference.read_bytes()).hexdigest()=='9568e07b298cedb7893dd926977983e9f332a071ee367ecdb2f4e8291a5d0dce'
(P/'final_audit.json').write_text(json.dumps({'changed_parts':changed,'assessment_tables':len(ratings),'ratings_per_member':6,'averages':data['averages'],'sha256':hashlib.sha256(target.read_bytes()).hexdigest()},ensure_ascii=False,indent=2),encoding='utf-8')
print('Final file:',target)
print('7 assessment tables, 42 scores; averages verified; retained template and preserve-only package parts unchanged.')

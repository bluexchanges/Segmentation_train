from pathlib import Path
import sys,json,re,html,collections
P=Path(__file__).parent;sys.path.insert(0,str(P/'pdf_engine'))
import pymupdf as f
f.TOOLS.set_small_glyph_heights(True)
OUT=P.parents[2]/'output'/'pdf';OUT.mkdir(parents=True,exist_ok=True)
FONTDIR=Path(r'C:\Windows\Fonts')
CSS='''@font-face{font-family:VN;src:url(times.ttf)}
@font-face{font-family:VN;src:url(timesbd.ttf);font-weight:bold}
@font-face{font-family:VN;src:url(timesi.ttf);font-style:italic}
@font-face{font-family:VN;src:url(timesbi.ttf);font-weight:bold;font-style:italic}
*{font-family:VN} body{margin:0;padding:0} p{margin:0 0 2pt;padding:0}'''
ARCH=f.Archive(str(FONTDIR))
def translations(path):
 d={}
 for seg in re.split(r'^@@ ',path.read_text(encoding='utf-8'),flags=re.M)[1:]:
  key,txt=seg.split('\n',1);d[key.strip()]=txt.strip()
 return d

LABELS={
 'predict':'dự đoán','2x up':'↑ 2×','1x1 conv':'conv 1×1',
 'backbone':'mạng nền','memory':'bộ nhớ','Width':'Kênh','Aggr.':'Gộp',
 'Sum':'Cộng','Concat':'Nối','loss':'mất mát','alternate':'luân phiên','combine':'kết hợp',
 'original':'gốc','grouped':'nhóm','coarse':'nhãn thô','Output scale':'Tỉ lệ đầu ra',
 'Dilation':'Giãn','Symmetric decoder':'Giải mã đối xứng',
 'Mult-adds ×1012':'Nhân-cộng ×10¹²','Activations ×109':'Kích hoạt ×10⁹',
 'feature':'đặc trưng','# anchors':'số anchor','lateral?':'ngang?','top-down?':'trên xuống?',
 'proposals':'đề xuất','head':'đầu','method':'phương pháp','competition':'cuộc thi',
 'image pyramid':'kim tự tháp ảnh','pyramid':'kim tự tháp','image':'ảnh',
 'share features?':'chung đặc trưng?','no':'không','yes':'có','time (s)':'giây',
 '(a) baseline on conv4':'(a) cơ sở trên conv4','(b) baseline on conv5':'(b) cơ sở trên conv5',
 'Ablation experiments follow:':'Thử nghiệm loại bỏ thành phần:',
 '(d) bottom-up pyramid':'(d) kim tự tháp dưới lên',
 '(e) top-down pyramid, w/o lateral':'(e) trên xuống, không nối ngang',
 '(f) only ﬁnest level':'(f) chỉ mức mịn nhất','(f) only finest level':'(f) chỉ mức mịn nhất',
 '(*) baseline from He et al. [16]†':'(*) cơ sở của He và cs. [16]†',
 'ours, Faster R-CNN on FPN':'của chúng tôi, Faster R-CNN với FPN',
 'Competition-winning single-model results follow:':'Kết quả một mô hình của các đội thắng cuộc:',
 'FPN Mask Results:':'Kết quả mặt nạ FPN:',
 'single MLP [5×5]':'một MLP [5×5]','single MLP [7×7]':'một MLP [7×7]',
 'single MLP [5':'MLP đơn [5','single MLP [7':'MLP đơn [7','dual MLP [5':'MLP kép [5',
 '(*) baseline from He':'(*) cơ sở của He',
 'ours, Faster R-CNN on':'của chúng tôi, Faster R-CNN với',
 'Competition-winning':'Các đội thắng cuộc','single-model':'một mô hình','results follow:':'có kết quả:',
 'dual MLP [5×5, 7×7]':'hai MLP [5×5, 7×7]',
 '+ 2x mask resolution':'+ độ phân giải mặt nạ 2×','+ 2x train schedule':'+ lịch huấn luyện 2×',
}

def fontinfo(b):
 weights=collections.Counter()
 for s in b['spans']:weights[(s['font'],round(s['size'],2))]+=len(s['text'])
 (name,size),_=weights.most_common(1)[0]
 return name,size
def add_job(jobs,page,b,txt,key,bbox=None,small=False):
 name,size=fontinfo(b)
 rect=f.Rect(bbox or b['bbox']);align='justify';bold=False;italic=False
 heading=bool(re.match(r'^(?:\d+(?:\.\d+)*\.?\s|A\.\s)',b['text'])) and ('Medi' in name or 'Bold' in name) and len(b['text'])<115
 if b['text'].startswith(('Table ','Figure ')):small=False
 if key=='1.0':
  rect.x0=50;rect.x1=545;rect.y0-=1;rect.y1+=6;align='center';bold=True;size=14.3
 elif heading or b['text'].strip() in ['Abstract','References']:
  if rect.x0<300:rect.x1=286
  else:rect.x1=545
  rect.y0-=0.7;rect.y1+=3;align='left';bold=True
  if b['text'].strip()=='Abstract':align='center';rect.x0=50;rect.x1=286
 elif small:
  align='left';rect.y0-=0.5;rect.y1+=1.0
 else:
  # Tighten the translated leading to retain all content on the original page.
  rect.y0-=0.4;rect.y1+=0.5
  if 'Ital' in name:italic=True
 if b['text'].startswith(('Table ','Figure ')) and f.Rect(b['bbox']).height<15:
  if rect.x0<300 and rect.x1>300:rect.x0=50;rect.x1=545
  elif rect.x1<=300:rect.x0=50;rect.x1=286
  else:rect.x0=309;rect.x1=545
  rect.y1+=3;align='center'
 if '\n|||\n' in txt:raise ValueError(key)
 paras=[]
 for para in re.split(r'\n\s*\n',txt):
  t=html.escape(para.replace('\n',' ').strip())
  if not heading and ('Medi' in b['spans'][0]['font'] or 'Bold' in b['spans'][0]['font']):
   # Preserve the bold lead-in rather than bolding an entire body paragraph.
   match=re.match(r'^(.{2,85}?[.:])\s',t)
   if match:t='<b>'+match.group(1)+'</b>'+t[match.end(1):]
  t=re.sub(r'\bL([cbms])\b',r'<i>L</i><sub>\1</sub>',t)
  t=re.sub(r'λ([is])',r'<i>λ</i><sub>\1</sub>',t)
  t=re.sub(r'\bPQ(St|Th)\b',r'PQ<sup>\1</sup>',t)
  t=t.replace('2^k','2<sup>k</sup>').replace('2^{−2:0.5:1}','2<sup>−2:0.5:1</sup>')
  paras.append('<p>'+t+'</p>')
 rotation=90 if small and rect.height>rect.width*2 else 0
 if small and not rotation and rect.height<8:rect.y1=rect.y0+9
 jobs.append({'page':page,'rect':list(rect),'html':''.join(paras),'size':size,'bold':bold,'italic':italic,'align':align,'rotate':rotation,'id':key,'source':b,'small':small})

for stem,fn in [('1901.02446v2','1901_vi.txt'),('1612.03144v2','1612_vi.txt')]:
 bs=json.loads((P/stem/'blocks.json').read_text(encoding='utf-8'));lookup={b['id']:b for b in bs}
 tr=translations(P/fn);jobs=[];covered=set()
 for key,txt in tr.items():
  ids=key.split('+');group=[lookup[k] for k in ids];covered.update(ids)
  b=group[0]
  if len(group)>1:
   b=dict(b);b['spans']=[s for g in group for s in g['spans']]
   rr=f.Rect(group[0]['bbox'])
   for g in group[1:]:rr|=f.Rect(g['bbox'])
   b['bbox']=list(rr);b['text']=' '.join(g['text'] for g in group)
  split=txt.split('\n|||\n')
  if len(split)>1:
   assert len(split)==len(b['lines']),(key,len(split),len(b['lines']))
   for li,(ln,tt) in enumerate(zip(b['lines'],split)):
    lb=dict(b,bbox=ln['bbox'],spans=ln['spans'],text=''.join(s['text'] for s in ln['spans']))
    add_job(jobs,b['page'],lb,tt,key+f'.line{li}',small=True)
  else:add_job(jobs,b['page'],b,txt,key,small=len(b['text'])<55 and fontinfo(b)[1]<10)
 # Translate remaining textual table and diagram labels while leaving all numbers and symbols native.
 remaining=[]
 for b in bs:
  if b['id'] in covered:continue
  if stem=='1901.02446v2' and b['page']>=8:continue
  if stem=='1612.03144v2' and (b['page']>=9 or b['id']=='9.7'):continue
  for si,s in enumerate(b['spans']):
   raw=s['text'].strip();val=LABELS.get(raw)
   if val is not None:
    sb=dict(b,bbox=s['bbox'],spans=[s],text=raw)
    add_job(jobs,b['page'],sb,val,b['id']+f'.s{si}',small=True)
   elif re.search(r'[A-Za-z]{4}',raw):remaining.append((b['id'],raw))
 doc=f.open(Path(r'C:\Users\ADMIN\Downloads')/(stem+'.pdf'))
 # Labels may use spare cell space, but cannot cross the next original label.
 for j in jobs:
  if not j['small'] or j['rotate']:continue
  if stem.startswith('1901'):
   special={'5.5.line0':[50,144,130,158],'5.5.line1':[143,144,230,158],'5.7':[236,144,369,158],'5.9':[380,144,545,158]}
   if j['id'] in special:j['rect']=special[j['id']];j['align']='center';continue
   if j['id'].startswith('1.9.line'):
    rr=f.Rect(j['rect']);rr.y0+=2;rr.y1+=2;j['rect']=list(rr)
  r=f.Rect(j['rect']);s=j['source'];label=s['text'].strip()
  if stem.startswith('1612') and label in ['feature','# anchors']:
   j['size']=7.0
  if stem.startswith('1612') and label=='time (s)':
   r.x0=516;r.x1=540;j['rect']=list(r);j['align']='center';j['size']=7.5
  if label in ['no','yes','loss','Width','Aggr.','backbone','memory','feature','proposals','head','method','competition','image pyramid','share features?','time (s)','pyramid','lateral?','top-down?']:
   right=545 if r.x0>=300 else 286
   for b in bs:
    if b['page']!=j['page']:continue
    for sp in b['spans']:
     sr=f.Rect(sp['bbox'])
     if sr.x0>=r.x1-0.1 and abs((sr.y0+sr.y1)/2-(r.y0+r.y1)/2)<5:right=min(right,sr.x0-1)
   r.x1=max(r.x1,min(right,r.x1+24));j['rect']=list(r)
  if label=='predict':r.x1+=3;j['rect']=list(r)
 for j in jobs:
  pg=doc[j['page']]
  for s in j['source']['spans']:
   rr=f.Rect(s['bbox']);mid=(rr.y0+rr.y1)/2
   if j['rotate']:
    mx=(rr.x0+rr.x1)/2;rw=rr.width
    rr.x0=mx-rw*0.22;rr.x1=mx+rw*0.22
   else:rr.y0=mid-(rr.height*0.22);rr.y1=mid+(s['bbox'][3]-s['bbox'][1])*0.22
   pg.add_redact_annot(rr,fill=False,cross_out=False)
 for pg in doc:pg.apply_redactions(images=0,graphics=0,text=0)
 audit=[]
 for j in jobs:
  style=f'font-size:{j["size"]}pt;line-height:1.04;text-align:{j["align"]};'
  if j['small']:style+='white-space:nowrap;'
  if j['bold']:style+='font-weight:bold;'
  if j['italic']:style+='font-style:italic;'
  content='<div style="'+style+'">'+j['html']+'</div>'
  spare,scale=doc[j['page']].insert_htmlbox(f.Rect(j['rect']),content,css=CSS,archive=ARCH,scale_low=0,rotate=j['rotate'])
  audit.append({'id':j['id'],'scale':round(scale,3),'font':round(j['size']*scale,2),'height_left':round(spare,2),'rect':j['rect']})
  if spare<0:raise RuntimeError(('overflow',j['id']))
 title=tr['1.0']
 doc.set_metadata(dict(doc.metadata,title=title,subject='Bản dịch tiếng Việt; giữ cấu trúc, hình, bảng, công thức và thông tin thư mục của bản gốc.',keywords='FPN, bản dịch tiếng Việt'))
 doc.set_language('vi-VN')
 filename=('1901.02446v2 - Panoptic FPN - Tieng Viet.pdf' if stem.startswith('1901') else '1612.03144v2 - FPN cho phat hien doi tuong - Tieng Viet.pdf')
 dest=OUT/filename;doc.save(dest,garbage=4,deflate=True)
 (P/stem/'translation_audit.json').write_text(json.dumps({'output':str(dest),'blocks_translated':len(covered),'jobs':audit,'remaining_labels':remaining},ensure_ascii=False,indent=2),encoding='utf-8')
 print(stem,'output',dest,'jobs',len(jobs),'body min font',min(a['font'] for a in audit if float(a['id'].split('.')[0])<9 and a['font']>7))
 print('smallest',sorted(audit,key=lambda a:a['font'])[:8]);print('Remaining',remaining)

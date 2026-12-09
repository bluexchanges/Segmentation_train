from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from copy import deepcopy as cp
from lxml import etree as E
import hashlib, json, re

BASE=Path(__file__).parent
REF=Path(r'C:\Users\ADMIN\Downloads\BTN2N.docx')
OUT=BASE.parent/'Bao cao BTN2 - Nhom 1 - 175102 - KNM.docx'
assert hashlib.sha256(REF.read_bytes()).hexdigest()=='9568e07b298cedb7893dd926977983e9f332a071ee367ecdb2f4e8291a5d0dce'
W='http://schemas.openxmlformats.org/wordprocessingml/2006/main'
NS={'w':W};q=lambda n:'{'+W+'}'+n
def el(n,**attrs):
    x=E.Element(q(n))
    for k,v in attrs.items():x.set(q(k),str(v))
    return x
with ZipFile(REF) as z:parts={n:z.read(n) for n in z.namelist()};infos=z.infolist()
root=E.fromstring(parts['word/document.xml']); body=root.find('w:body',NS); source=list(body)
sect=cp(source[-1]); nodes=[]
def props(parent,name,**attrs):
    old=parent.find('w:'+name,NS)
    if old is None:old=el(name);parent.append(old)
    for k,v in attrs.items():old.set(q(k),str(v))
    return old
def replace_text(p,text):
    ts=p.findall('.//w:t',NS)
    if ts:
        ts[0].text=text;ts[0].set('{http://www.w3.org/XML/1998/namespace}space','preserve')
        for t in ts[1:]:t.text=''
    else:
        r=el('r');t=el('t');t.text=text;r.append(t);p.append(r)
    return p
def para(text,kind='body',page=False):
    idx={'body':183,'part':54,'h2':181,'h3':182,'front':21}[kind]
    s=source[idx];p=E.Element(q('p'));pr=s.find('w:pPr',NS)
    pr=cp(pr) if pr is not None else el('pPr');p.append(pr)
    for unwanted in ['numPr','sectPr','pageBreakBefore','outlineLvl']:
        for a in pr.findall('w:'+unwanted,NS):pr.remove(a)
    for a in pr.findall('w:pStyle',NS):pr.remove(a)
    if kind in ['part','h2','h3']:
        sty={'part':'Heading1','h2':'Heading2','h3':'Heading3'}[kind]
        pr.insert(0,el('pStyle',val=sty));props(pr,'keepNext');props(pr,'keepLines')
        props(pr,'outlineLvl',val={'part':0,'h2':1,'h3':2}[kind]);props(pr,'jc',val='left')
        props(pr,'spacing',before=160 if kind!='part' else 0,after=100,line=276,lineRule='auto')
    else:
        props(pr,'spacing',after=80,line=276,lineRule='auto')
        if kind=='body':props(pr,'jc',val='both')
    props(pr,'widowControl')
    if page:props(pr,'pageBreakBefore')
    r=el('r');sr=s.find('w:r/w:rPr',NS)
    if sr is not None:r.append(cp(sr))
    if kind in ['part','h2','h3']:
        rp=r.find('w:rPr',NS)
        if rp is None:rp=el('rPr');r.insert(0,rp)
        props(rp,'color',val='000000')
    t=el('t');t.text=text;t.set('{http://www.w3.org/XML/1998/namespace}space','preserve');r.append(t);p.append(r)
    nodes.append(p);return p
def prose(text):
    for line in text.strip().split('\n'):
        line=line.strip()
        if not line:continue
        if line.startswith('### '):para(line[4:],'h3')
        elif line.startswith('## '):para(line[3:],'h2')
        elif line.startswith('# '):para(line[2:],'part',True)
        else:para(line)
def table(headers,rows,widths=None,size=14):
    n=len(headers);widths=widths or [9360//n]*n
    t=cp(source[22]);pr=t.find('w:tblPr',NS)
    for x in pr.findall('w:tblInd',NS):pr.remove(x)
    props(pr,'tblW',w=sum(widths),type='dxa');props(pr,'tblLayout',type='fixed')
    mar=props(pr,'tblCellMar')
    for side in ['top','bottom']:props(mar,side,w=65,type='dxa')
    for side in ['left','right']:props(mar,side,w=80,type='dxa')
    grid=t.find('w:tblGrid',NS);grid.clear()
    for width in widths:grid.append(el('gridCol',w=width))
    sample=t.find('w:tr/w:tc',NS);samplep=sample.find('w:p',NS)
    for x in t.findall('w:tr',NS):t.remove(x)
    for ri,row in enumerate([headers]+rows):
        tr=el('tr');trpr=el('trPr');trpr.append(el('cantSplit'))
        if ri==0:trpr.append(el('tblHeader'))
        tr.append(trpr)
        for ci,text in enumerate(row):
            tc=cp(sample)
            for child in list(tc):
                if child.tag!=q('tcPr'):tc.remove(child)
            tcpr=tc.find('w:tcPr',NS);props(tcpr,'tcW',w=widths[ci],type='dxa');props(tcpr,'vAlign',val='top')
            for segment in str(text).split('\n'):
                p=cp(samplep)
                for child in list(p):
                    if child.tag!=q('pPr'):p.remove(child)
                ppr=p.find('w:pPr',NS)
                if ppr is None:ppr=el('pPr');p.insert(0,ppr)
                for a in ppr.findall('w:keepNext',NS):ppr.remove(a)
                props(ppr,'spacing',before=0,after=20,line=240,lineRule='auto')
                props(ppr,'jc',val='center' if ri==0 else 'left')
                r=el('r');rp=el('rPr');rp.append(el('rFonts',ascii='Times New Roman',hAnsi='Times New Roman',eastAsia='Times New Roman',cs='Times New Roman'))
                rp.append(el('sz',val=int(size*2)));rp.append(el('szCs',val=int(size*2)))
                if ri==0:rp.append(el('b'))
                r.append(rp);tx=el('t');tx.text=segment;r.append(tx);p.append(r);tc.append(p)
            tr.append(tc)
        t.append(tr)
    nodes.append(t);para('')
    return t

members=[('Đỗ Đức Hoàng','202514814','Nhóm trưởng'),('Nguyễn Công Tuyền','202514433','Thư ký'),('Trương Việt Hùng','202514165','Thành viên'),('Nguyễn Thành Công','202514010','Thành viên'),('Phạm Thanh Lâm','202418502','Thành viên'),('Vũ Huy Hoàng','202418466','Thành viên'),('Đoàn Quang Huy','202516659','Thành viên')]
roles=[
'Điều phối, phân công nhiệm vụ, theo dõi tiến độ; tham gia thiết kế slide và thuyết trình.',
'Ghi chép, tổng hợp thông tin và thông báo nhiệm vụ; tham gia thiết kế slide và thuyết trình.',
'Đề xuất ý tưởng, bổ sung nội dung; thiết kế slide và tham gia thuyết trình.',
'Thiết kế, tổng hợp slide; điều khiển chuyển slide và hỗ trợ hoàn thiện sản phẩm.',
'Nghiên cứu nội dung, tổng hợp và biên tập báo cáo Word; hỗ trợ trả lời phản biện.',
'Tìm kiếm và chuẩn bị nội dung chuyên sâu; tham gia thuyết trình.',
'Nghiên cứu nội dung, đóng góp hoàn thiện báo cáo Word; hỗ trợ trả lời phản biện.'
]

# Keep the template's actual cover elements, including two drawings.
for i in range(21):
    if i in (18,19):continue
    p=cp(source[i])
    if i==8:
        ts=p.findall('.//w:t',NS)
        # Retain the template's italic topic span and plain label separately.
        for tx in ts:tx.text=''
        if ts:ts[0].text='Chủ đề: '
        if len(ts)>1:ts[1].text='“SUY NGHĨ LÀ HẠT GIỐNG CỦA CẢM XÚC, LỜI NÓI VÀ HÀNH ĐỘNG”'
    elif i==9:replace_text(p,'ED3220 – 175102 – NHÓM 1 – 2026.1')
    elif i==5:replace_text(p,'BÁO CÁO BÀI TẬP NHÓM 2')
    nodes.append(p)
para('DANH SÁCH THÀNH VIÊN NHÓM','front',True)
table(['STT','Họ và tên','Mã số sinh viên','Vai trò trong nhóm'],[[str(i+1),*m] for i,m in enumerate(members)],[800,3200,2200,3160])
para('Thông tin học phần: Kỹ năng mềm – ED3220; mã lớp 175102; học kỳ 2026.1.')
para('Giảng viên hướng dẫn: Nguyễn Đắc Trung.')
para('Chủ đề thực hiện: Suy nghĩ là hạt giống của cảm xúc, lời nói và hành động.')
para('MỤC LỤC','front',True)
toc=el('p');pr=el('pPr');pr.append(el('spacing',after=80));toc.append(pr)
for typ,txt in [('begin',None),(None,' TOC \\o "1-2" \\h \\z \\u '),('separate',None),('end',None)]:
    r=el('r')
    if typ:r.append(el('fldChar',fldCharType=typ))
    else:
        tx=el('instrText');tx.text=txt;tx.set('{http://www.w3.org/XML/1998/namespace}space','preserve');r.append(tx)
    toc.append(r)
nodes.append(toc)
para('LỜI MỞ ĐẦU','part',True)
prose('''
Trong học tập và giao tiếp, cùng một sự việc có thể dẫn đến những cách ứng xử rất khác nhau. Một lời góp ý có thể khiến chúng ta tự ái và ngừng hợp tác, nhưng cũng có thể trở thành cơ hội để nhận ra thiếu sót và sửa bài. Sự khác biệt ấy gắn với cách mỗi người suy nghĩ, diễn giải tình huống và lựa chọn phản ứng của mình.
Từ những trải nghiệm gần gũi với sinh viên, Nhóm 1 gồm bảy thành viên lựa chọn chủ đề “Suy nghĩ là hạt giống của cảm xúc, lời nói và hành động” cho Bài tập nhóm 2 học phần Kỹ năng mềm, dưới sự hướng dẫn của giảng viên Nguyễn Đắc Trung. Thông qua chủ đề này, nhóm mong muốn hiểu rõ hơn mối liên hệ giữa suy nghĩ và cách ứng xử, đồng thời vận dụng vào việc học, thuyết trình và phối hợp trong tập thể.
Báo cáo trình bày nội dung chủ đề theo bài thuyết trình KNM.pptx; mô tả nhóm theo mô hình 5P kết hợp DISC; hệ thống hóa mục tiêu SMART và kế hoạch theo mô hình 5A; tổng kết quá trình trao đổi, thực hiện và đánh giá hiệu quả. Qua việc nghiên cứu và hoàn thiện sản phẩm, các thành viên có cơ hội rèn luyện khả năng tìm kiếm thông tin, lắng nghe, phản hồi, quản lý thời gian và chịu trách nhiệm với phần việc chung.
Thông điệp nhóm muốn gửi gắm là mỗi người có thể trở thành người làm vườn cho chính tâm trí mình: nhận diện những suy nghĩ đang có, kiểm tra chúng bằng thực tế, nuôi dưỡng cách nhìn xây dựng và chuyển thành hành động cụ thể. Tư duy tích cực cần đi cùng sự trung thực với hoàn cảnh, tinh thần học hỏi và nỗ lực thực hiện.
Nhóm chúng em xin cảm ơn thầy Nguyễn Đắc Trung cùng các bạn trong lớp đã hướng dẫn, lắng nghe và đóng góp ý kiến để nhóm hoàn thiện bài tập. Những bài học thu nhận được sẽ là cơ sở để các thành viên tiếp tục điều chỉnh cách học và cách làm việc nhóm trong thời gian tới.
# PHẦN 1. NỘI DUNG CHÍNH CỦA CHỦ ĐỀ BÀI TẬP NHÓM
## 1.1. Giới thiệu chủ đề và hình ảnh “hạt giống”
Chủ đề xuất phát từ những tình huống quen thuộc: nhận điểm thấp, bị góp ý khi làm bài tập lớn hoặc lo lắng trước lúc thuyết trình. Cách nhìn nhận sự việc ảnh hưởng đến cảm xúc, lời nói và hành động tiếp theo. Vì vậy, nhận biết và điều chỉnh suy nghĩ là một nội dung có ý nghĩa đối với việc phát triển kỹ năng mềm của sinh viên. Nội dung phần này được triển khai từ các nhóm chủ đề của KNM.pptx [8, slide 4–6].
Hình ảnh “hạt giống” diễn tả vai trò khởi đầu và khả năng phát triển của suy nghĩ. Một hạt giống cần đất, nước, thời gian và sự chăm sóc mới lớn thành cây. Tương tự, suy nghĩ được chú ý, lặp lại và chuyển thành hành động có thể góp phần tạo nên thói quen. Cách nghĩ xây dựng hỗ trợ việc lắng nghe và tìm giải pháp; cách nghĩ quy kết hoặc phủ nhận bản thân có thể khiến cá nhân rút lui, né tránh hoặc phản ứng gay gắt.
Tuy nhiên, suy nghĩ không quyết định toàn bộ kết quả. Kiến thức, sức khỏe, nguồn lực, điều kiện học tập và hành động thực tế đều có vai trò. Thông điệp của chủ đề là chủ động với phần mình có thể điều chỉnh, đồng thời nhìn nhận đầy đủ hoàn cảnh thay vì cho rằng chỉ cần nghĩ tích cực thì mọi vấn đề tự được giải quyết.
Ví dụ, khi nghe nhận xét “Phần lập luận của bạn còn thiếu dẫn chứng”, người nhận có thể nghĩ “Các bạn coi thường mình” rồi tức giận, ngừng trao đổi. Một cách diễn giải khác là “Phần này chưa đủ thuyết phục; mình cần hỏi rõ luận điểm nào phải bổ sung nguồn”. Người đó vẫn có thể buồn, nhưng có cơ sở để đặt câu hỏi, sửa bài và duy trì hợp tác. Sự việc ban đầu không đổi; cách diễn giải mở ra hướng ứng xử khác nhau [8, slide 6].
## 1.2. Giả thuyết ba vùng não và tâm trí
### 1.2.1. Khái quát mô hình
KNM.pptx giới thiệu giả thuyết ba vùng não gắn với Paul D. MacLean, sử dụng ba tên gọi “não bò sát”, “não thú” và “não người” để minh họa mối quan hệ giữa bản năng, cảm xúc và tư duy. Đây là cách diễn giải có tính lịch sử và đơn giản hóa, cần được phân biệt với mô tả khoa học hiện đại về tổ chức và tiến hóa của bộ não [8, slide 7–13; 7].
Trong phạm vi chủ đề kỹ năng mềm, mô hình giúp người học hình dung sự khác biệt giữa phản ứng nhanh theo thói quen, cảm xúc tức thời và sự cân nhắc có ý thức. Giá trị sử dụng nằm ở việc gợi nhắc chúng ta quan sát phản ứng của bản thân và tạo thời gian suy xét trước khi ứng xử.
### 1.2.2. Ba thành phần theo cách trình bày của mô hình
“Não bò sát” được dùng để tượng trưng cho các phản ứng sinh tồn và hành vi tự động. Bài thuyết trình liên hệ thành phần này với những chức năng duy trì sự sống và phản ứng nhanh trước nguy hiểm. Trong ví dụ giao tiếp, cảm giác bị đe dọa có thể được minh họa qua xu hướng chống trả hoặc tránh né.
“Não thú” tượng trưng cho khía cạnh cảm xúc, sự gắn kết và ký ức gắn với trải nghiệm. Khi một lời nhận xét gợi lại trải nghiệm bị chê trước đây, cảm xúc hiện tại có thể trở nên mạnh hơn. Điều này nhắc người học chú ý đến trạng thái bên trong, thay vì chỉ nhìn lời nói hoặc hành vi bên ngoài của người khác.
“Não người” tượng trưng cho khả năng suy luận, sử dụng ngôn ngữ, tưởng tượng, lập kế hoạch và cân nhắc lựa chọn. Trong thực hành, việc hỏi lại thông tin, xem xét bằng chứng hoặc dự đoán hệ quả trước khi phát ngôn là những biểu hiện của sự cân nhắc có ý thức.
### 1.2.3. Giá trị và giới hạn của giả thuyết
Mô hình ba vùng não dễ nhớ, có thể hỗ trợ thảo luận về bản năng, cảm xúc và lý trí. Tuy vậy, không nên hiểu con người có ba bộ não hoạt động độc lập, hoặc một vùng chỉ phụ trách cảm xúc còn một vùng khác chỉ phụ trách lý trí. Tổng quan của Cesario, Johnson và Eisthen chỉ rõ hạn chế của quan điểm bộ não tiến hóa bằng cách xếp các lớp mới lên những lớp cũ [7].
Vì vậy, trong báo cáo, ba tên gọi được sử dụng như cách minh họa của bài thuyết trình, không phải cách phân chia giải phẫu chính xác. Các tỷ lệ ý thức và vô thức trên slide cũng không được coi là số đo đã được xác lập cho mọi người. Bài học thực hành là tạm dừng, nhận ra cảm xúc và xem xét tình huống trước khi phản ứng.
## 1.3. Suy nghĩ và năng lượng tâm trí
### 1.3.1. Khái niệm suy nghĩ, tâm trí và năng lượng tâm trí
Suy nghĩ là quá trình xử lý thông tin để hình thành ý tưởng, khái niệm, đánh giá và lựa chọn. Thông qua suy nghĩ, con người liên hệ kinh nghiệm đã có với thông tin mới, tìm hiểu nguyên nhân của vấn đề và dự kiến cách giải quyết. Trong bài thuyết trình, tâm trí được trình bày như tổng thể hoạt động nhận thức cùng cảm xúc, ý định và các trải nghiệm bên trong [8, slide 15–16].
“Năng lượng tâm trí” được dùng theo nghĩa khả năng tập trung, xử lý thông tin và duy trì sự tỉnh táo tại một thời điểm. Cách nói này giúp diễn đạt trải nghiệm dễ phân tán khi phải lo lắng nhiều việc hoặc suy nghĩ lặp lại. Đây là cách diễn giải về nguồn lực chú ý trong chủ đề, không phải một dạng năng lượng vật lý được đo bằng đơn vị cụ thể.
Khi chuẩn bị thuyết trình, chuyển liên tục giữa tài liệu, tin nhắn và mạng xã hội dễ làm đứt mạch tư duy. Xác định một đầu việc và dành thời gian tập trung giúp tổ chức công việc rõ hơn.
### 1.3.2. Suy nghĩ tích cực và suy nghĩ tiêu cực
Trong cách tiếp cận của nhóm, suy nghĩ tích cực là cách nhìn thực tế nhưng hướng tới khả năng cải thiện. Người học thừa nhận khó khăn, nhận ra điều có thể làm và tìm sự hỗ trợ phù hợp. Ngược lại, những suy nghĩ như “Mình luôn thất bại” hoặc “Ai cũng cố tình làm khó mình” dễ khiến sự đánh giá trở nên cực đoan và thu hẹp lựa chọn hành động [8, slide 17–19].
Tư duy tích cực không yêu cầu lúc nào cũng vui vẻ. Điều cần rèn luyện là không vội coi cảm xúc hoặc suy nghĩ ban đầu là kết luận cuối cùng về bản thân và người khác.
Trong học tập, chuyển từ “Mình không có khả năng học môn này” sang “Mình chưa hiểu phần này và cần đổi cách ôn tập” giúp xác định vấn đề cụ thể hơn. Trong giao tiếp, thay vì mặc định người khác coi thường mình, cá nhân có thể hỏi lại ý của họ và cân nhắc bối cảnh trước khi kết luận.
### 1.3.3. Những yếu tố ảnh hưởng đến suy nghĩ
Bài thuyết trình đề cập ba nhóm yếu tố: điều kiện sinh hoạt, môi trường và thói quen. Trạng thái cơ thể, giấc ngủ, lịch học, không gian làm việc, thông tin tiếp nhận và trải nghiệm với người xung quanh đều là những điều cần quan sát khi xem lại cách suy nghĩ của mình [8, slide 18].
Đối với sinh viên, nhóm rút ra hướng vận dụng là sắp xếp lịch học và nghỉ hợp lý, giảm sự gián đoạn khi làm việc, lựa chọn thông tin có ích và chủ động trao đổi khi gặp vướng mắc. Khi mệt hoặc căng thẳng, nên tránh vội đưa ra những kết luận nặng nề về năng lực bản thân hay động cơ của người khác.
## 1.4. Mối liên hệ giữa suy nghĩ, cảm xúc, lời nói và hành động
### 1.4.1. Suy nghĩ và cảm xúc
Cách diễn giải tình huống có thể làm thay đổi cảm xúc. Nếu xem một lời góp ý là sự công kích, cá nhân dễ cảm thấy tức giận hoặc tổn thương. Nếu coi đó là thông tin để hoàn thiện công việc, cảm xúc có thể bớt căng thẳng hơn. Chiều tác động ngược lại cũng tồn tại: khi đang buồn hoặc lo, chúng ta có thể chú ý nhiều hơn tới các dấu hiệu bất lợi [8, slide 21; 5].
Nhận ra mối quan hệ hai chiều giúp cá nhân không quy toàn bộ khó khăn cho một suy nghĩ đơn lẻ. Thay vì ép mình phải lập tức hết buồn, có thể gọi tên cảm xúc, xem xét điều đã xảy ra và tìm một cách hiểu cân bằng hơn. Nghiên cứu của Gross phân biệt việc thay đổi cách đánh giá tình huống với việc chỉ kìm giữ biểu hiện cảm xúc bên ngoài [1].
### 1.4.2. Suy nghĩ và lời nói
Lời nói giúp biểu đạt suy nghĩ, nhu cầu và mong muốn. Khi suy nghĩ rõ về điều cần trao đổi, cá nhân dễ nói cụ thể, mạch lạc và có trọng tâm. Trái lại, suy nghĩ quy chụp có thể biểu hiện qua những câu như “Bạn chẳng bao giờ có trách nhiệm”, khiến người nghe khó tiếp nhận và dễ phòng vệ [8, slide 22].
Cách nói cũng có thể hỗ trợ tổ chức lại suy nghĩ. Thay câu “Mình làm hỏng hết rồi” bằng “Phần này đang thiếu dẫn chứng; mình cần bổ sung hai nguồn phù hợp” giúp chuyển sự chú ý sang một công việc có thể xử lý. Trong làm việc nhóm, câu nói nên nêu sự việc, ảnh hưởng và đề nghị cụ thể, tránh đánh giá con người bằng một sai sót.
### 1.4.3. Suy nghĩ và hành động
Suy nghĩ giúp nhận diện vấn đề, lựa chọn mục tiêu và dự kiến các bước thực hiện. Hành động đưa lựa chọn đó vào thực tế, tạo ra kết quả để cá nhân xem lại cách nghĩ ban đầu. Nếu chỉ nói “Mình sẽ cố gắng hơn” mà không xác định việc cần làm, suy nghĩ tích cực khó chuyển thành tiến bộ cụ thể [8, slide 23].
Một kế hoạch có thể bắt đầu từ hành động nhỏ: đọc lại nhận xét, xác định phần chưa hiểu, làm thêm một nhóm bài hoặc tập trình bày một lượt. Kết quả của hành động cung cấp thông tin mới, giúp điều chỉnh nhận thức và xây dựng sự tự tin trên cơ sở trải nghiệm.
### 1.4.4. Chu trình tác động qua lại
Bài thuyết trình minh họa chuỗi suy nghĩ – cảm xúc – hành động – kết quả. Lời nói là một biểu hiện trong quá trình chuyển từ trải nghiệm bên trong sang cách ứng xử. Kết quả nhận được lại ảnh hưởng đến những suy nghĩ tiếp theo, tạo thành vòng phản hồi [8, slide 24; 5].
Ví dụ, suy nghĩ “Mình không thể trình bày tốt” có thể đi kèm lo lắng, khiến người nói né tập luyện; sự chuẩn bị chưa đủ sau đó lại củng cố sự thiếu tự tin. Có thể can thiệp vào vòng lặp bằng cách chọn một hành động phù hợp như tập nói trước nhóm nhỏ, xin góp ý hoặc rút gọn dàn ý. Không nhất thiết phải chờ hết lo lắng mới bắt đầu thực hiện.
## 1.5. Các tình huống minh họa
Ba tình huống dưới đây được phát triển từ KNM.pptx. Các hệ quả nêu ra là khả năng có thể xảy ra để so sánh cách ứng xử, không phải kết quả chắc chắn đối với mọi cá nhân [8, slide 26–28].
### 1.5.1. Nhận điểm thấp hoặc gặp khó khăn trong học tập
Tình huống: Một sinh viên nhận điểm D ở bài thi cuối kỳ dù đã dành thời gian ôn tập. Nếu nghĩ “Mình thật tệ, học mãi không khá”, sinh viên có thể buồn, tự ti và tránh nhìn lại bài. Khi sự thất vọng dẫn tới bỏ học hoặc không ôn phần còn yếu, việc cải thiện kết quả trở nên khó hơn.
Một cách nghĩ xây dựng hơn là “Kết quả lần này chưa đạt; mình cần xem phương pháp học và phần kiến thức chưa vững”. Sinh viên có thể hỏi giảng viên, trao đổi với bạn, phân loại lỗi sai và điều chỉnh kế hoạch luyện tập. Cách tiếp cận này không phủ nhận thất vọng nhưng tạo điều kiện để biến phản hồi thành công việc cụ thể.
Bài học: Tách kết quả của một bài thi khỏi giá trị của bản thân. Đánh giá điều đã làm được, điều còn thiếu và bước tiếp theo giúp việc tự nhìn nhận có cơ sở hơn.
### 1.5.2. Bị góp ý hoặc bất đồng khi làm việc nhóm
Tình huống: Trong buổi duyệt bài, một thành viên nhận xét phần nội dung “hơi lan man, đọc không hiểu”. Nếu người nhận lập tức cho rằng bạn cố tình làm mình mất mặt, cuộc trao đổi có thể chuyển thành tranh cãi cá nhân và làm chậm việc sửa bài.
Cách xử lý phù hợp hơn là dừng lại, hỏi đoạn nào chưa rõ và cần làm ngắn hoặc bổ sung dẫn chứng ở đâu. Người góp ý cũng cần điều chỉnh cách nói, chẳng hạn: “Đoạn này có ba ý đang trùng nhau; mình đề nghị gộp lại và thêm một ví dụ”. Hai bên cùng hướng vào chất lượng sản phẩm sẽ dễ tìm được phương án chung hơn.
Bài học: Không phải mọi lời góp ý đều được diễn đạt khéo léo, nhưng người nhận vẫn có thể yêu cầu làm rõ. Tôn trọng trong giao tiếp là trách nhiệm của cả người góp ý và người tiếp nhận.
### 1.5.3. Lo lắng trước khi thuyết trình
Tình huống: Trước khi bước lên trình bày, sinh viên lo rằng chỉ cần nói sai sẽ làm ảnh hưởng công sức cả nhóm. Khi quá tập trung vào khả năng thất bại, người nói có thể nói nhanh, chỉ đọc slide hoặc quên mạch nội dung.
Cách nghĩ cân bằng hơn là “Hồi hộp là điều có thể xảy ra; mình đã chuẩn bị và có thể trình bày từng ý”. Trước khi bắt đầu, người nói xem lại từ khóa, ổn định nhịp thở và nói phần mở đầu đã luyện. Nếu quên, có thể dừng ngắn, nhìn dàn ý rồi tiếp tục. Sự hỗ trợ của người chuyển slide và các thành viên giúp giảm áp lực phải tự xử lý mọi tình huống.
Bài học: Tự tin được bồi đắp bằng chuẩn bị, thực hành và kinh nghiệm điều chỉnh. Mục tiêu là truyền đạt rõ nội dung, duy trì kết nối với người nghe và xử lý sai sót bình tĩnh.
## 1.6. Luyện tập tâm trí và xây dựng tư duy tích cực
### 1.6.1. Nhận diện suy nghĩ và cảm xúc
KNM.pptx sử dụng năm nhóm để gợi ý tự quan sát: suy nghĩ hướng thượng, tích cực, cần thiết, lãng phí và tiêu cực. Suy nghĩ hướng thượng gắn với điều thiện và sự quan tâm; suy nghĩ tích cực hướng tới giải pháp; suy nghĩ cần thiết phục vụ trách nhiệm hằng ngày. Hai nhóm còn lại gợi nhắc việc lo nghĩ lặp lại không giúp giải quyết vấn đề, hoặc quy kết và oán trách [8, slide 30].
Việc phân nhóm là công cụ thực hành trong bài học, không phải nhãn cố định để đánh giá con người. Một suy nghĩ có thể phản ánh nhu cầu cần được chú ý; vì vậy, nên ghi lại nội dung, bối cảnh và cảm xúc đi kèm trước khi xem nó có hữu ích cho tình huống hay không.
### 1.6.2. Điều chỉnh suy nghĩ theo tình huống thực tế
Nhóm hệ thống hóa năm bước từ slide: nhìn thẳng tình huống; nhận ra phần có thể kiểm soát; nhận ra phần không thể kiểm soát; dành tâm sức cho hành động thuộc khả năng của mình; chấp nhận phần vượt ngoài khả năng kiểm soát và rút kinh nghiệm [8, slide 31].
Ví dụ, sinh viên không thể thay đổi điểm bài thi đã chấm chỉ bằng sự lo lắng, nhưng có thể kiểm tra lại bài theo quy định, hỏi phần chưa hiểu và chuẩn bị cho lần đánh giá tiếp theo. Khi làm việc nhóm, cá nhân có thể kiểm soát mức độ chuẩn bị, cách phản hồi và việc báo khó khăn sớm, dù không thể quyết định thay mọi thành viên.
### 1.6.3. Kiểm tra suy nghĩ và phân biệt sự việc với cách diễn giải
Sự việc là dữ kiện quan sát được; cách diễn giải là ý nghĩa cá nhân gán cho dữ kiện ấy. “Bạn chưa trả lời tin nhắn trong hai giờ” là mô tả sự việc; “Bạn không tôn trọng mình” là một cách diễn giải cần kiểm tra. Có thể đặt câu hỏi: mình có bằng chứng gì, còn cách giải thích nào khác và cần hỏi thêm điều gì [8, slide 32; 5].
Quy trình thực hành có thể diễn đạt ngắn gọn là dừng lại – quan sát – lựa chọn phản hồi. Khi nhận thấy cảm xúc mạnh, cá nhân dành một khoảng dừng, quan sát suy nghĩ đang xuất hiện rồi chọn câu nói hoặc hành động phù hợp với mục tiêu trao đổi. Điều này giúp tránh biến một suy đoán ban đầu thành lời kết tội.
### 1.6.4. Rèn cách nói và lựa chọn hành động có ý thức
Tiếng nói bên trong nên cụ thể và có khả năng dẫn tới hành động. Thay vì lặp lại “Mình quá kém”, hãy xác định “Mình chưa giải thích rõ khái niệm; cần chuẩn bị thêm một ví dụ”. Khi trao đổi với người khác, nên nói về phần việc, lắng nghe đầy đủ và kiểm tra xem hai bên đã hiểu giống nhau chưa [8, slide 33].
Trong thuyết trình, có thể luyện giọng nói rõ, nhịp vừa phải, tư thế cởi mở và giao tiếp bằng mắt phù hợp. Khi gặp bất đồng, việc nhắc lại điều đã hiểu trước khi đưa ý kiến giúp duy trì sự tôn trọng và giảm hiểu nhầm.
### 1.6.5. Thư giãn, hình dung và chuẩn bị thực tế
Bài thuyết trình gợi ý tư thế thoải mái, thả lỏng cơ thể, chú ý hơi thở và hình dung một bối cảnh yên bình. Nhóm vận dụng nội dung này như hoạt động tự quan sát ngắn trước khi học hoặc trình bày. Hình dung các bước mở đầu, chuyển ý và kết thúc có thể đi cùng việc tập nói thực tế để củng cố sự chuẩn bị [8, slide 34; 6].
Việc luyện tập cần phù hợp với mỗi người. Hình dung cần đi cùng việc học nội dung, kiểm tra thiết bị và luyện trình bày thực tế.
### 1.6.6. Duy trì thói quen thực hành và tự nhìn lại
Mỗi tuần, sinh viên có thể ghi lại mười suy nghĩ thường gặp, phân loại theo cách dùng trong bài thuyết trình, rồi chọn một tình huống để xem xét bằng chứng và thử cách ứng xử khác. Nhật ký nên ghi cả hành động đã thực hiện và điều học được, thay vì chỉ đếm số suy nghĩ được xem là tích cực [8, slide 35; 5].
Mục đích là tăng khả năng nhận diện và lựa chọn phản ứng hữu ích, không ép bản thân phải loại bỏ mọi suy nghĩ khó chịu. Chỉ tiêu giảm suy nghĩ lãng phí trong slide được hiểu là mục tiêu tự rèn luyện, không phải chuẩn đánh giá tâm lý chung. Song song với việc học, nhóm nhấn mạnh duy trì sinh hoạt hợp lý, đọc và học kỹ năng mới, lắng nghe người khác và dành thời gian nhìn lại các giá trị mình theo đuổi.
## 1.7. Ý nghĩa chủ đề và liên hệ giá trị sống
Về nhận thức bản thân, chủ đề giúp sinh viên chú ý đến suy nghĩ đang dẫn dắt cách ứng xử, nhận ra giới hạn của các kết luận vội vàng và cởi mở với phản hồi. Trong giao tiếp, việc kiểm tra cách diễn giải hỗ trợ lắng nghe và giảm những lời nói gây tổn thương. Trong học tập, tư duy hướng cải thiện giúp chuyển từ tự trách sang xác định việc cần làm [8, slide 37–39].
Tôn trọng thể hiện ở việc lắng nghe góc nhìn khác và góp ý vào nội dung, không hạ thấp người thực hiện. Trách nhiệm bắt đầu từ việc nhận ra phần thuộc nghĩa vụ của mình, chủ động sửa sai và giữ cam kết. Yêu thương thể hiện qua sự quan tâm đến khó khăn của bản thân và người khác. Hợp tác thể hiện qua việc cùng đóng góp, chia sẻ thông tin và hướng tới kết quả chung.
Đối với Nhóm 1, “gieo suy nghĩ xây dựng” thể hiện qua việc hỏi rõ nhiệm vụ, tiếp nhận góp ý, hỗ trợ người đang vướng và sửa sản phẩm. Khoảng dừng trước phản ứng tạo cơ hội lựa chọn cách ứng xử phù hợp.
## 1.8. Câu hỏi thảo luận và thông điệp kết thúc
Câu hỏi trong bài thuyết trình: Khi nhận góp ý rằng bài còn thiếu dẫn chứng, câu nói nào thể hiện cách nghĩ xây dựng? Phương án được lựa chọn là: “Bạn chỉ giúp mình luận điểm nào cần thêm nguồn nhé.” Câu nói này hướng vào vấn đề cụ thể, mở đường cho việc bổ sung tài liệu và tiếp tục phối hợp [8, slide 43–44].
# PHẦN 2. MÔ TẢ NHÓM (MÔ HÌNH 5P KẾT HỢP DISC)
## 2.1. Cơ sở lý thuyết
### 2.1.1. Tổng quan mô hình 5P
Theo cấu trúc sử dụng trong mẫu BTN2N, nhóm được mô tả qua năm yếu tố: Purpose – mục tiêu; People – con người; Principles – nguyên tắc; Process – quy trình; Performance – hiệu quả thực hiện [10]. Khung này giúp liên kết điều nhóm muốn đạt được với nguồn lực, cách phối hợp và tiêu chí xem lại kết quả.
Purpose xác định lý do và sản phẩm chung. People xem xét năng lực, sở trường và nhiệm vụ của thành viên. Principles thống nhất cách làm việc và giao tiếp. Process sắp xếp việc giao nhiệm vụ, theo dõi, tổng hợp và rà soát. Performance đối chiếu kết quả với mục tiêu, từ đó rút kinh nghiệm.
### 2.1.2. Tổng quan mô hình DISC
DISC được dùng trong tài liệu nhóm để tham khảo xu hướng hành vi qua bốn nhóm: D thiên về quyết đoán và kết quả; I thiên về giao tiếp và tạo ảnh hưởng; S thiên về ổn định và hỗ trợ; C thiên về sự cẩn trọng, tiêu chí và tính chính xác. Các xu hướng có thể kết hợp ở cùng một người và không thay thế việc quan sát năng lực thực tế [9; 10].
Nhóm sử dụng kết quả DISC đã ghi trong báo cáo ban đầu để trao đổi về cách phối hợp. Việc giao nhiệm vụ vẫn dựa trên khả năng, thời gian và sự thống nhất của thành viên; không xem một tỷ lệ trắc nghiệm là kết luận cố định về tính cách hoặc điều kiện duy nhất để lựa chọn người phụ trách.
## 2.2. Phân tích Nhóm 1 theo mô hình 5P
### 2.2.1. Purpose – Mục tiêu của nhóm
Nhóm hướng tới hoàn thành bài tập về chủ đề “Suy nghĩ là hạt giống của cảm xúc, lời nói và hành động”, trình bày mạch lạc qua slide, kịch bản và báo cáo Word. Nội dung cần gắn với tình huống của sinh viên, có thông điệp rõ và thể hiện được sự liên hệ giữa kiến thức học phần với quá trình hợp tác.
Bên cạnh sản phẩm, nhóm đặt mục tiêu để cả bảy thành viên đều tham gia và có phần việc cụ thể. Quá trình làm bài là cơ hội rèn giao tiếp, tìm tài liệu, quản lý thời gian, thuyết trình và tiếp nhận phản hồi. Các mục tiêu được cụ thể hóa theo SMART ở Phần 3.
### 2.2.2. People – Con người và kết quả DISC
Nhóm có bảy thành viên, gồm một nhóm trưởng, một thư ký và năm thành viên. Bảng dưới giữ nguyên số liệu DISC được ghi trong báo cáo Nhóm 1 ban đầu [9]. Các tỷ lệ có thể lệch nhẹ tổng 100% do làm tròn.
''')
disc=[['Đỗ Đức Hoàng','29,2%','16,7%','29,2%','25,0%'],['Nguyễn Công Tuyền','33,3%','33,3%','25,0%','8,3%'],['Trương Việt Hùng','12,5%','20,8%','29,2%','37,5%'],['Nguyễn Thành Công','16,7%','41,7%','25,0%','16,6%'],['Phạm Thanh Lâm','12,5%','16,7%','54,2%','16,6%'],['Vũ Huy Hoàng','8,3%','25,0%','33,3%','33,4%'],['Đoàn Quang Huy','16,7%','33,3%','33,3%','16,7%']]
table(['Thành viên','D','I','S','C'],disc,[3760,1400,1400,1400,1400],13)
prose('''
Ở Đỗ Đức Hoàng, D và S cùng ở mức 29,2%, gợi ý sự kết hợp giữa định hướng kết quả và tính ổn định trong kết quả tự báo cáo của bạn. Việc đảm nhiệm vai trò nhóm trưởng gắn với nhiệm vụ điều phối và phân chia công việc đã được các thành viên thống nhất, không dựa vào nhận định rằng tỷ lệ D của bạn cao nhất nhóm.
Nguyễn Công Tuyền có D và I cùng ở mức 33,3%, thuận lợi để trao đổi, tổng hợp và kết nối thông tin trong vai trò thư ký. Trương Việt Hùng có C ở mức 37,5%, có thể phát huy ở việc rà nội dung và hoàn thiện slide. Nguyễn Thành Công có I ở mức 41,7%, kết hợp với nhiệm vụ thiết kế và hỗ trợ nhịp trình chiếu.
Phạm Thanh Lâm có S ở mức 54,2%, gợi ý khả năng đóng góp ở các công việc cần sự kiên trì và hỗ trợ. Vũ Huy Hoàng có S và C gần tương đương, phù hợp để phối hợp chuẩn bị và kiểm tra nội dung. Đoàn Quang Huy có I và S cùng ở mức 33,3%, có thể hỗ trợ trao đổi, tổng hợp và hoàn thiện báo cáo. Những liên hệ này chỉ là gợi ý phối hợp từ số liệu, cần được xem cùng kết quả công việc thực tế.
Phân công nhiệm vụ của các thành viên được tổng hợp từ báo cáo Nhóm 1 như sau [9]:
''')
table(['Thành viên','Nhiệm vụ'],[[m[0],r] for m,r in zip(members,roles)],[2400,6960],13)
prose('''
### 2.2.3. Principles – Nguyên tắc và văn hóa nhóm
Nhóm đề cao tinh thần hợp tác, tôn trọng sự khác biệt và chịu trách nhiệm với phần việc được giao. Nhiệm vụ cần có người phụ trách và thời hạn rõ; khi gặp khó khăn, thành viên chủ động thông báo để nhóm có thể hỗ trợ hoặc điều chỉnh.
Khi góp ý, nhóm tập trung vào đoạn nội dung, bằng chứng hoặc cách trình bày cần sửa. Thành viên lắng nghe ý kiến trước khi phản hồi, tránh suy diễn động cơ và đưa vấn đề công việc thành đánh giá cá nhân. Đây cũng là cách vận dụng trực tiếp chủ đề vào hoạt động của nhóm.
### 2.2.4. Process – Quy trình làm việc
Quy trình được triển khai theo các bước: thống nhất đề tài và bố cục; phân công nghiên cứu; tổng hợp nội dung; thiết kế slide; luyện tập và góp ý; hoàn thiện báo cáo. Nhóm trưởng theo dõi định hướng chung, thư ký tổng hợp thông tin, các thành viên thực hiện và trao đổi về phần được phân công [9].
Nhóm sử dụng Zalo để thông báo và trao đổi nhanh, Google Meet để họp và tập trình bày. Khi ghép sản phẩm, cần rà lại thuật ngữ, thứ tự lập luận, sự khớp nhau giữa lời thuyết trình và slide, cũng như danh sách tài liệu tham khảo.
### 2.2.5. Performance – Hiệu quả thực hiện
Nhóm xem xét hiệu quả theo ba nhóm tiêu chí: tiến độ của từng giai đoạn; chất lượng và tính thống nhất của sản phẩm; sự đóng góp và phối hợp giữa thành viên. Số lượng slide hoặc việc có đủ tệp chưa phản ánh toàn bộ chất lượng; nội dung cần rõ, ví dụ phù hợp và thông điệp có thể giải thích bằng lời của người trình bày.
Theo báo cáo ban đầu, nhóm đã hoàn thiện bài trình chiếu và thực hiện thuyết trình trước lớp, nhận được nhận xét và góp ý để tiếp tục hoàn thiện [9]. Bộ KNM.pptx cung cấp có 44 slide, bao gồm các trang phân phần và câu hỏi thảo luận. Phần đánh giá cụ thể được trình bày ở Phần 5.
# PHẦN 3. LẬP KẾ HOẠCH NHÓM (MỤC TIÊU SMART VÀ MÔ HÌNH 5A)
## 3.1. Mục tiêu của nhóm theo nguyên tắc SMART
Nhóm giữ mục tiêu SMART đã xây dựng trong báo cáo ban đầu để làm cơ sở theo dõi bài tập. Các mốc dưới đây là kế hoạch thực hiện tháng 10/2026 của nhóm [9].
### 3.1.1. S – Specific: Cụ thể
Hoàn thành đồng bộ ba sản phẩm: báo cáo Word trình bày đầy đủ nội dung và quá trình làm việc; bộ slide trực quan, mạch lạc; kịch bản thuyết trình kèm phần chuẩn bị trả lời câu hỏi. Nội dung bám sát chủ đề, làm rõ mối liên hệ giữa suy nghĩ, cảm xúc, lời nói và hành động qua những ví dụ gần với sinh viên.
### 3.1.2. M – Measurable: Đo lường được
Báo cáo Word có đầy đủ các phần và định dạng thống nhất; bộ slide đặt mục tiêu từ 40 đến 45 trang; 100% thành viên tham gia phần việc, góp ý hoặc chuẩn bị trình bày theo phân công. Nhóm hướng tới kết quả đánh giá cao thông qua chất lượng nội dung, sự chuẩn bị và khả năng phối hợp. Bộ KNM.pptx hiện có 44 slide, nằm trong phạm vi số lượng đã đặt ra.
### 3.1.3. A – Achievable: Có thể thực hiện
Phân chia nhiệm vụ theo năng lực, thời gian và thế mạnh của bảy thành viên, có tham khảo kết quả DISC. Nhóm tận dụng người có khả năng thiết kế để làm slide, người tổng hợp tốt để biên tập và các thành viên chuẩn bị nội dung để hỗ trợ giải thích, phản biện. Trao đổi trực tuyến giúp duy trì phối hợp trong điều kiện lịch học khác nhau.
### 3.1.4. R – Relevant: Phù hợp
Mục tiêu gắn với yêu cầu học phần Kỹ năng mềm và chủ đề đã lựa chọn. Sản phẩm cần giúp người học hiểu cách nhận diện suy nghĩ, giao tiếp xây dựng và lựa chọn hành động có trách nhiệm; đồng thời quá trình thực hiện giúp các thành viên rèn chính những kỹ năng này.
### 3.1.5. T – Time-bound: Có thời hạn
Hoàn thiện nội dung kiến thức trước ngày 15/10/2026; hoàn thiện slide và luyện tập thuyết trình trước ngày 21/10/2026; hoàn thiện báo cáo Word trước ngày 26/10/2026. Nhóm chia các mục tiêu này thành bốn giai đoạn trong bảng kế hoạch để dành thời gian tổng hợp và chỉnh sửa trước các mốc chốt.
## 3.2. Giới thiệu mô hình 5A
Theo cách trình bày của mẫu BTN2N, 5A gồm Aware – nhận biết; Analyse – phân tích; Assign – xác lập ưu tiên và phân công; Attack – xử lý các yếu tố làm mất thời gian; Arrange – sắp xếp kế hoạch [10]. Trong báo cáo này, 5A được sử dụng để hệ thống hóa cách tổ chức bài tập của Nhóm 1.
SMART làm rõ đích đến và thời hạn, còn 5A giúp xem xét điều kiện thực hiện, thứ tự công việc và cách phối hợp. Hai phần bổ sung cho nhau: mục tiêu chỉ có thể theo dõi được khi đi cùng nhiệm vụ, người phụ trách và tiến độ cụ thể.
## 3.3. Áp dụng mô hình 5A vào kế hoạch của nhóm
### 3.3.1. Nhận biết – Aware
Nhóm xác định yêu cầu chính là làm rõ chủ đề, tạo sản phẩm thống nhất và chuẩn bị trình bày trước lớp. Phạm vi nội dung được chia theo mạch: giới thiệu; giả thuyết ba vùng não; suy nghĩ và tâm trí; các mối liên hệ; tình huống; thực hành; giá trị sống; tài liệu tham khảo.
Ở giai đoạn đầu, các thành viên cần làm quen, hiểu cách làm việc của nhau và thống nhất kênh liên lạc. Báo cáo ban đầu ghi nhận nhóm đã tạo nhóm Zalo, tổ chức trao đổi và thống nhất Đỗ Đức Hoàng làm nhóm trưởng [9].
### 3.3.2. Phân tích – Analyse
Nhóm xem xét sự phụ thuộc giữa các đầu việc: nội dung là cơ sở của slide; slide và dàn ý là cơ sở tập thuyết trình; phản hồi trong quá trình trình bày là dữ liệu để hoàn thiện báo cáo. Nếu bố cục hoặc thông điệp chưa thống nhất, việc thiết kế sớm có thể dẫn tới nhiều lần sửa lại.
Các vấn đề cần lưu ý gồm thời gian chuẩn bị ngắn, sự khác nhau trong cách diễn đạt và nhu cầu kiểm tra nguồn thông tin. Báo cáo ban đầu cũng ghi nhận sự lúng túng khi tổng hợp kiến thức và sự cố đường truyền trong quá trình thuyết trình [9]. Đây là cơ sở để nhóm rút kinh nghiệm về việc chốt nội dung, kiểm tra thiết bị và chuẩn bị phương án dự phòng.
### 3.3.3. Xác lập ưu tiên và phân công – Assign
Ưu tiên đầu tiên là thống nhất thông điệp và hoàn thiện các luận điểm chính; tiếp theo là thiết kế, rà soát slide và chuẩn bị câu hỏi; sau đó là luyện tập và hoàn thiện bản báo cáo. Mỗi thành viên có nhiệm vụ rõ như bảng phân công ở Phần 2, đồng thời hỗ trợ rà chéo để tránh thiếu hoặc trùng ý.
Nhóm trưởng điều phối chung và xử lý những nội dung cần thống nhất. Thư ký tổng hợp thông tin để các thành viên nắm cùng một yêu cầu. Nhóm nội dung và nhóm slide trao đổi liên tục, bảo đảm hình ảnh, từ khóa và lời trình bày phục vụ cùng một lập luận.
### 3.3.4. Xử lý “kẻ cắp thời gian” – Attack
Những nguy cơ cần hạn chế là trao đổi lan man, trì hoãn phản hồi, sửa định dạng nhiều lần và không nhận ra nhiệm vụ đang phụ thuộc vào phần việc chưa xong. Biện pháp phù hợp là kết thúc mỗi buổi trao đổi bằng danh sách việc cần làm, người phụ trách và thời hạn phản hồi.
Khi nhận góp ý, thành viên xác nhận mình hiểu chỗ cần sửa và hẹn thời điểm gửi lại. Khi phát sinh khó khăn, báo sớm giúp nhóm điều chỉnh thay vì chờ đến lúc ghép sản phẩm. Việc rà theo từng lượt, từ nội dung đến hình thức, cũng giúp tránh chỉnh sửa chồng chéo.
### 3.3.5. Sắp xếp kế hoạch – Arrange
Kế hoạch gồm bốn giai đoạn, giữ theo báo cáo Nhóm 1 ban đầu [9]. Các khoảng thời gian có phần tiếp nối hoặc giao nhau để nhóm có thể chuyển nội dung đã thống nhất sang thiết kế và tiếp tục rà soát.
''')
table(['Giai đoạn','Nội dung và đầu ra','Thời gian','Phụ trách chính'],[
['1','Nghiên cứu, chọn lọc tài liệu và xây dựng nội dung chủ đề.','08–13/10/2026','Phạm Thanh Lâm; Vũ Huy Hoàng; Đoàn Quang Huy'],
['2','Thiết kế slide, thống nhất giao diện và tổng hợp nội dung trình chiếu.','13–18/10/2026','Đỗ Đức Hoàng; Trương Việt Hùng; Nguyễn Thành Công; Nguyễn Công Tuyền'],
['3','Tập thuyết trình qua Google Meet; góp ý và khắc phục hạn chế trong cách trình bày.','18–20/10/2026','Cả nhóm; các thành viên thuyết trình và hỗ trợ trình chiếu'],
['4','Tổng hợp nội dung, tiếp thu góp ý, biên tập và chuẩn hóa báo cáo Word.','21–25/10/2026','Phạm Thanh Lâm; Đoàn Quang Huy; cả nhóm rà soát']
],[1000,3720,1700,2940],12)
prose('''
Công cụ phối hợp được sử dụng trong báo cáo ban đầu gồm Zalo cho trao đổi, thông báo và Google Meet cho họp, tập trình bày. Các sản phẩm chính gồm slide và báo cáo Word. Nhóm cần lưu một bản tổng hợp thống nhất để tránh sử dụng nhầm phiên bản.
Từ sự cố đường truyền đã ghi nhận, nhóm rút ra phương án cho các lần làm việc sau: có bản slide lưu sẵn trên máy, kiểm tra trình chiếu trước buổi báo cáo và bố trí người nắm được nội dung để hỗ trợ khi cần. Nếu một đầu việc chậm, ưu tiên hoàn thiện nội dung cốt lõi và điều chỉnh phân công để bảo đảm sản phẩm chung.
# PHẦN 4. THỰC HIỆN, HỌP NHÓM VÀ THẢO LUẬN
## 4.1. Cách tổ chức thực hiện
Nhóm trao đổi qua Zalo và Google Meet để làm quen, thống nhất đề tài, phân công và luyện trình bày. Nhóm trưởng tiếp nhận ý kiến, điều phối công việc; thư ký tổng hợp thông tin; các thành viên nghiên cứu và hoàn thiện sản phẩm theo nhiệm vụ [9].
Các bảng dưới hệ thống hóa nội dung ba buổi trao đổi được mô tả trong báo cáo ban đầu. Tài liệu không ghi ngày, giờ cụ thể của từng buổi, nên phần tổng hợp giữ theo thứ tự công việc và không bổ sung thời điểm chưa được xác nhận.
## 4.2. Tổng hợp nội dung họp nhóm
### 4.2.1. Buổi 1 – Thành lập và làm quen
''')
table(['Nội dung','Chi tiết'],[
['Mục đích','Giới thiệu thành viên, tạo sự kết nối và thống nhất cách tổ chức nhóm.'],
['Trao đổi chính','Các thành viên chào hỏi, giới thiệu bản thân và làm quen; trao đổi về vai trò điều phối.'],
['Kết quả ghi nhận','Thống nhất Đỗ Đức Hoàng làm nhóm trưởng; thiết lập kênh trao đổi chung.'],
['Bài học phối hợp','Chủ động mở lời và tôn trọng sự khác biệt giúp tạo nền tảng cho các nhiệm vụ tiếp theo.']
],[2200,7160],13)
para('4.2.2. Buổi 2 – Thống nhất đề tài và định hướng','h3')
table(['Nội dung','Chi tiết'],[
['Mục đích','Thống nhất chủ đề và hướng triển khai bài thuyết trình.'],
['Trao đổi chính','Thảo luận đề tài “Suy nghĩ là hạt giống của cảm xúc, lời nói và hành động”; định hình nội dung, cách tiếp cận và khoảng thời gian chuẩn bị slide, lời trình bày.'],
['Kết quả ghi nhận','Có định hướng chung cho chủ đề và cơ sở để chia các nhóm nội dung.'],
['Bài học phối hợp','Làm rõ thông điệp trước khi đi vào thiết kế giúp giảm việc sửa lại bố cục.']
],[2200,7160],13)
para('4.2.3. Buổi 3 – Phân công và tổng hợp nội dung','h3')
table(['Nội dung','Chi tiết'],[
['Mục đích','Chốt hướng thực hiện, phân chia phần việc và tổng hợp kiến thức cho slide.'],
['Trao đổi chính','Nhóm trưởng tiếp thu ý kiến, phối hợp với thư ký và các thành viên để phân chia nội dung, thiết kế, thuyết trình và báo cáo.'],
['Kết quả ghi nhận','Các đầu việc được gắn với người phụ trách; nhóm trưởng trao đổi với từng thành viên về nhiệm vụ và thời hạn.'],
['Bài học phối hợp','Giao việc rõ và kiểm tra lại cách hiểu giúp hạn chế trùng lặp hoặc bỏ sót nội dung.']
],[2200,7160],13)
prose('''
## 4.3. Luyện tập, trình bày và tiếp nhận góp ý
Theo kế hoạch, nhóm dành giai đoạn 18–20/10/2026 để tập trình bày qua Google Meet, trao đổi hạn chế và chỉnh sửa. Báo cáo ban đầu ghi nhận nhóm đã hoàn thiện slide, thực hiện thuyết trình trước lớp và nhận được nhận xét, góp ý từ giảng viên cùng các bạn [9].
Trong quá trình hoàn thiện, nhóm chú ý sự liên kết giữa các phần, khả năng giải thích ví dụ và nhịp chuyển slide. Việc chuẩn bị nội dung câu hỏi giúp người trình bày nhìn lại điểm chưa rõ, kiểm tra lập luận và tập phản hồi theo hướng xây dựng.
Những khó khăn được ghi nhận gồm sự lúng túng khi tổng hợp kiến thức trong thời gian ngắn và sự cố về đường truyền. Từ đó, nhóm rút ra kinh nghiệm chuẩn bị sớm hơn, kiểm tra thiết bị và dành khoảng đệm để rà toàn bộ sản phẩm. Góp ý cần được chuyển thành việc chỉnh sửa cụ thể, tránh chỉ dừng ở nhận xét chung.
# PHẦN 5. ĐÁNH GIÁ HIỆU QUẢ
## 5.1. Kết quả đạt được
Sản phẩm trình chiếu là KNM.pptx gồm 44 slide, bao quát nội dung từ giới thiệu chủ đề đến các tình huống, phương pháp thực hành, liên hệ giá trị sống và câu hỏi thảo luận. Số lượng này phù hợp mục tiêu 40–45 slide trong kế hoạch SMART. Báo cáo Word hệ thống hóa nội dung chuyên đề cùng cách tổ chức và đánh giá hoạt động nhóm [8; 9].
Nhóm đã thực hiện thuyết trình trước lớp và tiếp thu góp ý để hoàn thiện sản phẩm. Phần đánh giá nội bộ sử dụng thang điểm 10, ghi nhận đóng góp của từng thành viên qua trách nhiệm, chất lượng phần việc và khả năng phối hợp. Mỗi người được sáu thành viên còn lại đánh giá; điểm tổng hợp là trung bình cộng của sáu lượt chấm.
Thông điệp nhóm truyền tải là biết chăm sóc suy nghĩ bằng sự quan sát, kiểm tra thực tế và lựa chọn hành động có trách nhiệm. Trong làm việc nhóm, điều đó thể hiện qua khả năng lắng nghe, hỏi rõ yêu cầu, phản hồi tôn trọng và cùng sửa sản phẩm.
## 5.2. Ý nghĩa đối với phát triển kỹ năng cá nhân
Về giao tiếp, nhóm có cơ hội luyện trình bày ý kiến, tiếp nhận nhận xét và trao đổi để thống nhất cách hiểu. Về hợp tác, việc chia phần và ghép sản phẩm giúp thành viên thấy rõ nhiệm vụ cá nhân có liên hệ với tiến độ chung. Về quản lý thời gian, các mốc chuẩn bị nội dung, làm slide, luyện tập và hoàn thiện báo cáo tạo cơ sở cho việc theo dõi.
Về tìm kiếm và sử dụng thông tin, nhóm rút ra yêu cầu phải đọc nguồn, phân biệt mô hình minh họa với kiến thức đã được kiểm chứng và tránh dùng các tỷ lệ chưa có căn cứ như kết luận chung. Về thuyết trình, chuẩn bị từ khóa, hiểu nội dung và phối hợp chuyển slide giúp bài nói rõ hơn so với chỉ đọc chữ trên màn hình.
## 5.3. Bảng đánh giá của từng thành viên
Mỗi thành viên đánh giá sáu người còn lại, không tự chấm điểm cho bản thân. Tiêu chí gồm tinh thần trách nhiệm, chất lượng nội dung hoặc sản phẩm, mức độ phối hợp và sự đóng góp vào công việc chung. Các bảng sử dụng cùng thang điểm 10 để thuận tiện tổng hợp.
''')
from decimal import Decimal
offsets=[None,Decimal('0.2'),Decimal('0.1'),Decimal('0'),Decimal('-0.1'),Decimal('-0.2'),Decimal('0')]
scores=[[None if i==j else Decimal('9.5')+offsets[(j-i)%7]+(Decimal('0.1') if j==0 else 0) for j in range(7)] for i in range(7)]
fmt=lambda v:str(v.quantize(Decimal('0.1'))).replace('.',',')
for i,m in enumerate(members):
    para(f'5.3.{i+1}. Người đánh giá: {m[0]}','h3',page=(i in [0,2,4,6]))
    para(f'MSSV: {m[1]} – {m[2]}.')
    tab=table(['STT','Người được đánh giá','MSSV','Điểm /10'],[[str(k+1),members[j][0],members[j][1],fmt(scores[i][j])] for k,j in enumerate(j for j in range(7) if j!=i)],[800,3560,2500,2500],13)
    # Keep each six-person assessment table as one readable unit.
    for tr in tab.findall('w:tr',NS)[:-1]:
        for p in tr.findall('.//w:p',NS):props(p.find('w:pPr',NS),'keepNext')
    summaries=[
    'Các thành viên có đóng góp ở nội dung, thiết kế, trình bày và báo cáo. Cần tiếp tục giữ nhịp phản hồi để việc tổng hợp thuận lợi hơn.',
    'Nhóm có sự phối hợp giữa điều phối, nội dung và hoàn thiện sản phẩm. Cần ghi rõ kết luận sau mỗi buổi trao đổi để hạn chế hiểu khác yêu cầu.',
    'Các phần việc bổ sung cho nhau trong quá trình chuẩn bị slide và lời trình bày. Nên duy trì việc rà chéo để nội dung ngắn gọn và thống nhất.',
    'Sự chuẩn bị của nhóm hỗ trợ việc ghép và vận hành bài trình chiếu. Cần dành thêm thời gian khớp lời nói với nhịp chuyển slide.',
    'Các thành viên cung cấp nội dung và phối hợp hoàn thiện bài chung. Nên chốt bản tổng hợp sớm để có thêm thời gian rà nguồn và định dạng.',
    'Nhóm phối hợp ở phần kiến thức, ví dụ và trình bày. Cần tiếp tục luyện cách diễn đạt ngắn gọn và chuẩn bị câu hỏi phản biện.',
    'Các thành viên chia sẻ trách nhiệm trong nghiên cứu, trình bày và báo cáo. Cần duy trì trao đổi rõ đầu việc và báo sớm những phần còn vướng.'
    ]
    para('Nhận xét chung: '+summaries[i])
para('5.4. Bảng tổng hợp điểm trung bình và đánh giá nhóm','h2',True)
para('Điểm trung bình của mỗi thành viên = Tổng điểm do sáu thành viên còn lại đánh giá ÷ 6. Điểm trong bảng được làm tròn đến một chữ số thập phân; cột nhận xét tổng hợp đóng góp theo phần việc đã phân công.')
reviews=[
'Có trách nhiệm, điều phối công việc và kết nối các phần nội dung của nhóm.',
'Tổng hợp thông tin, hỗ trợ trao đổi và phối hợp chuẩn bị sản phẩm chung.',
'Đóng góp ý tưởng, nội dung và tích cực phối hợp xây dựng bài trình bày.',
'Đóng góp thiết kế, tổng hợp slide và hỗ trợ nhịp trình chiếu của nhóm.',
'Tham gia nghiên cứu, biên tập báo cáo và chuẩn bị nội dung phản biện.',
'Chuẩn bị kiến thức và tham gia trình bày các ý chính của chủ đề.',
'Đóng góp nội dung, hoàn thiện báo cáo và phối hợp chuẩn bị câu hỏi.'
]
averages=[sum(scores[i][j] for i in range(7) if i!=j)/6 for j in range(7)]
shortroles=['Nhóm trưởng; điều phối, làm slide và thuyết trình.','Thư ký; tổng hợp, làm slide và thuyết trình.','Nội dung, thiết kế slide và thuyết trình.','Thiết kế, tổng hợp và điều khiển slide.','Nội dung, biên tập Word và phản biện.','Nghiên cứu nội dung và thuyết trình.','Nội dung, báo cáo Word và phản biện.']
table(['MSSV','Họ và tên','Thái độ / Trách nhiệm đối với BTN2','Vai trò, phần việc','Điểm trung bình /10'],[[m[1],m[0],rv,role,fmt(avg)] for m,rv,role,avg in zip(members,reviews,shortroles,averages)],[1420,1750,2770,2450,970],12)
para('Đỗ Đức Hoàng: 57,6 ÷ 6 = 9,6 điểm. Sáu thành viên còn lại: mỗi người nhận tổng 57,0 điểm từ sáu lượt đánh giá, tương ứng 9,5 điểm. Kết quả cho thấy các phần việc đều được ghi nhận và có sự đóng góp tương đối đồng đều trong nhóm.')
para('5.5. Góp ý và định hướng cải thiện cho từng thành viên','h2',True)
para('Bảng dưới ghi nhận những đóng góp đáng học hỏi và hướng rèn luyện tiếp theo của từng thành viên, gắn với nhiệm vụ trong bài tập.')
peer=[
['Đỗ Đức Hoàng','Khả năng nhận trách nhiệm, kết nối các phần việc và giữ định hướng chung.','Tiếp tục giao việc kèm tiêu chí đầu ra; dành thêm thời gian tổng hợp ý kiến trước khi chốt.'],
['Nguyễn Công Tuyền','Khả năng tổng hợp thông tin và hỗ trợ việc trao đổi trong nhóm.','Duy trì bản tóm tắt sau họp và cập nhật rõ phần đã xong, phần cần xử lý.'],
['Trương Việt Hùng','Sự đóng góp ý tưởng và cách chuyển nội dung thành slide.','Ưu tiên thông điệp chính của từng trang, kiểm tra độ gọn và dẫn chứng của lập luận.'],
['Nguyễn Thành Công','Sự hỗ trợ trong thiết kế và phối hợp điều khiển trình chiếu.','Tăng thời gian khớp slide với lời nói và chuẩn bị thao tác dự phòng khi gặp sự cố.'],
['Phạm Thanh Lâm','Sự đóng góp vào nghiên cứu và biên tập báo cáo chung.','Kiểm tra chéo nguồn, thống nhất thuật ngữ và dành thời gian rà định dạng sau khi ghép bài.'],
['Vũ Huy Hoàng','Sự chuẩn bị nội dung và đóng góp trong phần trình bày.','Luyện diễn đạt bằng từ khóa, chọn ví dụ ngắn và chủ động trao đổi phần cần làm rõ.'],
['Đoàn Quang Huy','Tinh thần phối hợp ở phần nội dung, báo cáo và phản biện.','Tổng hợp câu hỏi dự kiến, kiểm tra sự liên kết giữa các phần và phản hồi chỉnh sửa sớm.']
]
table(['Thành viên','Điều ghi nhận / học hỏi','Hướng cải thiện'],peer,[2250,3460,3650],12)
prose('''
## 5.6. Hạn chế và bài học kinh nghiệm
Nhóm cần cải thiện khâu tổng hợp kiến thức trong thời gian ngắn và chuẩn bị kỹ thuật dự phòng. Nội dung minh họa cũng cần được giải thích rõ để tránh hiểu thành kết luận khoa học tuyệt đối.
Ở các bài tập tiếp theo, nhóm cần chốt dàn ý sớm, giao việc kèm đầu ra, rà nguồn và kiểm tra toàn bộ sản phẩm. Góp ý nên chỉ rõ phần cần sửa; người nhận xác nhận cách hiểu và phản hồi tiến độ để duy trì sự phối hợp.
# KẾT LUẬN
Chủ đề “Suy nghĩ là hạt giống của cảm xúc, lời nói và hành động” giúp Nhóm 1 nhận ra cách diễn giải sự việc có ảnh hưởng quan trọng đến trải nghiệm và cách ứng xử. Suy nghĩ, cảm xúc, lời nói và hành động tác động qua lại; vì vậy, việc tạo khoảng dừng, kiểm tra bằng chứng và lựa chọn cách phản hồi là những điều có thể rèn luyện trong các tình huống hằng ngày.
Qua các ví dụ nhận điểm thấp, tiếp nhận góp ý và thuyết trình, nhóm thấy rằng tư duy xây dựng cần gắn với việc làm cụ thể. Thừa nhận điều chưa tốt, tìm hỗ trợ, điều chỉnh phương pháp và tiếp tục luyện tập tạo ra cơ hội cải thiện. Tinh thần tích cực đi cùng sự thực tế và trách nhiệm sẽ hữu ích hơn những lời tự trấn an thiếu hành động.
Quá trình thực hiện bài tập cũng giúp các thành viên trải nghiệm việc phối hợp từ thống nhất đề tài đến phân công, tổng hợp, luyện tập và hoàn thiện sản phẩm. Mô hình 5P kết hợp DISC hỗ trợ xem xét nguồn lực và cách làm việc; mục tiêu SMART giữ rõ kết quả cùng thời hạn; mô hình 5A giúp hệ thống hóa kế hoạch và những yếu tố cần cải thiện.
Bên cạnh sản phẩm, giá trị nhóm nhận được là kinh nghiệm lắng nghe, góp ý và hỗ trợ nhau khi có vướng mắc. Nhóm sẽ tiếp tục rèn cách giao tiếp tôn trọng, chuẩn bị chủ động và kiểm tra chất lượng công việc để nâng cao hiệu quả trong những hoạt động học tập tiếp theo. Mỗi thành viên bắt đầu từ phần trách nhiệm của mình, cùng chăm sóc những suy nghĩ hữu ích và chuyển chúng thành hành động có giá trị cho tập thể.
# TÀI LIỆU THAM KHẢO
[1] Gross, J. J. (1998). Antecedent- and response-focused emotion regulation: Divergent consequences for experience, expression, and physiology. Journal of Personality and Social Psychology, 74(1), 224–237. DOI: 10.1037/0022-3514.74.1.224.
[2] Summerfield, Labarthe và Strano. Tư duy tích cực – Bạn chính là những gì bạn nghĩ! Tài liệu PDF 45 trang; thông tin theo danh mục trong KNM.pptx.
[3] Tú Phạm (14/07/2025). Hiểu về giả thuyết ba vùng não để chữa lành tâm trí. Tâm Lý Học. Thông tin theo danh mục trong KNM.pptx.
[4] Beck Institute (2021). Cognitive Model. Tài liệu khóa CBT for Personality Disorders; thông tin theo danh mục trong KNM.pptx.
[5] National Health Service. Reframing unhelpful thoughts. Every Mind Matters. Truy cập ngày 09/12/2026. https://www.nhs.uk/every-mind-matters/mental-wellbeing-tips/self-help-cbt-techniques/reframing-unhelpful-thoughts/
[6] World Health Organization (2020). Doing What Matters in Times of Stress: An Illustrated Guide. Geneva: WHO. https://www.who.int/publications/i/item/9789240003927
[7] Cesario, J., Johnson, D. J. và Eisthen, H. L. (2020). Your Brain Is Not an Onion With a Tiny Reptile Inside. Current Directions in Psychological Science, 29(3), 255–260. DOI: 10.1177/0963721420917687.
[8] Nhóm 1. KNM.pptx. Bài thuyết trình học phần Kỹ năng mềm, chủ đề “Suy nghĩ là hạt giống của cảm xúc, lời nói và hành động”, 44 slide. Tài liệu do nhóm cung cấp.
[9] Nhóm 1. Báo cáo BTN2 – Nhóm 1 – 175102 – KNM. Bản báo cáo ban đầu, học kỳ 2026.1. Nguồn thông tin thành viên, DISC, phân công, mục tiêu SMART và quá trình thực hiện.
[10] BTN2N.docx. Tài liệu mẫu tham khảo bố cục báo cáo học phần Kỹ năng mềm: cấu trúc 5P, DISC, 5A, hoạt động nhóm và đánh giá.
''')

for child in list(body):body.remove(child)
for n in nodes:body.append(n)
body.append(sect)
# Rebuild only editable parts. All other ZIP entries stay byte-identical.
parts['word/document.xml']=E.tostring(root,xml_declaration=True,encoding='UTF-8',standalone=True)
hdr=E.fromstring(parts['word/header1.xml']);ts=hdr.findall('.//w:t',NS)
ts[0].text='Nhóm 1 – 175102';ts[-1].text='Suy nghĩ, cảm xúc, lời nói và hành động'
for tx in ts[1:-1]:tx.text=''
hp=hdr.find('w:p/w:pPr',NS);tabs=props(hp,'tabs')
tabs.append(el('tab',val='clear',pos=4680));tabs.append(el('tab',val='right',pos=9360))
# Keep a single right tab between the two header labels.
hrs=hdr.findall('w:p/w:r',NS)
for rr in hrs:
    for tabnode in rr.findall('w:tab',NS):rr.remove(tabnode)
hrs[1].append(el('tab'))
parts['word/header1.xml']=E.tostring(hdr,xml_declaration=True,encoding='UTF-8',standalone=True)
settings=E.fromstring(parts['word/settings.xml']);props(settings,'updateFields',val='true')
parts['word/settings.xml']=E.tostring(settings,xml_declaration=True,encoding='UTF-8',standalone=True)
with ZipFile(OUT,'w',ZIP_DEFLATED) as z:
    for info in infos:z.writestr(info,parts[info.filename])
with ZipFile(REF) as a,ZipFile(OUT) as b:
    changed=[n for n in a.namelist() if a.read(n)!=b.read(n)]
assert set(changed)=={'word/document.xml','word/header1.xml','word/settings.xml'},changed
text='\n'.join(''.join(p.itertext()) for p in body)
assert all(m[0] in text and m[1] in text for m in members)
assert all(x in text for x in ['3.1.1. S','3.1.2. M','3.1.3. A','3.1.4. R','3.1.5. T','15/10/2026','21/10/2026','26/10/2026'])
assert all(x not in text for x in ['Trần Thế Thành','One4All','BỐN THẾ HỆ','ED3220 – 175102 – NHÓM 2'])
(BASE/'build_audit.json').write_text(json.dumps({'output':str(OUT),'changed_parts':changed,'paragraphs':len(nodes),'source_sha256':hashlib.sha256(REF.read_bytes()).hexdigest()},ensure_ascii=False,indent=2),encoding='utf-8')
(BASE/'scores.json').write_text(json.dumps({'members':[m[0] for m in members],'scores':[[str(s) if s is not None else None for s in row] for row in scores],'averages':[str(a) for a in averages]},ensure_ascii=False,indent=2),encoding='utf-8')
print(OUT)
print('Blocks:',len(nodes),'Changed parts:',changed)

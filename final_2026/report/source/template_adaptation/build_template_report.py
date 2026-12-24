"""Course-format adaptation; verified research content is preserved."""
from pathlib import Path
import sys,re,json
from docx import Document
from docx.shared import Cm,Pt,Inches,RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.section import WD_SECTION_START
from docx.enum.table import WD_TABLE_ALIGNMENT,WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
HERE=Path(__file__).resolve().parent;BASE=HERE.parent
sys.path.insert(0,str(BASE));import report_content as c
D=Document();S=D.sections[0]
S.page_width=Cm(21);S.page_height=Cm(29.7)
for k in ['top_margin','bottom_margin','left_margin','right_margin']:setattr(S,k,Cm(2))
S.header_distance=Cm(.7);S.footer_distance=Cm(.8)
S.different_first_page_header_footer=False
BODY='HCR Batang';HEAD='HCR Dotum';LATIN='Times New Roman'

def font(style,size,korean=BODY,bold=False):
 style.font.name=LATIN;style.font.size=Pt(size);style.font.bold=bold;style.font.color.rgb=RGBColor(0,0,0)
 rp=style.element.get_or_add_rPr();rf=rp.rFonts
 if rf is None:rf=OxmlElement('w:rFonts');rp.insert(0,rf)
 for k,v in [('ascii',LATIN),('hAnsi',LATIN),('eastAsia',korean),('cs',LATIN)]:rf.set(qn('w:'+k),v)
 for k in ['asciiTheme','hAnsiTheme','eastAsiaTheme','cstheme']:
  if qn('w:'+k) in rf.attrib:del rf.attrib[qn('w:'+k)]
 w=OxmlElement('w:w');w.set(qn('w:val'),'90');rp.append(w)
 spacing=OxmlElement('w:spacing');spacing.set(qn('w:val'),'-4');rp.append(spacing)
for name,size,k,b in [('Normal',10,BODY,False),('Title',17,BODY,False),('Subtitle',15,BODY,False),('Heading 1',11,HEAD,True),('Heading 2',11,HEAD,True),('Heading 3',10,HEAD,True),('Caption',9,HEAD,False),('Footer',9,BODY,False)]:font(D.styles[name],size,k,b)
D.styles['Subtitle'].font.italic=False
for el in D.styles['Title'].element.xpath('./w:pPr/w:pBdr/w:bottom'):el.set(qn('w:val'),'nil')
f=D.styles['Normal'].paragraph_format;f.line_spacing=1.38;f.space_after=Pt(4);f.first_line_indent=Pt(10);f.widow_control=True
for st in ['Heading 1','Heading 2','Heading 3']:
 f=D.styles[st].paragraph_format;f.keep_with_next=True;f.space_before=Pt(10);f.space_after=Pt(6);f.first_line_indent=Pt(0)
D.styles['Heading 1'].paragraph_format.alignment=WD_ALIGN_PARAGRAPH.CENTER
for st in ['Title','Subtitle','Caption']:
 D.styles[st].paragraph_format.first_line_indent=Pt(0)
D.styles['Caption'].paragraph_format.line_spacing=1.15
D.styles['Caption'].paragraph_format.space_after=Pt(5)
D.core_properties.title=c.TITLE;D.core_properties.author='Yamin Myat Aung';D.core_properties.subject='컴퓨터비전프로젝트 최종보고서, 교수 제공 양식 구조 적용'

def p(text,style=None,size=None,center=False):
 text=text.replace('표지와 참고문헌', '위 링크와 참고문헌')
 text=text.replace('L=BCE+0.5Lsource+0.5Lquery+0.5Lrank+0.02Lpositive+0.5Lkeep이다.', 'L = BCE + 0.5 Lsource + 0.5 Lquery + 0.5 Lrank + 0.02 Lpositive + 0.5 Lkeep이다.')
 x=D.add_paragraph(text,style=style)
 if center:x.alignment=WD_ALIGN_PARAGRAPH.CENTER;x.paragraph_format.first_line_indent=Pt(0)
 elif style is None:x.alignment=WD_ALIGN_PARAGRAPH.JUSTIFY
 if size:
  for r in x.runs:r.font.size=Pt(size)
 return x

def link(par,label,target,size=9):
 rel=par.part.relate_to(target,'http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink',True)
 hy=OxmlElement('w:hyperlink');hy.set(qn('r:id'),rel);r=OxmlElement('w:r');pr=OxmlElement('w:rPr');sz=OxmlElement('w:sz');sz.set(qn('w:val'),str(int(size*2)));pr.append(sz);r.append(pr);t=OxmlElement('w:t');t.text=label;r.append(t);hy.append(r);par._p.append(hy)

foot=S.footer.paragraphs[0];foot.alignment=WD_ALIGN_PARAGRAPH.CENTER;foot.add_run('- ')
fld=OxmlElement('w:fldSimple');fld.set(qn('w:instr'),'PAGE');foot._p.append(fld);foot.add_run(' -')
cols=1
def column(n):
 global cols
 if cols==n:return
 sec=D.add_section(WD_SECTION_START.CONTINUOUS)
 e=sec._sectPr.find(qn('w:cols'))
 if e is None:e=OxmlElement('w:cols');sec._sectPr.append(e)
 e.set(qn('w:num'),str(n));e.set(qn('w:space'),'510');e.set(qn('w:equalWidth'),'1')
 cols=n

def wide_table(data):
 column(1)
 x=p(data['caption'],'Caption');x.paragraph_format.keep_with_next=True
 n=len(data['headers']);t=D.add_table(rows=1,cols=n);t.autofit=False;t.alignment=WD_TABLE_ALIGNMENT.CENTER
 if n==2:parts=[.28,.72]
 elif n==3:parts=[.31,.31,.38]
 else:parts=[.31]+[.69/(n-1)]*(n-1)
 for co,part in zip(t.columns,parts):co.width=Cm(17*part)
 for i,v in enumerate(data['headers']):t.rows[0].cells[i].text=str(v)
 repeat=OxmlElement('w:tblHeader');t.rows[0]._tr.get_or_add_trPr().append(repeat)
 for vals in data['rows']:
  cells=t.add_row().cells
  for i,v in enumerate(vals):cells[i].text=str(v)
 for ri,row in enumerate(t.rows):
  row._tr.get_or_add_trPr().append(OxmlElement('w:cantSplit'))
  for ci,cell in enumerate(row.cells):
   cell.width=Cm(17*parts[ci]);cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.TOP
   pr=cell._tc.get_or_add_tcPr();bd=OxmlElement('w:tcBorders')
   for ed in ['top','left','bottom','right']:
    el=OxmlElement('w:'+ed);el.set(qn('w:val'),'single');el.set(qn('w:sz'),'4');el.set(qn('w:color'),'777777');bd.append(el)
   pr.append(bd);m=OxmlElement('w:tcMar')
   for ed in ['top','left','bottom','right']:
    el=OxmlElement('w:'+ed);el.set(qn('w:w'),'60');el.set(qn('w:type'),'dxa');m.append(el)
   pr.append(m)
   if ri==0:
    shade=OxmlElement('w:shd');shade.set(qn('w:fill'),'F0F0F0');pr.append(shade)
   for x in cell.paragraphs:
    x.paragraph_format.first_line_indent=Pt(0);x.paragraph_format.line_spacing=1.1;x.paragraph_format.space_after=Pt(2)
    if ri<len(t.rows)-1:x.paragraph_format.keep_with_next=True
    for r in x.runs:r.font.size=Pt(9);r.bold=ri==0
 column(2)

def figure(data):
 column(1)
 x=D.add_paragraph();x.alignment=WD_ALIGN_PARAGRAPH.CENTER;x.paragraph_format.first_line_indent=Pt(0);x.paragraph_format.keep_with_next=True
 # Figures span both columns, keeping technical labels readable.
 x.add_run().add_picture(str(BASE/'figures'/data['name']),width=Cm(16.4))
 x=p(data['caption'],'Caption');x.paragraph_format.keep_with_next=False
 column(2)

eq_n=0
# Split long equations at their meaningful component boundaries for a narrow column.
eqs={
 'S = H P⁻ Hᵀ + R,    K = P⁻ Hᵀ S⁻¹,    x = x⁻ + K(z − Hx⁻)':['S = H P⁻ Hᵀ + R','K = P⁻ Hᵀ S⁻¹','x = x⁻ + K(z − Hx⁻)'],
 'u = [normalize(old), normalize(new), normalize(new)−normalize(old), cx,cy,w,h,Δt]':['o = normalize(old), n = normalize(new)','u = [o, n, n−o, cx,cy,w,h,Δt]'],
 'd = 2 tanh(MLP₁₉₇→₆₄→₃₂→₂(u)),    L = Ldet + SmoothL1(d, dGT)':['d = 2 tanh(MLP₁₉₇→₆₄→₃₂→₂(u))','L = Ldet + SmoothL1(d, dGT)'],
 'sassoc = sbase + α m(pmotion) + (1−α) a(pappearance) − r(q),    α = σ(g(pcontext))':['α = σ(g(pcontext))','sassoc = sbase + α m(pmotion)','            + (1−α) a(pappearance) − r(q)'],
 'Aij = candidate_logit(i,j) − no_match_logit(i) − bias':['Aij = candidate_logit(i,j)','        − no_match_logit(i) − bias'],
 'sprior = sbase − 4σ(zcontinuity),    sfused = sbase − 4σ(zcontinuity − tanh(zperson))':['sprior = sbase − 4σ(zcontinuity)','sfused = sbase − 4σ(zcontinuity − tanh(zperson))'],
}
def equation(text):
 global eq_n
 eq_n+=1;lines=eqs.get(text,[text]);x=p('\n'.join(lines),size=9)
 x.alignment=WD_ALIGN_PARAGRAPH.LEFT;x.paragraph_format.first_line_indent=Pt(0);x.paragraph_format.keep_together=True
 x.paragraph_format.tab_stops.add_tab_stop(Cm(7.65),WD_ALIGN_PARAGRAPH.RIGHT)
 x.add_run('\t('+str(eq_n)+')').font.size=Pt(9)

x=p('학습 기반 ID 재연결을 결합한\n모듈형 다중 객체 추적기의 구현과 분석','Title',center=True)
x.paragraph_format.space_after=Pt(10)
x=p('중앙대학교 소프트웨어학부 야민먓아웅 (20233523)',size=11,center=True);x.paragraph_format.space_after=Pt(8)
x=p('Implementation and Analysis of a Modular Multi-Object Tracker\nwith Learned ID Re-Linking','Subtitle',center=True);x.paragraph_format.space_after=Pt(8)
x=p('Yamin Myat Aung',size=10,center=True);x.paragraph_format.space_after=Pt(9)
p('요  약',size=11,center=True)
ko='본 프로젝트에서는 사전학습 YOLOv8n과 OSNet에 자체 Kalman filter, 단계별 매칭 및 학습 기반 ID 재연결을 결합하였다. 공유 YOLO 특징을 이용하는 Motion MLP와 candidate/no-match 및 person·continuity head를 역전파로 학습하고 고정 안전 규칙을 적용하였다. 동일 YOLO 검출을 사용한 MOT17 개발 장면 04·05·11의 2,787프레임 비교에서 대표 seed의 IDF1은 59.164→64.914, HOTA는 46.999→52.066으로 높아졌으며 FN은 28,557→24,519로 줄었다. 반면 FP·IDSW·Frag와 실행 비용은 증가하였다. 별도 T4 세션에서는 사용되지 않는 OSNet classifier만 제거하여 출력과 정확도를 유지하면서 allocated GPU memory를 6.67 MiB 줄였다. 본 결과는 원 논문의 benchmark 재현이나 모든 지표에서의 우월성을 의미하지 않으며, 구현·학습·실패 분석과 자원 비용 검증을 함께 보고한다.'
x=p(ko,size=9.2);x.paragraph_format.line_spacing=1.23;x.paragraph_format.space_after=Pt(7)
p('Abstract',size=11,center=True)
en='This project combines pretrained YOLOv8n and OSNet with a custom Kalman filter, staged association, and learned ID re-linking. A motion MLP using shared YOLO features and candidate/no-match, continuity, and person heads were trained by backpropagation, then used with a fixed safety guard. With identical YOLO detections on 2,787 frames from the previously used MOT17 development scenes 04, 05, and 11, primary-seed IDF1 increased from 59.164 to 64.914 and HOTA from 46.999 to 52.066; FN decreased from 28,557 to 24,519. FP, identity switches, fragmentation, and runtime increased. In a separate T4 session, removing only the unused OSNet classifier preserved measured outputs and accuracy while reducing peak allocated GPU memory by 6.67 MiB. The results describe an accuracy–cost trade-off, not overall superiority or reproduction of the original paper benchmark.'
x=p(en,size=9.2);x.paragraph_format.line_spacing=1.15;x.paragraph_format.space_after=Pt(6)
p('Key words',size=10,center=True)
x=p('Multi-object tracking, ByteTrack, ID re-linking, Motion MLP, Output equivalence',size=9.2,center=True);x.paragraph_format.space_after=Pt(9)
column(2)
# Reorganize into the example's six major sections; preserve every research block.
major={0:'Ⅰ. 서  론',2:'Ⅱ. 제안 시스템과 모듈 구현',6:'Ⅲ. 학습 및 실험 설계',8:'Ⅳ. 결과 및 분석',13:'Ⅴ. 결론',14:'Ⅵ. 부록'}
subtitles={0:'1. 연구 배경과 목표',1:'2. 관련 연구와 비교 기준',2:'1. 전체 구조와 정보 흐름',3:'2. 기본 추적 모듈',4:'3. 공유 특징 Motion MLP',5:'4. 외형 메모리와 ID 재연결',6:'1. 학습 조건과 모듈 검증',7:'2. 최종 평가 설계',8:'1. 공식 ByteTrack 정확도 비교',9:'2. GT 위치 오차',10:'3. 시간 및 공간 비용',11:'4. 출력 보존 classifier 제거',12:'5. 실패 사례와 피드백 분석',14:'코드와 재현 자료'}
for idx,(title,blocks) in enumerate(c.SECTIONS):
 if blocks and blocks[0][0] in ['fig','table']:column(1)
 if idx in major:p(major[idx],'Heading 1')
 if idx in subtitles:p(subtitles[idx],'Heading 2')
 if idx==14:
  x=D.add_paragraph();x.paragraph_format.first_line_indent=Pt(0)
  link(x,'GitHub: Yamin310702/bytetrack-association-study',c.GITHUB,9)
 for kind,data in blocks:
  if kind=='p':p(data)
  elif kind=='sub':p(re.sub(r'^\d+\.\d+\.\s*','',data),'Heading 3')
  elif kind=='eq':equation(data)
  elif kind=='table':wide_table(data)
  elif kind=='fig':figure(data)
# Keep references in the same two-column article flow.
p('참 고 문 헌','Heading 1')
for reference,target in c.REFERENCES:
 x=p(reference,size=10);x.alignment=WD_ALIGN_PARAGRAPH.LEFT;x.paragraph_format.first_line_indent=Pt(-10);x.paragraph_format.left_indent=Pt(10);x.paragraph_format.line_spacing=1.1;x.paragraph_format.keep_with_next=True;x.paragraph_format.space_after=Pt(1)
 x=D.add_paragraph();x.paragraph_format.first_line_indent=Pt(0);x.paragraph_format.line_spacing=1.0;x.paragraph_format.space_after=Pt(5)
 # Shorter visible link labels prevent narrow-column URL overflow; targets remain complete.
 label=target.replace('https://','')
 if 'openaccess.thecvf.com' in target:label='CVF Open Access: OSNet (ICCV 2019)'
 if len(label)>65:label={'12':'PyTorch numerical-accuracy documentation'}.get(reference[1:3],label)
 link(x,label,target,8.5)
column(1)  # Balance the final reference columns before the document ends.
name='20233523_YaminMyatAung_CV_Final_Report_TEMPLATE'
D.save(HERE/(name+'.docx'))
(HERE/'TEMPLATE_ADAPTATION_NOTES.md').write_text('''# Course-template adaptation

The supplied HWP was opened in the installed Hancom HWP Viewer and exported locally as a readable PDF. The example PDF was read in full. The automatic LibreOffice HWP import did not preserve this binary file, so its malformed conversion was not used.

Applied: A4; 20 mm margins; Korean/English title and author blocks; Korean summary, English abstract and keywords; two-column article body; Roman main sections; numbered equations; table/figure captions; numbered in-text citations; appendix with published GitHub URL.

Wide technical figures and tables span both columns to keep labels legible. Font families use installed Hancom HCR Batang/HCR Dotum with Times New Roman for Latin, rather than claiming that the template's specified legacy Human/HY font families are identical. Sizes follow its guide (17/15-point titles, 10-point body and references, 9.2-point summaries, 11-point headings, 9-point captions). No template sample claims or experimental values were copied into the research report.

The verified research content and unfavorable results are preserved. The English abstract is newly translated from the project's findings. This is an editable Word adaptation and PDF export, not a native edited HWP file.
''')
print(HERE/(name+'.docx'));print('Sections',len(D.sections),'tables',len(D.tables),'figures',len(D.inline_shapes),'equations',eq_n)

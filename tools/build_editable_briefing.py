"""Build an editable PowerPoint with native text and vector shapes (stdlib only).

Figures reproduce the 17 November report, not a newly trained model.
"""
from pathlib import Path
from xml.sax.saxutils import escape
from zipfile import ZipFile, ZIP_DEFLATED
import argparse

P='http://schemas.openxmlformats.org/presentationml/2006/main'
A='http://schemas.openxmlformats.org/drawingml/2006/main'
R='http://schemas.openxmlformats.org/officeDocument/2006/relationships'
NAVY='183247'; TEAL='008C8C'; GRAY='728595'; BG='F5F8FA'; ORANGE='CF7138'
EMU=914400

class Slide:
    def __init__(self,title,subtitle,page,source):
        self.shapes=[]
        self.text(.6,.27,14,.3,'CREDITLENS / SUPERVISOR BRIEFING',12,TEAL,True)
        self.text(.6,.9,14.8,.6,title,27,NAVY,True)
        self.text(.6,1.58,14.8,.5,subtitle,13,GRAY)
        self.text(.6,8.55,14.5,.25,source,9,GRAY)
        self.text(15,8.5,.5,.3,f'{page:02d}',12,TEAL)
    def shape(self,x,y,w,h,text='',size=16,color=NAVY,bold=False,fill=None,geom='rect'):
        i=len(self.shapes)+2
        paragraphs=''.join(f'<a:p><a:pPr/><a:r><a:rPr lang="en-US" sz="{size*100}" b="{int(bold)}"><a:solidFill><a:srgbClr val="{color}"/></a:solidFill><a:latin typeface="Aptos"/></a:rPr><a:t>{escape(line)}</a:t></a:r><a:endParaRPr lang="en-US" sz="{size*100}"/></a:p>' for line in text.split('\n'))
        paint=f'<a:solidFill><a:srgbClr val="{fill}"/></a:solidFill>' if fill else '<a:noFill/>'
        self.shapes.append(f'<p:sp><p:nvSpPr><p:cNvPr id="{i}" name="Editable shape {i}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr><p:spPr><a:xfrm><a:off x="{int(x*EMU)}" y="{int(y*EMU)}"/><a:ext cx="{int(w*EMU)}" cy="{int(h*EMU)}"/></a:xfrm><a:prstGeom prst="{geom}"><a:avLst/></a:prstGeom>{paint}<a:ln><a:noFill/></a:ln></p:spPr><p:txBody><a:bodyPr wrap="square" lIns="0" tIns="0" rIns="0" bIns="0"/><a:lstStyle/>{paragraphs}</p:txBody></p:sp>')
    def text(self,x,y,w,h,text,size=16,color=NAVY,bold=False):
        self.shape(x,y,w,h,text,size,color,bold)
    def card(self,x,y,w,h,title,body,color=TEAL):
        self.shape(x,y,w,h,fill='FFFFFF',geom='roundRect')
        self.text(x+.2,y+.18,w-.4,.4,title,18,color,True)
        self.text(x+.2,y+.75,w-.4,h-.85,body,15)
    def xml(self):
        return f'<p:sld xmlns:p="{P}" xmlns:a="{A}" xmlns:r="{R}"><p:cSld><p:bg><p:bgPr><a:solidFill><a:srgbClr val="{BG}"/></a:solidFill><a:effectLst/></p:bgPr></p:bg><p:spTree>{group()}{"".join(self.shapes)}</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sld>'

def group():
    return '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
def rels(items):
    return '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'+''.join(f'<Relationship Id="{i}" Type="{R}/{typ}" Target="{target}"/>' for i,typ,target in items)+'</Relationships>'
def build(path):
    slides=[]
    s=Slide('More denials detected, with more false alarms','10,000 training rows per fit; the same 6,780 held-out real applications.',1,'Source: CreditLens_Report.docx, 17 Nov 2026, section 3.1, p. 3. Logistic regression refit.'); slides.append(s)
    s.text(.7,2.3,3,.3,'Real training',13,NAVY,True); s.text(3.4,2.3,3,.3,'Synthetic training',13,TEAL,True)
    for i,(name,a,b) in enumerate([('Denial recall',57.3,63.3),('Denial precision',78.1,64.9),('Balanced accuracy',75.9,75.8)]):
        y=3+i*1.1; s.text(.7,y,2.5,.4,name,16)
        s.shape(3.3,y,a*.06,.28,fill=NAVY); s.text(3.35+a*.06,y,.8,.3,f'{a:.1f}%',12)
        s.shape(3.3,y+.37,b*.06,.28,fill=TEAL); s.text(3.35+b*.06,y+.37,.8,.3,f'{b:.1f}%',12)
    s.text(3.3,6.35,6,.3,'Bar lengths share a zero baseline; scale: 0–100%.',11,GRAY)
    s.card(10.3,2.6,5,1.65,'+102 denials detected','986 → 1,088 correct detections\nOut of 1,720 actual denials')
    s.card(10.3,4.65,5,1.65,'+312 false alarms','277 → 589 approvals flagged\nOut of 5,060 actual approvals',ORANGE)
    s.text(.7,7.25,14.6,.5,'Similar balanced accuracy hides a large change in review workload.',23,NAVY,True)
    s.text(.7,7.85,14.5,.35,'Discuss the acceptable recall–precision trade-off. Labels describe historical decisions, not creditworthiness.',13)

    s=Slide('Two institutional views contribute to one application','Custom conditional GAN with split learning; 10,000 generated applications in the published run.',2,'Source: CreditLens_Report.docx, sections 2.1–2.2, p. 2. Simplified training schematic.'); slides.append(s)
    s.card(.7,2.7,4,1.8,'Worker A','7 shared + 72 private fields\nLocal encoder: 64 dimensions')
    s.card(.7,5,4,1.8,'Worker B','7 shared + 19 private fields\nLocal encoder: 64 dimensions')
    s.card(6.3,3.8,3.7,2.2,'Coordinator','Scores paired embeddings\nReturns gradients\nReceives action labels')
    s.card(11.5,3.8,3.8,2.2,'Generator','Noise + action code\nShared + A + B fields\nOne synthetic application')
    s.shape(4.85,3.95,1.2,.35,fill=TEAL,geom='leftRightArrow'); s.shape(4.85,5.45,1.2,.35,fill=TEAL,geom='leftRightArrow'); s.shape(10.15,4.8,1.2,.35,fill=TEAL,geom='leftRightArrow')
    s.text(5,2.9,4.8,.4,'Embeddings / gradients',13,TEAL); s.text(10.15,3.1,4,.4,'Training signal',13,TEAL)
    s.text(.7,7.25,14.5,.45,'A simulation on one host, using aligned public HMDA records.',23,NAVY,True)
    s.text(.7,7.85,14.5,.4,'Record alignment is assumed. Interbank deployment and a formal privacy guarantee were not established.',13)

    s=Slide('Cross-party combinations and contract terms need improvement','Evaluate relationships and contract validity alongside classifier scores.',3,'Source: CreditLens_Report.docx, sections 3.3–3.4, pp. 5–6. Coverage: medians of 50 size-matched draws.'); slides.append(s)
    s.text(.7,2.3,4,.3,'Lender–tract reference mass covered',16,NAVY,True)
    s.text(.7,2.8,3,.3,'Real vs real',13,NAVY); s.text(3.8,2.8,3,.3,'Real vs synthetic',13,TEAL)
    for i,(name,a,b) in enumerate([('Originated',30,21),('Denied',18.6,13.2)]):
        y=3.5+i*1.2; s.text(.7,y,2,.4,name,16)
        s.shape(2.7,y,a*.16,.3,fill=NAVY); s.text(2.8+a*.16,y,1,.3,f'{a:g}%',12)
        s.shape(2.7,y+.4,b*.16,.3,fill=TEAL); s.text(2.8+b*.16,y+.4,1,.3,f'{b:g}%',12)
    s.text(.7,6.45,8,.5,'9.0 percentage-point gap for originations',21,NAVY,True)
    s.card(9.3,2.65,6,1.9,'Association weakens','Income ↔ property value: 0.611 → 0.333\nSpearman correlation; originated loans\nReal → synthetic')
    s.card(9.3,4.85,6,1.95,'Contract terms need repair','All 7,038 numerical synthetic origination\nterms were fractional. Real numerical\nterms were whole months.',ORANGE)
    s.text(.7,7.55,14.5,.65,'No duplicates is insufficient evidence of diversity or privacy: fractional values alone can make records unique.',17)

    s=Slide('Agree on the next experiments before adding a third party','Proposed experiments from the report; full training results for these changes are not yet available.',4,'Source: CreditLens_Report.docx, conclusion, p. 7; supporting results, pp. 3–6.'); slides.append(s)
    s.card(.7,2.6,4.6,3.5,'01  Repair loan term','Compare categorical generation\nwith the continuous decoder.\n\nShow term frequencies and\nwhole-month validity.\nCheck the spike at 360 months.')
    s.card(5.7,2.6,4.6,3.5,'02  Test one dependency','Target lender–tract coverage.\nKeep split and sample size fixed.\n\nShow the real-vs-real baseline\nand results from independently\ntrained seeds.')
    s.card(10.7,2.6,4.6,3.5,'03  Test wider scope','Then add a third private block\nand a second public cohort.\n\nShow quality by party count.\nAssess leakage separately before\nusing private applications.')
    s.text(.7,6.65,14,.35,'DECISIONS TO REQUEST',12,TEAL,True)
    s.text(.7,7.15,14.5,.45,'Which dependency matters most? What false-alarm burden is acceptable?',21,NAVY,True)
    s.text(.7,7.85,14.5,.4,'Scope: Delaware 2024; one evaluated generator run. Resampling does not measure training stability.',13,GRAY)
    types=[('/ppt/presentation.xml','application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml'),('/ppt/slideMasters/slideMaster1.xml','application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml'),('/ppt/slideLayouts/slideLayout1.xml','application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml'),('/ppt/theme/theme1.xml','application/vnd.openxmlformats-officedocument.theme+xml')]+[(f'/ppt/slides/slide{i}.xml','application/vnd.openxmlformats-officedocument.presentationml.slide+xml') for i in range(1,5)]
    path.parent.mkdir(parents=True,exist_ok=True)
    with ZipFile(path,'w',ZIP_DEFLATED) as z:
        def put(name,body): z.writestr(name,'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'+body)
        put('[Content_Types].xml','<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/>'+''.join(f'<Override PartName="{n}" ContentType="{t}"/>' for n,t in types)+'</Types>')
        put('_rels/.rels',rels([('rId1','officeDocument','ppt/presentation.xml')]))
        put('ppt/presentation.xml',f'<p:presentation xmlns:p="{P}" xmlns:a="{A}" xmlns:r="{R}"><p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId5"/></p:sldMasterIdLst><p:sldIdLst>'+''.join(f'<p:sldId id="{255+i}" r:id="rId{i}"/>' for i in range(1,5))+f'</p:sldIdLst><p:sldSz cx="{16*EMU}" cy="{9*EMU}" type="custom"/><p:notesSz cx="6858000" cy="9144000"/></p:presentation>')
        put('ppt/_rels/presentation.xml.rels',rels([(f'rId{i}','slide',f'slides/slide{i}.xml') for i in range(1,5)]+[('rId5','slideMaster','slideMasters/slideMaster1.xml')]))
        cmap='<p:clrMap accent1="accent1" accent2="accent2" accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" bg1="lt1" bg2="lt2" folHlink="folHlink" hlink="hlink" tx1="dk1" tx2="dk2"/>'
        put('ppt/slideMasters/slideMaster1.xml',f'<p:sldMaster xmlns:p="{P}" xmlns:a="{A}" xmlns:r="{R}"><p:cSld><p:spTree>{group()}</p:spTree></p:cSld>{cmap}<p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="rId1"/></p:sldLayoutIdLst><p:txStyles><p:titleStyle/><p:bodyStyle/><p:otherStyle/></p:txStyles></p:sldMaster>')
        put('ppt/slideMasters/_rels/slideMaster1.xml.rels',rels([('rId1','slideLayout','../slideLayouts/slideLayout1.xml'),('rId2','theme','../theme/theme1.xml')]))
        put('ppt/slideLayouts/slideLayout1.xml',f'<p:sldLayout xmlns:p="{P}" xmlns:a="{A}" xmlns:r="{R}" type="blank" preserve="1"><p:cSld name="Blank"><p:spTree>{group()}</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sldLayout>')
        put('ppt/slideLayouts/_rels/slideLayout1.xml.rels',rels([('rId1','slideMaster','../slideMasters/slideMaster1.xml')]))
        colors={'dk1':NAVY,'lt1':'FFFFFF','dk2':GRAY,'lt2':BG,'accent1':TEAL,'accent2':ORANGE,'accent3':NAVY,'accent4':'A6C8D5','accent5':'E7C9AF','accent6':'64748B','hlink':'008C8C','folHlink':'728595'}
        colorxml=''.join(f'<a:{k}><a:srgbClr val="{v}"/></a:{k}>' for k,v in colors.items())
        fill='<a:solidFill><a:schemeClr val="phClr"/></a:solidFill>'
        put('ppt/theme/theme1.xml',f'<a:theme xmlns:a="{A}" name="CreditLens"><a:themeElements><a:clrScheme name="CreditLens">{colorxml}</a:clrScheme><a:fontScheme name="Aptos"><a:majorFont><a:latin typeface="Aptos"/><a:ea typeface=""/><a:cs typeface=""/></a:majorFont><a:minorFont><a:latin typeface="Aptos"/><a:ea typeface=""/><a:cs typeface=""/></a:minorFont></a:fontScheme><a:fmtScheme name="CreditLens"><a:fillStyleLst>{fill*3}</a:fillStyleLst><a:lnStyleLst>'+''.join(f'<a:ln w="{w}" cap="flat" cmpd="sng" algn="ctr">{fill}<a:prstDash val="solid"/><a:miter lim="800000"/></a:ln>' for w in [6350,12700,19050])+f'</a:lnStyleLst><a:effectStyleLst>{"<a:effectStyle><a:effectLst/></a:effectStyle>"*3}</a:effectStyleLst><a:bgFillStyleLst>{fill*3}</a:bgFillStyleLst></a:fmtScheme></a:themeElements></a:theme>')
        for i,s in enumerate(slides,1):
            put(f'ppt/slides/slide{i}.xml',s.xml())
            put(f'ppt/slides/_rels/slide{i}.xml.rels',rels([('rId1','slideLayout','../slideLayouts/slideLayout1.xml')]))
    print(path.resolve())

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=Path('docs/presentations/CreditLens_Supervisor_Editable.pptx'))
    build(p.parse_args().out)

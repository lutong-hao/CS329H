"""Render the checked-in synthesis; this script never runs experiments.

Generate assets with scripts/python.sh, then render --pdf with a Python that
provides ReportLab. The desktop bundled runtime supplies ReportLab and fonts.
"""
from pathlib import Path
import argparse
import html
import json
import re

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'results/SYNTHETIC_REPORT.md'
TEMP = ROOT / 'tmp/pdfs'
FIGURES = ROOT / 'results/report_figures'
DESTINATION = ROOT / 'output/pdf/synthetic_findings_report.pdf'


def assets():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.mathtext import math_to_image
    TEMP.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    for i, equation in enumerate(re.findall(r'\$\$(.*?)\$\$', SOURCE.read_text(), re.S)):
        math_to_image('$'+equation.strip()+'$', TEMP/f'equation_{i}.png', dpi=250, format='png')
    rows = json.loads((ROOT/'results/efficiency/summary.json').read_text())['selected']
    plt.rcParams.update({'font.size':9, 'axes.spines.top':False, 'axes.spines.right':False})
    fig, axes = plt.subplots(1,2,figsize=(10.7,3.15),constrained_layout=True)
    for family, color, label in [('preference','#17877e','Preference OT + penalty'),
                                 ('euclidean','#ad7137','Euclidean OT + penalty')]:
        data = sorted([r for r in rows if r['objective']=='content' and r['family']==family
            and r['preservation_cap']==.01 and r['step']==1200],key=lambda r:r['teacher_samples'])
        axes[0].errorbar([r['teacher_samples'] for r in data],
            [r['normalized_teacher_error_mean'] for r in data],
            yerr=[r['normalized_teacher_error_std'] for r in data],color=color,marker='o',capsize=3,label=label)
        data = sorted([r for r in rows if r['objective']=='utility' and r['family']==family
            and r['preservation_cap']==.01 and r['teacher_samples']==4],key=lambda r:r['step'])
        axes[1].errorbar([r['step'] for r in data],[r['normalized_utility_error_mean'] for r in data],
            yerr=[r['normalized_utility_error_std'] for r in data],color=color,marker='o',capsize=3,label=label)
    axes[0].set(title='Content at 1,200 updates',xlabel='Teacher outputs per prompt',ylabel='Normalized content error')
    axes[0].set_xscale('log',base=4)
    axes[0].set_xticks([4,16,64,256],['4','16','64','256'])
    axes[1].set(title='Utility with four teacher outputs per prompt',xlabel='Updates per candidate',ylabel='Normalized utility error')
    axes[1].set_xticks([100,400,800,1200])
    for ax in axes:
        ax.axhline(.4,color='#777777',linestyle=':',linewidth=1)
        ax.grid(alpha=.15)
        ax.legend(fontsize=8)
    fig.savefig(FIGURES/'efficiency_summary.png',dpi=220)
    plt.close(fig)


def pdf():
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak
    from PIL import Image as PILImage

    font_dir = Path.home()/'.cache/codex-runtimes/codex-primary-runtime/dependencies/native/libreoffice-headless/libreoffice/LibreOfficeDev.app/Contents/Resources/fonts/truetype'
    for suffix, name in [('', 'Report'),('-Bold','Report-Bold'),('-Oblique','Report-Italic'),('-BoldOblique','Report-BoldItalic')]:
        pdfmetrics.registerFont(TTFont(name,str(font_dir/f'DejaVuSans{suffix}.ttf')))
    pdfmetrics.registerFontFamily('Report',normal='Report',bold='Report-Bold',italic='Report-Italic',boldItalic='Report-BoldItalic')
    ink, muted, teal = colors.HexColor('#203243'), colors.HexColor('#566573'), colors.HexColor('#17877e')
    width = A4[0]-84
    body = ParagraphStyle('Body',fontName='Report',fontSize=9.25,leading=12.35,spaceAfter=6,textColor=ink,
                          allowWidows=0,allowOrphans=0)
    styles = {
        'body':body,
        'title':ParagraphStyle('Title',parent=body,fontName='Report-Bold',fontSize=21,leading=25,spaceAfter=10),
        'h2':ParagraphStyle('H2',parent=body,fontName='Report-Bold',fontSize=14,leading=18,spaceBefore=6,spaceAfter=9,keepWithNext=True),
        'h3':ParagraphStyle('H3',parent=body,fontName='Report-Bold',fontSize=11,leading=14,spaceBefore=7,spaceAfter=6,keepWithNext=True),
        'cell':ParagraphStyle('Cell',parent=body,fontSize=8.15,leading=10.6,spaceAfter=0),
        'headcell':ParagraphStyle('Headcell',parent=body,fontName='Report-Bold',fontSize=8.15,leading=10.6,textColor=colors.white,spaceAfter=0),
        'small':ParagraphStyle('Small',parent=body,fontSize=7.6,leading=10,spaceAfter=2,textColor=muted),
        'bullet':ParagraphStyle('Bullet',parent=body,leftIndent=11,firstLineIndent=-11,spaceAfter=7),
    }
    def rich(text):
        # Source links stay clickable in the editable report; PDF retains readable labels.
        text=re.sub(r'\[([^\]]+)\]\((?:<[^>]+>|[^)]*)\)',r'\1',text)
        text=html.escape(text).replace('–','-').replace('—','-').replace('‑','-')
        text=re.sub(r'\*\*(.+?)\*\*',r'<b>\1</b>',text)
        return text
    story=[]
    lines=SOURCE.read_text().splitlines()
    i=0; equation_index=0; evidence=False
    while i<len(lines):
        line=lines[i].strip()
        if not line:
            i+=1;continue
        if line=='<!-- pagebreak -->':
            story.append(PageBreak());i+=1;continue
        if line.startswith('$$'):
            path=TEMP/f'equation_{equation_index}.png';equation_index+=1
            w,h=PILImage.open(path).size
            target_w=min(width,w*72/250)
            story.extend([Image(str(path),width=target_w,height=h*target_w/w,hAlign='LEFT'),Spacer(1,8)])
            i+=1;continue
        if line.startswith('!['):
            path=SOURCE.parent/re.search(r'\]\((.*?)\)',line).group(1)
            w,h=PILImage.open(path).size
            story.extend([Image(str(path),width=width,height=h*width/w),
                Paragraph('Three-seed means; bars show sample standard deviations. Dashed lines mark error 0.4. Both methods tune preservation on validation.',styles['small']),Spacer(1,5)])
            i+=1;continue
        if line.startswith('|'):
            data=[]
            while i<len(lines) and lines[i].strip().startswith('|'):
                row=[c.strip() for c in lines[i].strip().strip('|').split('|')]
                if not all(re.fullmatch(r'[-: ]+',c) for c in row):data.append(row)
                i+=1
            n=len(data[0]);ratios={3:[.40,.28,.32],4:[.43,.19,.19,.19],5:[.32,.17,.17,.17,.17]}[n]
            if data[0][0]=='Study':ratios=[.20,.41,.39]
            if data[0][0]=='Reward recipe':ratios=[.49,.255,.255]
            if data[0][0]=='Larger reward geometry':ratios=[.54,.23,.23]
            cells=[[Paragraph(rich(c),styles['headcell' if j==0 else 'cell']) for c in row] for j,row in enumerate(data)]
            table=Table(cells,colWidths=[width*r for r in ratios],repeatRows=1,hAlign='LEFT')
            table.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),ink),('VALIGN',(0,0),(-1,-1),'TOP'),
                ('LEFTPADDING',(0,0),(-1,-1),6),('RIGHTPADDING',(0,0),(-1,-1),6),
                ('TOPPADDING',(0,0),(-1,-1),4),('BOTTOMPADDING',(0,0),(-1,-1),4),
                ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#f1f5f6'),colors.white]),
                ('LINEBELOW',(0,-1),(-1,-1),.45,colors.HexColor('#cdd7db'))]))
            story.extend([table,Spacer(1,8)])
            continue
        if line.startswith('# '):style='title';text=line[2:]
        elif line.startswith('## '):style='h2';text=line[3:]
        elif line.startswith('### '):
            style='h3';text=line[4:];evidence=text=='Evidence and reproducibility'
        elif line.startswith('- '):style='small' if evidence else 'bullet';text=('' if evidence else '• ')+line[2:]
        elif re.match(r'\d+\. ',line):style='bullet';text=line
        else:style='small' if evidence else 'body';text=line
        story.append(Paragraph(rich(text),styles[style]));i+=1

    def page(canvas,doc):
        canvas.saveState()
        canvas.setTitle('Synthetic selective distillation findings')
        canvas.setAuthor('CS329H project')
        canvas.setStrokeColor(teal);canvas.setLineWidth(1.2);canvas.line(42,A4[1]-27,A4[0]-42,A4[1]-27)
        canvas.setFont('Report',7.4);canvas.setFillColor(muted)
        canvas.drawString(42,22,'CS329H  |  Synthetic experiments  |  15 November 2026')
        canvas.drawRightString(A4[0]-42,22,str(doc.page))
        canvas.restoreState()
    DESTINATION.parent.mkdir(parents=True,exist_ok=True)
    doc=SimpleDocTemplate(str(DESTINATION),pagesize=A4,leftMargin=42,rightMargin=42,topMargin=40,bottomMargin=36)
    doc.build(story,onFirstPage=page,onLaterPages=page)
    print(DESTINATION)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--assets',action='store_true');parser.add_argument('--pdf',action='store_true')
    args=parser.parse_args()
    if args.assets:assets()
    if args.pdf:pdf()

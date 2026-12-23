"""Word export with native cells and vector drawing objects only."""
from io import BytesIO
import re
from docx import Document
from docx.shared import Pt, Mm, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from lxml import etree as ET

def clean(s):
    return re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]', '',s)

def add_drawing(doc,figure):
    p=doc.add_paragraph()
    p.alignment=1
    v="{urn:schemas-microsoft-com:vml}"
    pict=OxmlElement("w:pict")
    group=ET.SubElement(pict,v+"group",coordsize="1000,1000",coordorigin="0,0",
                        style=f"width:{figure.w*.46:.2f}pt;height:{figure.h*.46:.2f}pt")
    for s in figure.shapes:
        if s.kind in ("line","arrow"):
            node=ET.SubElement(group,v+"line",{"from":f"{s.x},{s.y}","to":f"{s.u},{s.v}"},strokecolor=s.color)
            if s.kind=="arrow": ET.SubElement(node,v+"stroke",endarrow="block")
        else:
            node=ET.SubElement(group,v+("oval" if s.kind=="ellipse" else "rect"),
                 style=f"position:absolute;left:{s.x};top:{s.y};width:{max(1,s.u-s.x)};height:{max(1,s.v-s.y)}",
                 strokecolor=s.color,stroked="f" if s.kind=="text" else "t",filled="t" if s.fill else "f")
            if s.fill:node.set("fillcolor",s.fill)
            if s.label:
                tb=ET.SubElement(node,v+"textbox",inset="1pt,1pt,1pt,1pt")
                content=ET.SubElement(tb,qn("w:txbxContent"))
                para=ET.SubElement(content,qn("w:p"))
                run=ET.SubElement(para,qn("w:r"))
                pr=ET.SubElement(run,qn("w:rPr"))
                ET.SubElement(pr,qn("w:sz"),{qn('w:val'):'18'})
                ET.SubElement(run,qn("w:t")).text=clean(s.label)
    p.add_run()._r.append(pict)

def render_word(draft):
    doc=Document()
    sec=doc.sections[0]
    sec.page_width=Mm(210);sec.page_height=Mm(297)
    sec.left_margin=sec.right_margin=Mm(19)
    sec.top_margin=sec.bottom_margin=Mm(20)
    normal=doc.styles["Normal"]
    normal.font.name="Times New Roman";normal.font.size=Pt(12)
    normal.paragraph_format.space_after=Pt(5)
    normal.paragraph_format.line_spacing=1.1
    for obj in sorted([*draft.lines,*draft.tables,*draft.figures],key=lambda z:(z.y,z.x)):
        if hasattr(obj,"rows"):
            table=doc.add_table(rows=len(obj.rows),cols=len(obj.column_weights))
            table.style="Table Grid"
            table.autofit=False
            for j,weight in enumerate(obj.column_weights):
                table.columns[j].width=Mm(172*weight/sum(obj.column_weights))
            for i,row in enumerate(obj.rows):
                cells=table.rows[i].cells
                if i<obj.header_rows:
                    table.rows[i]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
                for j,txt in enumerate(row):
                    c=cells[j];c.width=table.columns[j].width
                    p=c.paragraphs[0];p.alignment=1
                    p.paragraph_format.space_before=Pt(5)
                    p.paragraph_format.space_after=Pt(5)
                    r=p.add_run(clean(txt));r.bold=i<obj.header_rows
                    r.font.size=Pt(11)
                    if i<obj.header_rows:
                        shade=OxmlElement("w:shd");shade.set(qn("w:fill"),"E9F2F0")
                        c._tc.get_or_add_tcPr().append(shade)
            for m in obj.merges:
                cell=table.cell(m.row,m.col).merge(table.cell(m.row+m.rowspan-1,m.col+m.colspan-1))
                # python-docx may retain empty paragraphs from covered cells.
                for paragraph in cell.paragraphs[1:]:
                    if not paragraph.text:
                        paragraph._element.getparent().remove(paragraph._element)
            doc.add_paragraph().paragraph_format.space_after=Pt(0)
        elif hasattr(obj,"shapes"):
            add_drawing(doc,obj)
        elif obj.text.strip():
            p=doc.add_paragraph()
            r=p.add_run(clean(obj.text))
            r.bold=obj.bold;r.italic=obj.italic
            r.font.color.rgb=RGBColor.from_string(obj.color[1:])
            if obj.bold and obj.size>=22:r.font.size=Pt(16)
    out=BytesIO();doc.save(out);return out.getvalue()

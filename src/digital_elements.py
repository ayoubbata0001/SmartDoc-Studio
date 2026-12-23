from .vector_art import Shape
from .table_cells import CellMerge,merge_map
"""Native table elements and independently cropped illustration elements."""
import base64
import math
from io import BytesIO
from pydantic import BaseModel, Field, model_validator
from typing import Literal
from PIL import Image
from reportlab.pdfbase import pdfmetrics
from reportlab.lib.utils import ImageReader

class Element(BaseModel):
    id: str = Field(max_length=64)
    x: float = Field(ge=0,le=8000)
    y: float = Field(ge=0,le=8000)
    w: float = Field(gt=0,le=8000)
    h: float = Field(gt=0,le=8000)
    uncertain: bool = False

class DigitalTable(Element):
    layout: Literal["grid","branches"] = "grid"
    rows: list[list[str]] = Field(min_length=1,max_length=100)
    header_rows: int = Field(default=1,ge=0,le=5)
    column_weights: list[float] = Field(min_length=1,max_length=24)
    row_weights: list[float] = Field(min_length=1,max_length=100)
    merges:list[CellMerge]=Field(default_factory=list,max_length=200)

    @model_validator(mode="after")
    def validate_table(self):
        n=len(self.column_weights)
        if len(self.row_weights)!=len(self.rows) or any(len(row)!=n for row in self.rows):
            raise ValueError("Dimensions du tableau incohérentes.")
        if n*len(self.rows)>1200 or any(len(cell)>3000 for row in self.rows for cell in row):
            raise ValueError("Tableau trop volumineux.")
        if not all(math.isfinite(v) and v>0 for v in self.column_weights+self.row_weights):
            raise ValueError("Dimensions des cellules invalides.")
        merge_map(self.rows,self.merges)
        return self

class DigitalFigure(Element):
    kind: str = Field(max_length=30)
    shapes: list[Shape] = Field(min_length=1,max_length=120)

def wrap_text(text,font,size,max_width):
    """Wrap whitespace-delimited words. Split an unbroken long token only if needed."""
    out=[]
    for paragraph in text.splitlines() or [""]:
        current=""
        for word in paragraph.split():
            if pdfmetrics.stringWidth(word,font,size)>max_width:
                if current:
                    out.append(current)
                    current=""
                chunk=""
                for char in word:
                    if chunk and pdfmetrics.stringWidth(chunk+char,font,size)>max_width:
                        out.append(chunk); chunk=""
                    chunk+=char
                current=chunk
            else:
                trial=(current+" "+word).strip()
                if current and pdfmetrics.stringWidth(trial,font,size)>max_width:
                    out.append(current); current=word
                else:
                    current=trial
        out.append(current)
    return out or [""]

def fractions(weights):
    total=sum(weights)
    return [x/total for x in weights]

def draw_table(pdf,table,ox,oy,ph,ratio,fonts):
    """Both cell borders and cell contents are real PDF drawing/text operators."""
    x=ox+table.x*ratio
    top=ph-oy-table.y*ratio
    width=table.w*ratio
    height=table.h*ratio
    widths=[width*f for f in fractions(table.column_weights)]
    heights=[height*f for f in fractions(table.row_weights)]

    if table.layout=="branches" and len(table.rows)==2:
        cx=x
        top_h=heights[0]
        lower_h=heights[1]
        pdf.setStrokeColorRGB(.20,.24,.26);pdf.setLineWidth(.8)
        for c,(upper,lower) in enumerate(zip(*table.rows)):
            cw=widths[c]
            inset=min(5.,cw*.035)
            box_w=cw-2*inset
            box_h=top_h*.82
            pdf.setFillColorRGB(1,1,1)
            pdf.rect(cx+inset,top-box_h,box_w,box_h,stroke=1,fill=1)
            line_bottom=top-top_h-lower_h*.17
            pdf.line(cx+cw/2,top-box_h,cx+cw/2,line_bottom)
            for value,yt,available_h in ((upper,top,box_h),(lower,line_bottom-2,lower_h*.78)):
                font=fonts[0];size=min(11.,available_h*.65)
                pad=min(3.,cw*.04)
                lines=wrap_text(value,font,size,max(1.,box_w-2*pad))
                while len(lines)*size*1.2>max(1.,available_h-2*pad) and size>.5:
                    size*=.84;lines=wrap_text(value,font,size,max(1.,box_w-2*pad))
                pdf.setFont(font,size);pdf.setFillColorRGB(.08,.10,.12)
                for i,line in enumerate(lines):
                    pdf.drawCentredString(cx+cw/2,yt-pad-size-i*size*1.2,line)
            cx+=cw
        return
    merges=merge_map(table.rows,table.merges)
    for ri,(row,rh) in enumerate(zip(table.rows,heights)):
        cx=x
        header=ri<table.header_rows
        font=fonts[1] if header else fonts[0]
        for ci,(cell,base_w) in enumerate(zip(row,widths)):
            cx=x+sum(widths[:ci])
            rh=heights[ri]
            cw=base_w
            m=merges.get((ri,ci))
            if m:
                if (ri,ci)!=(m.row,m.col):continue
                cw=sum(widths[ci:ci+m.colspan])
                rh=sum(heights[ri:ri+m.rowspan])
            pdf.setStrokeColorRGB(.35,.39,.42);pdf.setLineWidth(.55)
            if header:
                pdf.setFillColorRGB(.93,.95,.96)
            pdf.rect(cx,top-rh,cw,rh,stroke=1,fill=int(header))
            if cell.strip():
                pad=max(.4,min(4.,cw*.06,rh*.09))
                available_w=max(.1,cw-2*pad)
                available_h=max(.1,rh-2*pad)
                size=min(11.,available_h/1.25)
                lines=wrap_text(cell,font,size,available_w)
                # Fit revised or very dense cells without clipping or deleting their text.
                for _ in range(25):
                    if len(lines)*size*1.2<=available_h and all(pdfmetrics.stringWidth(l,font,size)<=available_w+.01 for l in lines):
                        break
                    size*=.84
                    lines=wrap_text(cell,font,size,available_w)
                pdf.setFont(font,size);pdf.setFillColorRGB(.08,.10,.12)
                for li,line in enumerate(lines):
                    pdf.drawString(cx+pad,top-pad-size-li*size*1.2,line)
            cx+=cw
        top-=heights[ri]


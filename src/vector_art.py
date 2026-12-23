from typing import Literal
from pydantic import BaseModel,Field,model_validator
from reportlab.pdfbase import pdfmetrics

class Shape(BaseModel):
    kind: Literal["rect","ellipse","line","arrow","text"]
    x:int=Field(ge=0,le=1000)
    y:int=Field(ge=0,le=1000)
    u:int=Field(ge=0,le=1000)
    v:int=Field(ge=0,le=1000)
    color:str=Field(pattern=r"^#[0-9a-fA-F]{6}$")
    label:str=Field(max_length=160)
    fill:str=Field(default="",pattern=r"^(#[0-9a-fA-F]{6})?$")
    @model_validator(mode="after")
    def bounds(self):
        if self.kind not in ("line","arrow") and (self.u<=self.x or self.v<=self.y):
            raise ValueError("Forme invalide")
        return self

class Drawing(BaseModel):
    shapes:list[Shape]=Field(max_length=120)

def paint(pdf,fig,ox,oy,ph,ratio,font):
    from math import atan2,sin,cos
    for s in fig.shapes:
        x=ox+(fig.x+s.x*fig.w/1000)*ratio
        y=ph-oy-(fig.y+s.y*fig.h/1000)*ratio
        u=ox+(fig.x+s.u*fig.w/1000)*ratio
        v=ph-oy-(fig.y+s.v*fig.h/1000)*ratio
        pdf.setStrokeColor(s.color);pdf.setFillColor(s.color);pdf.setLineWidth(1)
        if s.kind in ("line","arrow"):
            pdf.line(x,y,u,v)
            if s.kind=="arrow":
                a=atan2(y-v,x-u)
                for theta in (a-.45,a+.45):pdf.line(u,v,u+5*cos(theta),v+5*sin(theta))
            continue
        if s.fill:pdf.setFillColor(s.fill)
        if s.kind=="rect":pdf.rect(x,v,u-x,y-v,fill=int(bool(s.fill)))
        if s.kind=="ellipse":pdf.ellipse(x,v,u,y,fill=int(bool(s.fill)))
        pdf.setFillColor(s.color)
        if s.label:
            label=" ".join(s.label.split())
            size=min(11,(y-v)*.65,(u-x)*.9/max(.01,pdfmetrics.stringWidth(label,font,1)))
            pdf.setFont(font,max(.1,size));pdf.drawCentredString((x+u)/2,(y+v)/2-size*.34,label)

"""Local OCR, native PDF text/tables, and independently cropped illustrations."""
from collections import defaultdict
import csv
from io import BytesIO, StringIO
import math
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field, model_validator
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

from .scan_pro import clean_document, ocr_available
from .digital_elements import DigitalTable, DigitalFigure, draw_table
from .vector_art import paint

Family = Literal["serif", "sans", "mono"]
Paper = Literal["a4", "original"]


class TextLine(BaseModel):
    id: str = Field(max_length=64)
    text: str = Field(max_length=3000)
    x: float = Field(ge=0, le=8000)
    y: float = Field(ge=0, le=8000)
    w: float = Field(gt=0, le=8000)
    h: float = Field(gt=0, le=8000)
    baseline: float = Field(ge=0, le=8000)
    size: float = Field(gt=0, le=8000)
    confidence: float = Field(ge=0, le=100)
    family: Family = "serif"
    bold: bool = False
    italic: bool = False
    color: str = Field(default="#000000", pattern=r"^#[0-9A-Fa-f]{6}$")
    edited: bool = False


class Rule(BaseModel):
    x1: float = Field(ge=0, le=8000)
    y1: float = Field(ge=0, le=8000)
    x2: float = Field(ge=0, le=8000)
    y2: float = Field(ge=0, le=8000)
    color: str = Field(default="#000000", pattern=r"^#[0-9A-Fa-f]{6}$")


class DigitalDraft(BaseModel):
    width: int = Field(ge=16, le=8000)
    height: int = Field(ge=16, le=8000)
    lines: list[TextLine] = Field(max_length=1500)
    tables: list[DigitalTable] = Field(default_factory=list,max_length=30)
    figures: list[DigitalFigure] = Field(default_factory=list,max_length=24)
    rules: list[Rule] = Field(default_factory=list, max_length=120)
    language: str = Field(default="eng", max_length=30)
    warnings: list[str] = Field(default_factory=list, max_length=10)
    paper: Paper = "a4"
    include_rules: bool = True
    engine: Literal["tesseract", "vision", "local_vision"] = "tesseract"
    source: Literal["original", "rectified"] = "rectified"
    review_required: bool = False
    reviewed: bool = False

    @model_validator(mode="after")
    def validate_bounds(self):
        if not self.lines and not self.tables and not self.figures:
            raise ValueError("Document vide.")
        for element in self.tables+self.figures:
            if element.x+element.w>self.width+1 or element.y+element.h>self.height+1:
                raise ValueError("Élément en dehors du document.")
        if sum(len(f.shapes) for f in self.figures)>500:
            raise ValueError("Illustrations trop volumineuses.")
        for ln in self.lines:
            if ln.x + ln.w > self.width + 1 or ln.y + ln.h > self.height + 1 or ln.baseline > self.height + 1:
                raise ValueError("Ligne en dehors du document.")
            if not all(math.isfinite(v) for v in (ln.x, ln.y, ln.w, ln.h, ln.baseline, ln.size)):
                raise ValueError("Coordonnées invalides.")
        for r in self.rules:
            if max(r.x1, r.x2) > self.width or max(r.y1, r.y2) > self.height:
                raise ValueError("Trait en dehors du document.")
        return self


def installed_languages():
    if not ocr_available():
        return []
    try:
        lines = subprocess.run(["tesseract", "--list-langs"], capture_output=True,
                               text=True, timeout=10, check=True).stdout.splitlines()
        return [lang for lang in ("eng", "fra") if lang in lines]
    except (OSError, subprocess.SubprocessError):
        return []


def _language(requested):
    langs = installed_languages()
    if not langs:
        raise ValueError("Tesseract et un modèle anglais ou français sont requis.")
    if requested == "auto":
        return "+".join(langs)
    if requested not in ("eng", "fra"):
        raise ValueError("Langue OCR non prise en charge.")
    if requested not in langs:
        raise ValueError("Modèle de langue OCR absent. Installez tesseract-lang ou choisissez une autre langue.")
    return requested


def _ocr(path, language, psm):
    out = subprocess.run(["tesseract", str(path), "stdout", "-l", language, "--psm", str(psm),
                          "--dpi", "300", "tsv"], capture_output=True, text=True,
                         timeout=60, check=True).stdout
    groups = defaultdict(list)
    for r in csv.DictReader(StringIO(out), delimiter="\t", quoting=csv.QUOTE_NONE):
        try:
            word = (r.get("text") or "").strip()
            confidence = float(r["conf"])
            if not word or confidence < 0:
                continue
            x, y, w, h = (int(r[k]) for k in ("left","top","width","height"))
            if min(w,h) <= 0: continue
            key = tuple(r[k] for k in ("block_num","par_num","line_num"))
            groups[key].append(dict(text=word,confidence=confidence,x=x,y=y,w=w,h=h))
        except (ValueError, KeyError, TypeError):
            continue
    return list(groups.values())


def _score(groups):
    # Coverage weighted by character confidence, not a claim of literal accuracy.
    return sum(len(w["text"]) * max(0, w["confidence"]-45)
               for line in groups for w in line if any(c.isalnum() for c in w["text"]))


def _box(words):
    x=min(w["x"] for w in words); y=min(w["y"] for w in words)
    right=max(w["x"]+w["w"] for w in words); bottom=max(w["y"]+w["h"] for w in words)
    return x,y,right-x,bottom-y


def _overlap(a,b):
    x,y,w,h=a; X,Y,W,H=b
    intersection=max(0,min(x+w,X+W)-max(x,X))*max(0,min(y+h,Y+H)-max(y,Y))
    return intersection/max(1,min(w*h,W*H))


def _segments(words):
    words=sorted(words,key=lambda w:w["x"])
    if len(words)<2: return [words]
    heights=np.median([w["h"] for w in words])
    gaps=[b["x"]-(a["x"]+a["w"]) for a,b in zip(words,words[1:])]
    small=[g for g in gaps if 0<g<heights]
    typical=float(np.median(small)) if small else float(heights)*.3
    threshold=max(float(heights)*1.05, typical*3.2)
    parts=[[words[0]]]
    for gap,w in zip(gaps,words[1:]):
        if gap>threshold: parts.append([])
        parts[-1].append(w)
    return parts


def _ink_color(image, box):
    x,y,w,h=map(int,box)
    patch=image[max(y,0):y+h,max(x,0):x+w]
    if not patch.size: return "#000000"
    rgb=patch.reshape(-1,3)[:,::-1].astype(float)
    light=rgb.mean(axis=1)
    dark=rgb[light<=np.percentile(light,22)]
    if not len(dark): return "#000000"
    color=np.median(dark,axis=0)
    # Black when source is effectively neutral; preserve colored text approximately.
    if color.max()-color.min()<30 or color.mean()<25: return "#000000"
    color=np.clip(color*min(1., 145/max(1,color.mean())),0,255).astype(int)
    return "#"+"".join(f"{v:02x}" for v in color)


def _rules(image, gray, groups):
    h,w=gray.shape
    bw=cv2.threshold(gray,0,255,cv2.THRESH_BINARY_INV|cv2.THRESH_OTSU)[1]
    # Remove recognized text from candidate rule map.
    for line in groups:
        for word in line:
            x,y,ww,hh=word["x"],word["y"],word["w"],word["h"]
            bw[max(0,y-2):min(h,y+hh+2),max(0,x-2):min(w,x+ww+2)]=0
    rules=[]
    for horizontal in (True,False):
        length=max(20,round((w if horizontal else h)*.16))
        kernel=cv2.getStructuringElement(cv2.MORPH_RECT,(length,1) if horizontal else (1,length))
        mask=cv2.morphologyEx(bw,cv2.MORPH_OPEN,kernel)
        n,_,stats,_=cv2.connectedComponentsWithStats(mask)
        for x,y,ww,hh,area in stats[1:]:
            if x<.012*w or y<.012*h or x+ww>.988*w or y+hh>.988*h: continue
            if horizontal and ww>=length and hh<=max(8,h*.004):
                rules.append(Rule(x1=x,y1=y+hh/2,x2=x+ww,y2=y+hh/2,color=_ink_color(image,(x,y,ww,hh))))
            elif not horizontal and hh>=length and ww<=max(8,w*.004):
                rules.append(Rule(x1=x+ww/2,y1=y,x2=x+ww/2,y2=y+hh,color=_ink_color(image,(x,y,ww,hh))))
    return rules[:120]


def recognize(image, language="auto", segmentation="auto"):
    if segmentation not in ("auto","block","page"):
        raise ValueError("Segmentation invalide.")
    lang=_language(language)
    h,w=image.shape[:2]
    # OCR at useful resolution, bounded to keep local computation manageable.
    scale=min(2., 2600/max(h,w))
    image=cv2.resize(image,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC if scale>1 else cv2.INTER_AREA)
    gray=clean_document(image,"clean")
    h,w=gray.shape
    with tempfile.TemporaryDirectory(prefix="smartdoc-digital-") as d:
        path=Path(d)/"ocr.png"
        if not cv2.imwrite(str(path),gray):
            raise RuntimeError("Impossible de préparer l'image OCR.")
        modes=[3,6] if segmentation=="auto" else [6 if segmentation=="block" else 3]
        candidates=[_ocr(path,lang,p) for p in modes]
    groups=max(candidates,key=_score)
    # Supplement an unrecognized region only with non-overlapping, plausible OCR.
    for candidate in candidates:
        if candidate is groups: continue
        for words in candidate:
            if sum(len(a["text"]) for a in words if a["confidence"]>=70)<4: continue
            if all(_overlap(_box(words),_box(existing))<.18 for existing in groups):
                groups.append(words)
    if not groups: raise ValueError("Aucun texte reconnu. Vérifiez la netteté et l'orientation du document.")
    all_words=[a for line in groups for a in line]
    median_h=max(1,float(np.median([a["h"] for a in all_words if a["h"]>0])))
    # Compare observed word widths with each embedded font's metrics.
    # This separates prose from truly monospaced receipts much better than word length.
    sample=[a for a in all_words if len(a["text"])>=2 and a["text"].isalnum()
            and a["confidence"]>=70 and .65*median_h<a["h"]<1.5*median_h]
    family="serif"
    if len(sample)>=10:
        scores={}
        for fam in ("serif","sans","mono"):
            font=_font(TextLine(id="sample",text="x",x=0,y=0,w=1,h=1,baseline=1,size=1,confidence=100,family=fam))
            ratios=np.array([a["w"]/max(.01,pdfmetrics.stringWidth(a["text"],font,1)) for a in sample])
            scores[fam]=float(np.median(np.abs(ratios/max(.01,np.median(ratios))-1)))
        family=min(scores,key=scores.get)
    lines=[]
    for words in groups:
        # Each segment has its original horizontal position, including numeric columns.
        line_h=max(1,float(np.median([a["h"] for a in words])))
        baseline=float(np.median([a["y"]+a["h"] for a in words]))
        for part in _segments(words):
            x,y,ww,hh=_box(part)
            if x<0 or y<0 or x+ww>w or y+hh>h: continue
            text=" ".join(a["text"] for a in part)
            conf=float(np.average([a["confidence"] for a in part],weights=[max(1,len(a["text"])) for a in part]))
            # Mark a line for review if any word is uncertain, rather than hiding it.
            confidence=min(conf,float(min(a["confidence"] for a in part)))
            local_h=max(1,float(np.median([a["h"] for a in part])))
            size=(local_h if local_h>1.6*line_h else line_h)*1.31
            bold=local_h>1.42*median_h and len(text)<100
            lines.append(TextLine(id=f"l{len(lines)+1}",text=text,x=x,y=y,w=ww,h=hh,
                baseline=min(h,max(y,baseline)),size=size,confidence=round(confidence,1),
                family=("serif" if bold and family=="mono" else family),bold=bool(bold),color=_ink_color(image,(x,y,ww,hh))))
    if not lines: raise ValueError("Aucune ligne exploitable.")
    lines.sort(key=lambda l:(round(l.baseline/max(1,median_h*.65)),l.x))
    # Prevent stacked headings from touching when OCR boxes overlap.
    for l in lines:
        preceding=[a for a in lines if a.baseline<l.baseline-max(3,median_h*.35)
                   and min(a.x+a.w,l.x+l.w)-max(a.x,l.x)>.25*min(a.w,l.w)]
        if preceding:
            delta=l.baseline-max(a.baseline for a in preceding)
            l.size=min(l.size,max(2.,delta*.86/.78))
    if family!="mono":
        for l in lines:
            peers=[a for a in lines if abs(a.baseline-l.baseline)<median_h*.45]
            above=[a.baseline for a in lines if a.baseline<l.baseline-median_h*.45]
            below=[a.baseline for a in lines if a.baseline>l.baseline+median_h*.45]
            if above and below and sum(len(a.text) for a in peers)<60 and not " ".join(a.text for a in peers).rstrip().endswith((".", ",", ";")) and l.baseline-max(above)>1.7*median_h and min(below)-l.baseline>1.7*median_h:
                l.bold=True
    warnings=["Le texte provient de l’OCR : vérifiez les mots, nombres et formules.",
              "Les illustrations, signatures, logos graphiques et équations complexes ne sont pas reconstruits fidèlement."]
    return DigitalDraft(width=w,height=h,lines=lines,rules=_rules(image,gray,groups),language=lang,warnings=warnings)


def _font(line):
    base={"serif":"DejaVuSerif","sans":"DejaVuSans","mono":"DejaVuSansMono"}[line.family]
    italic="Italic" if line.family=="serif" else "Oblique"
    suffix=("-Bold"+italic if line.bold and line.italic else "-Bold" if line.bold else "-"+italic if line.italic else "")
    name=base+suffix
    if name not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont(name,str(Path(__file__).parent/"fonts"/(name+".ttf"))))
    return name


def _text_color(hexcolor):
    return tuple(int(hexcolor[i:i+2],16)/255 for i in (1,3,5))


def render_pdf(draft: DigitalDraft):
    if draft.paper=="original":
        scale=595/max(1,min(draft.width,draft.height))
        pw,ph=draft.width*scale,draft.height*scale
        if max(pw,ph)>1600:
            f=1600/max(pw,ph); pw*=f; ph*=f
        margin=0
    else:
        pw,ph=A4 if draft.width<=draft.height else A4[::-1]
        margin=12
    ratio=min((pw-2*margin)/draft.width,(ph-2*margin)/draft.height)
    ox=(pw-draft.width*ratio)/2; oy=(ph-draft.height*ratio)/2
    output=BytesIO()
    pdf=canvas.Canvas(output,pagesize=(pw,ph),pageCompression=1)
    pdf.setTitle("SmartDoc — Document numérique reconstruit")
    pdf.setAuthor("SmartDoc Studio")
    if draft.include_rules:
        for rule in draft.rules:
            pdf.setStrokeColorRGB(*_text_color(rule.color));pdf.setLineWidth(.55)
            pdf.line(ox+rule.x1*ratio,ph-oy-rule.y1*ratio,ox+rule.x2*ratio,ph-oy-rule.y2*ratio)
    elements=list(draft.lines)+list(draft.tables)+list(draft.figures)
    if draft.tables or draft.figures:
        elements.sort(key=lambda el:(el.y,el.x))
    for line in elements:
        if isinstance(line,DigitalFigure):
            paint(pdf,line,ox,oy,ph,ratio,_font(TextLine(id="f",text="x",x=0,y=0,w=1,h=1,baseline=1,size=1,confidence=75,family="sans")))
            continue
        if isinstance(line,DigitalTable):
            regular=TextLine(id="font",text="x",x=0,y=0,w=1,h=1,baseline=1,size=1,confidence=75,family="sans")
            fonts=(_font(regular),_font(regular.model_copy(update={"bold":True})))
            draw_table(pdf,line,ox,oy,ph,ratio,fonts)
            continue
        text=" ".join(line.text.split())
        if not text: continue
        font=_font(line)
        # Embedded TrueType characters, visible at any zoom. No raster image draw.
        fontsize=max(2.,line.size*ratio)
        target=line.w*ratio
        natural=pdfmetrics.stringWidth(text,font,fontsize)
        if natural<=0: continue
        # Fit to each original text span; vertical size stays coherent across rows.
        hs=100*target/natural
        if line.edited:
            hs=min(115,hs)
        if hs<65:
            fontsize*=hs/65; hs=65
        hs=min(hs,150)
        x=ox+line.x*ratio
        y=ph-oy-line.baseline*ratio
        pdf.setFillColorRGB(*_text_color(line.color))
        obj=pdf.beginText(x,y);obj.setFont(font,fontsize);obj.setHorizScale(hs)
        obj.textLine(text)
        pdf.drawText(obj)
    pdf.showPage();pdf.save()
    return output.getvalue()

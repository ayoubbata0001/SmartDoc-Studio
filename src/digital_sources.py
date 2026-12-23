"""Prepare OCR inputs without blindly trusting the detected quadrilateral."""
import cv2
import numpy as np

from .digital import DigitalDraft, TextLine, recognize, _font
from reportlab.pdfbase import pdfmetrics
from .scan_pro import warp_document, rotate
from .vision_ocr import transcribe
from .local_vision import transcribe as transcribe_local
from .structured_layout import structured_draft
from .layout_recognition import structured_recognize, fast_structured_recognize

def trim_black_border(image):
    # Remove only near-black exterior screenshot margins; don't remove ink or paper.
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    nonblack=gray>24
    rows=np.flatnonzero(nonblack.mean(axis=1)>.15)
    cols=np.flatnonzero(nonblack.mean(axis=0)>.15)
    if not len(rows) or not len(cols): return image
    x0,x1=int(cols[0]),int(cols[-1])+1
    y0,y1=int(rows[0]),int(rows[-1])+1
    if (x1-x0)*(y1-y0)<.20*gray.size: return image
    return image[y0:y1,x0:x1].copy()

def draft_score(draft):
    return sum(len(l.text.strip())*max(0., l.confidence-35) for l in draft.lines)

def local_recognize(image, points, angle, language, segmentation, source):
    choices=[]
    if source in ("auto","original"):
        choices.append(("original",trim_black_border(image)))
    if source in ("auto","rectified") and points is not None:
        rect,_=warp_document(image,points)
        choices.append(("rectified",rotate(rect,angle)))
    candidates=[]
    for kind,picture in choices:
        try:
            draft=recognize(picture,language,segmentation)
            candidates.append((kind,draft))
        except ValueError:
            continue
    if not candidates: raise ValueError("Aucun texte fiable. Essayez l’image complète ou le mode Vision IA.")
    # Prefer full-page reading when the detected contour has lost a substantial amount of text.
    chosen=max(candidates,key=lambda item:draft_score(item[1]))
    if len(candidates)==2:
        original,rectified=candidates
        if draft_score(rectified[1]) >= .92*draft_score(original[1]):
            chosen=rectified
    kind,draft=chosen
    draft.source=kind
    n=sum(len(l.text) for l in draft.lines)
    confident=sum(len(l.text) for l in draft.lines if l.confidence>=75)
    draft.review_required=confident/max(n,1)<.65
    if draft.review_required:
        draft.warnings.insert(0,"Reconnaissance locale peu fiable : ne pas utiliser sans relecture. Essayez Vision IA (manuscrits) ou changez la source.")
    if kind=="original":
        draft.warnings.append("Lecture de l’image entière, sans recadrage de perspective.")
    return draft

COLORS={"black":"#191919","blue":"#244676","red":"#942C34","green":"#246D49","gray":"#555555"}

def vision_draft(result, width, height, source, engine="vision"):
    # Boxes are approximate and we constrain them to the page. Avoid a large or
    # overlapping line causing giant glyphs in the final native PDF.
    records=[]
    for l in result.lines:
        if not l.text.strip(): continue
        if not all(np.isfinite(v) for v in (l.x,l.y,l.width,l.height)):
            raise ValueError("Coordonnées IA invalides.")
        x=np.clip(l.x,0,998)*width/1000
        y=np.clip(l.y,0,998)*height/1000
        w=np.clip(l.width,2,1000-l.x if 0<=l.x<=998 else 1000)*width/1000
        h=np.clip(l.height,2,1000-l.y if 0<=l.y<=998 else 1000)*height/1000
        w=min(w,width-x);h=min(h,height-y)
        if w<1 or h<1: continue
        uncertain=l.uncertain or "[illisible]" in l.text.lower() or not result.complete
        records.append((l,float(x),float(y),float(w),float(h),uncertain))
    if not records: raise ValueError("Aucun texte exploitable dans la transcription IA.")
    median=float(np.median([r[4] for r in records if r[0].role in ("body","row")] or [r[4] for r in records]))
    lines=[]
    for i,(l,x,y,w,h,uncertain) in enumerate(records):
        size=min(h*1.20, median*(2.4 if l.role=="title" else 1.7 if l.role=="heading" else 1.30))
        baseline=y+h*.84
        # Enforce size cap from preceding lines where their horizontal spans overlap.
        preceding=[a for a in lines if a.baseline<baseline-median*.40 and min(a.x+a.w,x+w)>max(a.x,x)]
        if preceding: size=min(size,max(2.,(baseline-max(a.baseline for a in preceding))*.92))
        lines.append(TextLine(id=f"l{i+1}",text=l.text[:3000],x=x,y=y,w=w,h=h,
                              baseline=baseline,size=max(1,size),confidence=0 if uncertain else 75,
                              family=l.family,bold=l.bold or l.role in ("title","heading"),italic=l.italic,
                              color=COLORS[l.color],edited=False))
    notes=["Vision IA : relisez chaque ligne ; aucun score de confiance statistique n’est disponible.",
           "Positions et typographie approximatives. Les signes [illisible] doivent être vérifiés."]
    if result.limitations and result.limitations.lower() not in ("none","null"): notes.insert(0,result.limitations[:500])
    if not result.complete: notes.insert(0,"La vision IA signale une transcription incomplète.")
    return DigitalDraft(width=width,height=height,lines=lines,language=result.language[:30],
                        warnings=notes,include_rules=False,engine=engine,source=source,review_required=True)

def clean_handwritten_draft(result, source):
    """Typeset handwritten prose on a clean portrait page in transcription order.
    Do not let model-estimated bounding boxes make lines overlap.
    """
    records=[l for l in result.lines if l.text.strip()]
    if not records:
        raise ValueError("Aucun texte exploitable dans la transcription IA.")
    width,height=1000,1414
    margin=65
    weights=[1.45 if l.role=="title" else 1.23 if l.role=="heading" else 1.0 for l in records]
    unit=min(21.0,(height-2*margin)/(1.50*sum(weights)))
    lines=[]
    y=float(margin)
    for i,(l,weight) in enumerate(zip(records,weights)):
        size=unit*weight
        bold=l.bold or l.role in ("title","heading")
        line=TextLine(id=f"l{i+1}",text=l.text,x=margin,y=y,w=1,h=size*1.22,
                      baseline=y+size,size=size,confidence=0 if l.uncertain or not result.complete or "[illisible]" in l.text.lower() else 75,
                      family=l.family,bold=bold,italic=l.italic,color=COLORS[l.color])
        font=_font(line)
        natural=pdfmetrics.stringWidth(" ".join(line.text.split()),font,size)
        if natural>width-2*margin:
            line.size*=((width-2*margin)/natural)
            natural=width-2*margin
        line.w=max(1.,natural)
        lines.append(line)
        y+=1.50*size
    warnings=["Vision IA locale : relisez chaque ligne ; aucun score statistique de confiance n’est disponible.",
              "Manuscrit recomposé sur une page propre ; la position originale des lignes est approximative."]
    if not result.complete:
        warnings.insert(0,"La transcription est signalée incomplète.")
    if result.limitations and result.limitations.lower() not in ("none","null"):
        warnings.append(result.limitations[:500])
    if unit<15:
        warnings.append("Page dense : utilisez plusieurs images de zones si le texte est trop petit.")
    return DigitalDraft(width=width,height=height,lines=lines,language=result.language[:30],
                        warnings=warnings,include_rules=False,engine="local_vision",source=source,review_required=True)

def vision_recognize(image, points, angle, language, source, engine="vision", segmentation="auto"):
    if source=="rectified" and points is not None:
        rect,_=warp_document(image,points)
        picture=rotate(rect,angle)
        source="rectified"
    else:
        picture=trim_black_border(image)
        source="original"
    h,w=picture.shape[:2]
    factor=min(1.,(1800 if segmentation=='fast' else 3000)/max(h,w))
    if factor<1.: picture=cv2.resize(picture,None,fx=factor,fy=factor,interpolation=cv2.INTER_AREA)
    h,w=picture.shape[:2]
    ok,encoded=cv2.imencode(".png",picture)
    if not ok: raise ValueError("Impossible de préparer l’image.")
    data = encoded.tobytes()
    result = ((fast_structured_recognize if segmentation=='fast' else structured_recognize)(data,language) if segmentation!="text_only" else transcribe_local(data,language,structured=False)) if engine=="local_vision" else transcribe(data,language)
    if engine=="local_vision" and (getattr(result,"tables",[]) or getattr(result,"figures",[])):
        return structured_draft(result,data,source)
    if engine=="local_vision" and result.handwritten and not any(l.role=="row" for l in result.lines):
        return clean_handwritten_draft(result,source)
    return vision_draft(result,w,h,source,engine=engine)

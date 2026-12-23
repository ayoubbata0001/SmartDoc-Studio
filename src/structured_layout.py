"""Build a clean page from separate text, native table and genuine image regions."""
import base64
from io import BytesIO
from PIL import Image
from reportlab.pdfbase import pdfmetrics
from .digital import DigitalDraft, TextLine, _font
from .digital_elements import DigitalTable, DigitalFigure, wrap_text, fractions

COLORS={"black":"#191919","blue":"#244676","red":"#942C34","green":"#246D49","gray":"#555555"}

def table_geometry(table,available):
    # Preserve all detected columns; pad irregular model rows rather than discarding cells.
    n=max(map(len,table.rows))
    rows=[row+[""]*(n-len(row)) for row in table.rows]
    weights=[max(1.,min(3.5,max((len(row[c]) for row in rows),default=0)**.45)) for c in range(n)]
    widths=[available*f for f in fractions(weights)]
    font=_font(TextLine(id="font",text="x",x=0,y=0,w=1,h=1,baseline=1,size=1,confidence=75,family="sans"))
    row_heights=[]
    for row in rows:
        max_lines=max(len(wrap_text(text,font,17,max(8.,cw-14))) for text,cw in zip(row,widths))
        row_heights.append(max(34.,max_lines*21.+14.) + (30. if table.layout=="branches" else 0.))
    return rows,weights,row_heights

def structured_draft(result,image_png,source):
    with Image.open(BytesIO(image_png)) as im:
        picture=im.convert("RGB")
    # A clean continuous reading order; landscape allowed for landscape printed tables.
    width,height=(1414,1000) if not result.handwritten and picture.width>picture.height*1.18 else (1000,1414)
    margin=65
    avail=width-2*margin
    blocks=[]
    warnings=["Vérifiez le texte, les cellules et les dessins reconstruits ; la mise en page est recomposée."]
    if not result.complete:
        warnings.append("Le moteur signale une transcription incomplète.")
    if result.limitations and result.limitations.lower() not in ("none","null"):
        warnings.append(result.limitations[:500])
    for item in result.lines:
        if not item.text.strip(): continue
        font_size=28 if item.role=="title" else 23 if item.role=="heading" else 17 if item.role=="footnote" else 19
        font=_font(TextLine(id="font",text="x",x=0,y=0,w=1,h=1,baseline=1,size=1,confidence=75,family=item.family,bold=item.bold))
        for i,part in enumerate(wrap_text(item.text,font,font_size,avail)):
            blocks.append((item.y+i*.001,item.x,"line",item.model_copy(update={"text":part}),font_size*1.55+3,font_size))
    for table in result.tables:
        rows,weights,row_heights=table_geometry(table,avail)
        if any(len(row)!=len(rows[0]) for row in table.rows):
            if not any("irrégulières" in w for w in warnings):
                warnings.append("Certaines lignes du tableau étaient irrégulières ; des cellules vides ont été ajoutées. Vérifiez les colonnes.")
        blocks.append((table.y,table.x,"table",(table,rows,weights,row_heights),sum(row_heights)+18,None))
    skipped=0
    for figure in result.figures:
        if not getattr(figure,"shapes",None):
            skipped+=1
            continue
        uri=figure.shapes
        rw=figure.width
        cw=max(1,rw*picture.width)
        ch=max(1,figure.height*picture.height)
        fw=min(avail,max(avail*.09,avail*rw/1000))
        fh=fw*ch/cw
        if fh>height*.42:
            fw*=height*.42/fh
            fh=height*.42
        blocks.append((figure.y,figure.x,"figure",(figure,uri,fw,fh),fh+18,None))
    if skipped:
        warnings.append(f"{skipped} zone(s) graphique(s) non reprises : dessin vectoriel indisponible.")
    if not blocks:
        raise ValueError("Aucun texte, tableau ou illustration identifiable.")
    blocks.sort(key=lambda b:(b[0],b[1]))
    scale=min(1.,(height-2*margin)/sum(b[4] for b in blocks))
    if scale<.65:
        warnings.append("Page très dense : le texte est réduit pour tenir sur une page. Utilisez des prises séparées pour plus de lisibilité.")
    lines=[];tables=[];figures=[]
    y=float(margin)
    for _,_,kind,data,block_height,base_size in blocks:
        if kind=="line":
            l=data
            size=base_size*scale
            ln=TextLine(id=f"l{len(lines)+1}",text=l.text,x=margin,y=y,w=1,h=size*1.22,baseline=y+size,
                        size=size,confidence=0 if l.uncertain or not result.complete or "[illisible]" in l.text.lower() else 75,
                        family=l.family,bold=l.bold or l.role in ("title","heading"),italic=l.italic,color=COLORS[l.color])
            natural=pdfmetrics.stringWidth(" ".join(l.text.split()),_font(ln),size)
            if natural>avail:
                ln.size*=avail/natural
                natural=avail
            ln.w=max(1.,natural)
            lines.append(ln)
        elif kind=="table":
            table,rows,weights,rh=data
            tables.append(DigitalTable(id=f"t{len(tables)+1}",x=margin,y=y,w=avail,h=sum(rh)*scale,rows=rows,
                           header_rows=min(table.header_rows,len(rows)),merges=table.merges,column_weights=weights,row_weights=rh,layout=table.layout if len(rows)==2 else "grid",
                           uncertain=table.uncertain or not result.complete or any("[illisible]" in s.lower() for row in rows for s in row)))
        else:
            item,uri,fw,fh=data
            fw*=scale;fh*=scale
            figures.append(DigitalFigure(id=f"f{len(figures)+1}",x=(width-fw)/2,y=y,w=fw,h=fh,kind=item.kind,shapes=uri,uncertain=True))
        y+=block_height*scale
    return DigitalDraft(width=width,height=height,lines=lines,tables=tables,figures=figures,language=result.language[:30],
                        warnings=warnings[:10],include_rules=False,engine="local_vision",source=source,review_required=True)

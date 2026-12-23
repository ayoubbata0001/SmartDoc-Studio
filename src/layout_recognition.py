"""Recover structure before OCR, including targeted retries on actual boxed diagrams."""
from io import BytesIO
from PIL import Image, ImageDraw
from .geometry_regions import detect_candidates
from .local_vision import transcribe
from .structured_models import VectorRegion, StructuredVisionPage, VisionTable

def png(im):
    data=BytesIO();im.save(data,"PNG");return data.getvalue()

def bounds(b):
    return max(0,min(1000,b.x)),max(0,min(1000,b.y)),max(0,min(1000,b.x+b.width)),max(0,min(1000,b.y+b.height))

def valid(b):
    x,y,r,d=bounds(b)
    return r-x>=15 and d-y>=15 and ((r-x)*(d-y)<=850000 or isinstance(b,VisionTable))

def overlap(a,b):
    x,y,r,d=bounds(a);X,Y,R,D=bounds(b)
    return max(0,min(r,R)-max(x,X))*max(0,min(d,D)-max(y,Y))/max(1,min((r-x)*(d-y),(R-X)*(D-Y)))

def pixel_box(b,im):
    x,y,r,d=bounds(b);w,h=im.size
    return round(x*w/1000),round(y*h/1000),round(r*w/1000),round(d*h/1000)

def coordinates(b):
    x,y,r,d=bounds(b)
    return dict(x=x,y=y,width=r-x,height=d-y)

def read_grid(crop, candidate, language, reader):
    nr,nc=candidate.nrows,candidate.columns
    try:
        cells=reader(png(crop),language,grid_shape=(nr,nc)).rows
        if len(cells)==nr and all(len(r)==nc for r in cells):
            return cells
    except (ValueError,RuntimeError,AttributeError):pass
    if len(candidate.row_cuts)!=nr-1:
        return [["[illisible]"]*nc for _ in range(nr)]
    cuts=(0,*candidate.row_cuts,1)
    rows=[]
    for start in range(0,nr,4):
        end=min(nr,start+4)
        tile=crop.crop((0,round(cuts[start]*crop.height),crop.width,round(cuts[end]*crop.height)))
        try:
            batch=reader(png(tile),language,grid_shape=(end-start,nc)).rows
            if len(batch)!=end-start or any(len(r)!=nc for r in batch):raise ValueError()
        except (ValueError,RuntimeError,AttributeError):
            batch=[]
            for k in range(start,end):
                row=crop.crop((0,round(cuts[k]*crop.height),crop.width,round(cuts[k+1]*crop.height)))
                try:
                    one=reader(png(row),language,grid_shape=(1,nc)).rows
                    if len(one)!=1 or len(one[0])!=nc:raise ValueError()
                    batch.append(one[0])
                except (ValueError,RuntimeError,AttributeError):batch.append(["[illisible]"]*nc)
        rows.extend(batch)
    return rows

def structured_recognize(raw,language,*,reader=transcribe,candidate_finder=detect_candidates):
    """Independent layout pass + crop-specific recognition + masked prose OCR.
    All calls stay local. Do not let missing structure silently turn into text.
    """
    with Image.open(BytesIO(raw)) as src:
        im=src.convert("RGB")
    notes=[]
    try:
        scanned=reader(raw,language,structure_only=True)
        tables=[t for t in scanned.tables if valid(t)]
        figures=[f for f in scanned.figures if valid(f)]
        if len(tables)!=len(scanned.tables) or len(figures)!=len(scanned.figures):
            notes.append("Certaines zones détectées sont invalides ; vérifiez la source.")
    except (ValueError,RuntimeError):
        tables=[];figures=[]
        notes.append("Analyse de mise en page incomplète ; vérifiez les structures.")
    candidates=candidate_finder(im)
    full=None
    if not candidates and not tables and not figures:
        try:
            full=reader(raw,language,structured=True)
            tables=[t for t in getattr(full,"tables",[]) if valid(t)]
            figures=[f for f in getattr(full,"figures",[]) if valid(f)]
        except (ValueError,RuntimeError):pass
    verdicts={}
    def classify(region):
        box=pixel_box(region,im)
        if box not in verdicts:
            try:verdicts[box]=reader(png(im.crop(box)),language,region_check=True).kind
            except (RuntimeError,ValueError,AttributeError):verdicts[box]="uncertain"
        return verdicts[box]

    # Model-proposed tables must agree with a strong geometric detection or
    # with a separate, non-leading classification of the crop. Do not
    # retain unsupported tables from the full-page pass.
    def verified_table(t):
        if any(c.kind=="branches" and overlap(c,t)>.45 for c in candidates):
            return t.layout=="branches"
        return classify(t) in (("diagram",) if t.layout=="branches" else ("table",))
    tables=[t for t in tables if verified_table(t)]
    for candidate in candidates:
        if not 1<=candidate.columns<=24 or not 1<=candidate.nrows<=100 or candidate.columns*candidate.nrows>1200:continue
        if not valid(candidate):continue
        existing=[t for t in tables if overlap(t,candidate)>.45]
        if any((t.layout=="branches" and len(t.rows)==2 and all(len(row)==candidate.columns for row in t.rows)) if candidate.kind=="branches" else (t.layout=="grid" and (t.merges or (len(t.rows)==candidate.nrows and all(len(r)==candidate.columns for r in t.rows)))) for t in existing):
            # Geometric candidate bounds include the links and lower labels.
            for t in existing:
                if t.layout==candidate.kind:
                    for key,value in coordinates(candidate).items(): setattr(t,key,value)
            continue
        crop=im.crop(pixel_box(candidate,im))
        if candidate.kind=="grid" and classify(candidate)!="table":
            notes.append("Grille non confirmée, texte conservé.")
            continue
        try:
            local=reader(png(crop),language,structure_only=True,branch_count=candidate.columns if candidate.kind=="branches" else 0,
                         focus=("This close-up contains a row of boxed headings and their linked labels beneath. Read each complete column as a two-row branches table, preserving the language. If the pattern was mistaken, leave it empty." if candidate.kind=="branches" else "This close-up contains a ruled table. Read all individual cells in the proper rows and columns, including units and empty cells. If not a table, leave it empty."))
            best=next((t for t in local.tables if t.layout=="branches" and len(t.rows)==2 and len(t.rows[0])>=3),None)
            if best is None:
                best=next((t for t in local.tables if len(t.rows)==2 and len(t.rows[0])>=3 and len(t.rows[0])==len(t.rows[1])),None)
            if candidate.kind=="grid":
                best=next((t for t in local.tables if len(t.rows)==candidate.nrows and all(len(r)==candidate.columns for r in t.rows)),None)
            if best and candidate.kind=="branches" and any(len(row)!=candidate.columns for row in best.rows):
                best=None
            if best is not None:
                best=best.model_copy(update={**coordinates(candidate),"layout":candidate.kind,"uncertain":True,"header_rows":1 if candidate.kind=="branches" else best.header_rows})
        except (ValueError,RuntimeError):
            best=None
        if best is None and candidate.kind=="branches":
            rows=[[],[]]
            cuts=(0,*candidate.cuts,1) if len(candidate.cuts)==candidate.columns-1 else [i/candidate.columns for i in range(candidate.columns+1)]
            for start,end in zip(cuts,cuts[1:]):
                tile=crop.crop((round(start*crop.width),0,round(end*crop.width),crop.height))
                try:
                    labels=reader(png(tile),language,structure_only=True,branch_count=1,focus="Read this single box and the label below it.").tables[0].rows
                    values=[labels[0][0],labels[1][0]]
                except (IndexError,RuntimeError,ValueError):
                    values=["[illisible]","[illisible]"]
                for row,val in zip(rows,values):row.append(val.strip() or "[illisible]")
            if any(v.strip() and v!="[illisible]" for row in rows for v in row):
                best=VisionTable(**coordinates(candidate),layout="branches",rows=rows,header_rows=1,uncertain=True)
            notes.append("Encadrés relus séparément. Vérifiez chaque cellule.")
        if best is None and candidate.kind=="grid":
            cells=read_grid(crop,candidate,language,reader)
            if any(v.strip() and v!="[illisible]" for row in cells for v in row):
                best=VisionTable(**coordinates(candidate),layout="grid",rows=cells,header_rows=0,uncertain=True)
            notes.append("Grille relue par groupes de lignes. Vérifiez les cellules.")
        if best is not None and not any(v.strip() and v.strip().lower()!="[illisible]" for row in best.rows for v in row):
            best=None
            notes.append("Structure illisible : texte source conservé.")
        if best is not None and len(tables)<30:
            tables=[t for t in tables if overlap(t,candidate)<=.45]+[best]
    # Geometric illustrations require a new vector description. Never send
    # unverified model-proposed figure boxes to the prose masking step.
    vectors=[]
    for f in figures[:24]:
        if any(overlap(t,f)>.35 for t in tables):continue
        if f.kind in ("diagram","drawing","chart","logo","other"):
            try:
                art=reader(png(im.crop(pixel_box(f,im))),language,drawing=True)
                if any(s.kind!="text" for s in art.shapes) and len(art.shapes)+sum(len(v.shapes) for v in vectors)<=500:
                    vectors.append(VectorRegion(**f.model_dump(),shapes=art.shapes))
                    continue
            except (RuntimeError,ValueError,AttributeError):pass
        notes.append("Illustration non reconstruite. Vérifiez la source.")
    figures=vectors
    if not tables and not figures:
        text=reader(raw,language,structured=False,allow_empty=True,
                    focus="Read all visible text in reading order. Ignore the notebook ruling. Preserve original words without splitting them into cells.")
        if not text.lines:raise ValueError("Aucun texte ou élément numérique reconnu.")
        return StructuredVisionPage(**text.model_dump(),tables=[],figures=[]).model_copy(update={"limitations":" ".join([*dict.fromkeys(notes),text.limitations]).strip()[:500]})
    # OCR prose on the same page with layout regions removed: prevents words in
    # diagrams being repeated as a flat list. Original pixels stay available
    # for independent graphic crops.
    masked=im.copy();draw=ImageDraw.Draw(masked)
    for item in tables+figures:
        x,y,r,d=pixel_box(item,im)
        draw.rectangle((x,y,r-1,d-1),fill="white")
    try:
        prose=reader(png(masked),language,structured=False,allow_empty=True,
                     focus="Blank white areas were intentionally removed because separate tables/graphics will be composed independently. Transcribe only the visible remaining prose. Do not infer missing words or add text.")
    except (RuntimeError,ValueError):
        # Do not discard all prose because a later pass failed.
        prose=reader(raw,language,structured=False,allow_empty=True)
        def inside(line,region):
            x,y,r,d=bounds(region)
            return x<=line.x+line.width/2<=r and y<=line.y+line.height/2<=d
        prose.lines=[l for l in prose.lines if not any(inside(l,r) for r in tables+figures)]
        notes.append("Lecture de secours : vérifiez que les textes de tableaux ne sont pas répétés.")
    return StructuredVisionPage(**prose.model_dump(),tables=tables,figures=[]).model_copy(update={"figures":figures,"limitations":" ".join([*dict.fromkeys(notes),prose.limitations]).strip()[:500]})


def fast_structured_recognize(raw, language, *, reader=transcribe):
    result = reader(raw, language, structured=True)
    with Image.open(BytesIO(raw)) as src:
        im = src.convert("RGB")
    tables = [t.model_copy(update={"uncertain": True})
              for t in result.tables if valid(t)]
    figures = []
    for f in result.figures[:2]:
        if not valid(f) or f.kind == "photo":
            continue
        if any(overlap(t, f) > .35 for t in tables):
            continue
        try:
            art = reader(png(im.crop(pixel_box(f, im))),
                         language, drawing=True)
            if any(s.kind != "text" for s in art.shapes):
                figures.append(VectorRegion(
                    **f.model_dump(), shapes=art.shapes))
        except (RuntimeError, ValueError, AttributeError):
            pass
    note = "Mode rapide : vérifiez le contenu."
    if len(figures) < len(result.figures):
        note += " Certaines illustrations peuvent manquer."
    return result.model_copy(update={
        "tables": tables, "figures": figures,
        "limitations": (note + " " + result.limitations)[:500]})


# SMARTDOC EXPRESS V2
def fast_structured_recognize(raw, language, **kwargs):
    result = transcribe(raw, language, structured=True, fast=True)
    return result.model_copy(update={
        "limitations": (
            "Mode rapide : vérifiez le texte et les cellules. "
            "Les dessins complexes peuvent être absents. "
            + result.limitations
        )[:500]
    })

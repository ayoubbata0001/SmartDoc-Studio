"""Rendu de numérisation et sélection géométrique pour SmartDoc Studio.

Le pipeline de benchmark historique n'est pas modifié.
"""
from io import BytesIO
from pathlib import Path
import shutil
import subprocess
import tempfile
import cv2
import numpy as np
from PIL import Image

FINISHES = {"bw", "clean", "color", "original"}


def ordered(points):
    p = np.asarray(points, dtype=np.float32).reshape(4, 2)
    center = p.mean(axis=0)
    p = p[np.argsort(np.arctan2(p[:, 1] - center[1], p[:, 0] - center[0]))]
    return np.roll(p, -int(np.argmin(p.sum(axis=1))), axis=0)


def _masks(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Les surfaces claires et leurs inverses permettent également le papier sombre.
    for mask in (otsu, cv2.bitwise_not(otsu), *(cv2.inRange(blur, lo, 255) for lo in (120, 155, 185, 210))):
        yield cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    for lo, hi in ((25, 90), (50, 150), (80, 200)):
        edge = cv2.Canny(blur, lo, hi)
        for k in (5, 11):
            yield cv2.morphologyEx(edge, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))


def _boundary_score(lab, p):
    h, w = lab.shape[:2]
    center = p.mean(axis=0)
    d = max(3, min(h, w) * .007)
    sides = []
    for a, b in zip(p, np.roll(p, -1, axis=0)):
        length = np.linalg.norm(b-a)
        if length < 20:
            return -1.0
        n = np.array([-(b-a)[1], (b-a)[0]]) / length
        if np.dot(n, center-(a+b)/2) < 0:
            n = -n
        base = a + np.linspace(.10, .90, 40)[:, None] * (b-a)
        best = []
        for shift in (-d, 0, d):
            inner = base + n*(shift+d)
            outer = base + n*(shift-d)
            valid = ((outer[:,0]>=1)&(outer[:,0]<w-1)&(outer[:,1]>=1)&(outer[:,1]<h-1)&
                     (inner[:,0]>=1)&(inner[:,0]<w-1)&(inner[:,1]>=1)&(inner[:,1]<h-1))
            if valid.sum() < 26:
                continue
            i = lab[np.rint(inner[valid,1]).astype(int), np.rint(inner[valid,0]).astype(int)]
            o = lab[np.rint(outer[valid,1]).astype(int), np.rint(outer[valid,0]).astype(int)]
            diff = np.linalg.norm(i-o, axis=1)
            best.append(float(np.percentile(diff, 35)))
        sides.append(max(best, default=0.0))
    # Un vrai document présente généralement un changement de surface sur ses quatre bords.
    return .65 * min(sides) + .35 * float(np.mean(sides))


def find_document(image):
    h, w = image.shape[:2]
    scale = min(1., 1200 / max(h, w))
    work = cv2.resize(image, (round(w*scale), round(h*scale)), interpolation=cv2.INTER_AREA)
    sh, sw = work.shape[:2]
    lab = cv2.cvtColor(cv2.GaussianBlur(work, (3, 3), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    candidates = []
    for mask in _masks(work):
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for raw in sorted(contours, key=cv2.contourArea, reverse=True)[:20]:
            if not .035 <= cv2.contourArea(raw)/(sh*sw) <= .94:
                continue
            hull = cv2.convexHull(raw)
            perimeter = cv2.arcLength(hull, True)
            for eps in (.012, .02, .032, .045):
                q = cv2.approxPolyDP(hull, perimeter*eps, True)
                if len(q) != 4 or not cv2.isContourConvex(q):
                    continue
                p = ordered(q)
                area = cv2.contourArea(p)
                if not .035 <= area/(sh*sw) <= .94:
                    continue
                # Privilégie les quadrilatères qui épousent le contour réel.
                fit = min(1., cv2.contourArea(raw)/max(area,1))
                if fit < .62:
                    continue
                if any(np.mean(np.linalg.norm(p-other[1],axis=1)) < 3 for other in candidates):
                    continue
                score = _boundary_score(lab,p)
                candidates.append((score*(.65+.35*fit),p))
    if not candidates:
        return None, 0.
    score, p = max(candidates, key=lambda x:x[0])
    if score < 9:
        return None, float(score)
    # Utilise les dimensions réelles de l'image après arrondi.
    p *= np.array([w/sw,h/sh], dtype=np.float32)
    return p, float(score)


def warp_document(image, points):
    p = ordered(points)
    a,b,c,d = p
    width = max(2, round(max(np.linalg.norm(b-a),np.linalg.norm(c-d))))
    height = max(2, round(max(np.linalg.norm(d-a),np.linalg.norm(c-b))))
    # Limite la taille de sortie pour les grandes images.
    scale = min(1., (20_000_000/(width*height))**.5)
    width,height=max(2,round(width*scale)),max(2,round(height*scale))
    dest=np.float32([[0,0],[width-1,0],[width-1,height-1],[0,height-1]])
    matrix=cv2.getPerspectiveTransform(p,dest)
    return cv2.warpPerspective(image,matrix,(width,height),borderMode=cv2.BORDER_REPLICATE),matrix


def rotate(image, angle):
    return cv2.rotate(image, {90:cv2.ROTATE_90_CLOCKWISE,-90:cv2.ROTATE_90_COUNTERCLOCKWISE,180:cv2.ROTATE_180}[angle]) if angle else image


def _clear_edge_artifacts(image):
    """Atténue les liserés et petits résidus en bordure du rendu nettoyé."""
    h,w=image.shape[:2]
    dark=(image<160).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(dark,8)
    clean=image.copy()
    bx=max(3,round(w*.025)); by=max(3,round(h*.025))
    for n in range(1,count):
        x,y,cw,ch,area=stats[n]
        # Composants fins confinés à un bord, et atteignant presque le bord.
        vertical=(x+cw<=bx or x>=w-bx) and ch>=max(6,h*.006) and ch>=3*cw
        horizontal=(y+ch<=by or y>=h-by) and cw>=max(6,w*.006) and cw>=3*ch
        side_strip=(x+cw<=bx or x>=w-bx)
        tiny_side=side_strip and cw<=4 and area<=50
        tiny_edge=(x<=1 or x+cw>=w-1 or y<=1 or y+ch>=h-1) and area<=6
        if vertical or horizontal or tiny_side or tiny_edge:
            patch=clean[y:y+ch,x:x+cw]
            patch[labels[y:y+ch,x:x+cw]==n]=255
    return clean


def clean_document(image, finish="bw"):
    if finish == "original":
        return image.copy()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # Fermeture morphologique pour estimer l'éclairage du papier, sans les glyphes.
    short = min(gray.shape)
    k = max(9, min(151, int(short*.065)|1))
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k)))
    background = cv2.GaussianBlur(background,(0,0),max(2,k/4))
    normalized = cv2.divide(gray, np.maximum(background, 1), scale=255)
    if finish == "bw":
        block=max(15, min(101, int(short*.045)|1))
        return _clear_edge_artifacts(cv2.adaptiveThreshold(normalized,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY,block,13))
    if finish == "clean":
        return _clear_edge_artifacts(np.clip((normalized.astype(np.float32)-32)*255/223,0,255).astype(np.uint8))
    # Correction d'éclairage couleur en conservant la chromaticité.
    gain = np.clip(255./np.maximum(background.astype(np.float32),30),1.,3.)
    return np.clip(image.astype(np.float32)*gain[:,:,None],0,255).astype(np.uint8)


def ocr_available():
    return bool(shutil.which("tesseract"))


def auto_rotate(image):
    """Retourne (angle, source). En l'absence de preuve OCR, ne devine pas le haut."""
    if not ocr_available():
        return 0, "manual_required"
    gray = clean_document(image, "clean")
    scale = min(1., 1150/max(gray.shape))
    gray = cv2.resize(gray,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
    scores=[]
    with tempfile.TemporaryDirectory(prefix="smartdoc-orient-") as td:
        for angle in (0,-90,90,180):
            path=Path(td)/"orientation.png"
            cv2.imwrite(str(path),rotate(gray,angle))
            try:
                res=subprocess.run(["tesseract",str(path),"stdout","--psm","6","tsv"],capture_output=True,text=True,timeout=12,check=True)
                weight=0.; words=0
                for row in res.stdout.splitlines()[1:]:
                    cols=row.split("\t",11)
                    if len(cols)!=12: continue
                    try: conf=float(cols[10])
                    except ValueError: continue
                    token=cols[11].strip()
                    chars=sum(c.isalnum() for c in token)
                    if conf>=45 and chars>=2:
                        words+=1; weight+=chars*(conf/100)**2
                scores.append((weight, words,angle))
            except (subprocess.SubprocessError,OSError):
                continue
    scores.sort(reverse=True)
    if not scores or scores[0][1]<4 or (len(scores)>1 and scores[0][0]<1.16*scores[1][0]):
        return 0,"manual_required"
    return scores[0][2],"ocr"


def pdf_page(image, paper="a4"):
    pil=Image.fromarray(image if image.ndim==2 else cv2.cvtColor(image,cv2.COLOR_BGR2RGB)).convert("RGB")
    if paper=="original":
        return pil
    # A4 portrait, 300 dpi, marges 10 mm ; conserve le rapport largeur/hauteur.
    w,h=2480,3508
    if pil.width>pil.height:
        w,h=h,w
    margin=118
    pil.thumbnail((w-2*margin,h-2*margin),Image.Resampling.LANCZOS)
    # Mise à l’échelle de la page ; ne restaure pas les détails perdus.
    ratio=min((w-2*margin)/pil.width,(h-2*margin)/pil.height)
    if ratio>1.02:
        pil=pil.resize((round(pil.width*ratio),round(pil.height*ratio)),Image.Resampling.LANCZOS)
    page=Image.new("RGB",(w,h),"white")
    page.paste(pil,((w-pil.width)//2,(h-pil.height)//2))
    return page


def make_pdf(image, paper="a4", searchable=False):
    page=pdf_page(image,paper)
    if not searchable:
        buf=BytesIO()
        page.save(buf,format="PDF",resolution=300,quality=95,subsampling=0)
        return buf.getvalue()
    if not ocr_available():
        raise RuntimeError("Tesseract non installé. Installez-le ou désactivez le PDF avec texte.")
    with tempfile.TemporaryDirectory(prefix="smartdoc-pdf-") as td:
        p=Path(td)
        image_path=p/"page.png"
        page.save(image_path,dpi=(300,300))
        langs=subprocess.run(["tesseract","--list-langs"],capture_output=True,text=True,timeout=15,check=True).stdout.splitlines()
        language="+".join(x for x in ("eng","fra") if x in langs)
        if not language:
            raise RuntimeError("Installez les langues eng ou fra pour Tesseract.")
        subprocess.run(["tesseract",str(image_path),str(p/"result"),"-l",language,"--dpi","300","pdf"],capture_output=True,timeout=90,check=True)
        return (p/"result.pdf").read_bytes()

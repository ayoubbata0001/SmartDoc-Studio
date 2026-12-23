"""Independent candidate detection for aligned ink boxes, not notebook ruling."""
from dataclasses import dataclass
from PIL import Image, ImageFilter
import numpy as np

@dataclass
class Candidate:
    x: float
    y: float
    width: float
    height: float
    kind: str
    columns: int = 0
    nrows: int = 2
    cuts: tuple = ()
    row_cuts: tuple = ()

def runs(a):
    edges=np.flatnonzero(np.diff(np.r_[False,a,False]))
    return zip(edges[::2],edges[1::2])

def detect_boxes(image):
    g=image.convert("L");g.thumbnail((1000,1200))
    a=np.asarray(g,dtype=float)
    blur=np.asarray(g.filter(ImageFilter.GaussianBlur(5)),dtype=float)
    dark=(blur-a>32)&(a<170)
    mask=np.asarray(Image.fromarray(dark).filter(ImageFilter.MaxFilter(5)))>0
    h,w=mask.shape
    segments=[]
    for y,row in enumerate(mask):
        if not .025*h<y<.965*h: continue
        segments.extend((int(x),y,int(x2)) for x,x2 in runs(row)
                        if .075*w<=x2-x<=.91*w and .015*w<x and x2<.985*w)
    # Avoid quadratic work on very noisy/dense pages.
    if len(segments)>3500: return [],w,h,mask
    boxes=[]
    for i,(x,y,x2) in enumerate(segments):
        ww=x2-x
        for X,Y,X2 in segments[i+1:]:
            hh=Y-y
            if hh>h*.23: break
            if hh<max(9,.017*h): continue
            if abs(X-x)>max(6,ww*.11) or abs(X2-x2)>max(6,ww*.11): continue
            xx=round((x+X)/2);rr=round((x2+X2)/2);pad=max(3,int(ww*.025))
            l=mask[y:Y+1,max(xx-pad,0):xx+pad+1].any(axis=1).mean()
            r=mask[y:Y+1,max(rr-pad,0):rr+pad+1].any(axis=1).mean()
            if min(l,r)<.78: continue
            box=(xx,y,rr,Y)
            if not any(max(abs(a-b) for a,b in zip(box,other))<8 for other in boxes):
                boxes.append(box)
            if len(boxes)>300:return [],w,h,mask
    # Eliminate rectangles nested in larger boxes initially; repeated cells are
    # left to the vision inspection pass rather than guessing cell boundaries.
    def area(b):return (b[2]-b[0])*(b[3]-b[1])
    def contained(b,c):
        return c[0]-6<=b[0] and c[1]-6<=b[1] and c[2]+6>=b[2] and c[3]+6>=b[3]
    boxes=[b for b in sorted(boxes,key=area,reverse=True)
           if not any(area(c)>area(b)*1.15 and contained(b,c) for c in boxes)]
    return boxes,w,h,mask

def _detect_candidates(image):
    boxes,w,h,mask=detect_boxes(image)
    grids=detect_grids(image)
    candidates=[]
    used=set()
    # At least three separate aligned boxes. This suppresses incidental
    # rectangular letterforms and most notebook rules.
    for b in sorted(boxes,key=lambda b:(b[1],b[0])):
        if b in used or b[2]-b[0]<.10*w:continue
        bh=b[3]-b[1]
        group=sorted([a for a in boxes if a[2]-a[0]>=.10*w
                      and abs(a[1]-b[1])<=max(7,bh*.30)
                      and .6*bh<=a[3]-a[1]<=1.7*bh],key=lambda a:a[0])
        distinct=[]
        for a in group:
            if not distinct or a[0]>=distinct[-1][2]+w*.012: distinct.append(a)
        if len(distinct)<3: continue
        left=min(a[0] for a in distinct);right=max(a[2] for a in distinct)
        if right-left<.45*w:continue
        top=min(a[1] for a in distinct);bottom=max(a[3] for a in distinct)
        median=float(np.median([a[3]-a[1] for a in distinct]))
        # Include connector strokes and labels beneath the boxes.
        x0=max(0,left-.018*w);x1=min(w,right+.055*w)
        y0=max(0,top-.008*h);y1=min(h,bottom+2.45*median)
        candidates.append(Candidate(x0/w*1000,y0/h*1000,(x1-x0)/w*1000,(y1-y0)/h*1000,"branches",len(distinct),2,tuple(((a[2]+b[0])/2-x0)/(x1-x0) for a,b in zip(distinct,distinct[1:]))))
        used.update(distinct)

    # Prefer the whole connected diagram over false small grids inside boxes.
    out=[]
    for c in candidates+grids:
        if not any(max(c.x,g.x)<min(c.x+c.width,g.x+g.width) and
                   max(c.y,g.y)<min(c.y+c.height,g.y+g.height) for g in out):out.append(c)
    return out[:24]

def detect_candidates(image):
    # Screenshots often contain thick, solid black bars. Remove them for
    # geometric analysis only; map regions back into original coordinates.
    a=np.asarray(image.convert("L"))
    rows=np.flatnonzero((a>30).mean(axis=1)>.10)
    cols=np.flatnonzero((a>30).mean(axis=0)>.10)
    W,H=image.size
    if not len(rows) or not len(cols):return []
    x,y,r,b=int(cols[0]),int(rows[0]),int(cols[-1])+1,int(rows[-1])+1
    if r-x<W*.3 or b-y<H*.3:return []
    cropped=image.crop((x,y,r,b))
    candidates=_detect_candidates(cropped)
    if not any(c.kind=="branches" for c in candidates) and cropped.width>600:
        small=cropped.resize((560,round(560*cropped.height/cropped.width)))
        branches=[c for c in _detect_candidates(small) if c.kind=="branches"]
        candidates=branches+[c for c in candidates if not any(max(c.x,g.x)<min(c.x+c.width,g.x+g.width) and max(c.y,g.y)<min(c.y+c.height,g.y+g.height) for g in branches)]
    return [Candidate((x+c.x*(r-x)/1000)/W*1000,(y+c.y*(b-y)/1000)/H*1000,c.width*(r-x)/W,c.height*(b-y)/H,c.kind,c.columns,c.nrows,c.cuts,c.row_cuts) for c in candidates]

def detect_grids(image):
    """Find connected ruled tables at arbitrary positions and scales.
    Only intersecting strokes of substantial length qualify; faint notebook
    background and ordinary isolated underlines do not.
    """
    g=image.convert("L");g.thumbnail((1100,1400))
    a=np.asarray(g,dtype=float)
    # Preserve dark ruled lines while rejecting a pale page background.
    bg=np.asarray(g.filter(ImageFilter.GaussianBlur(7)),dtype=float)
    mask=np.asarray(Image.fromarray((a<140)&(bg-a>32)).filter(ImageFilter.MaxFilter(3)))>0
    h,w=mask.shape
    def segments(grid,minlen):
        result=[]
        for i,line in enumerate(grid):
            for l,r in runs(line):
                if r-l<minlen:continue
                # Consolidate adjacent pixel rows of the same printed rule.
                match=next((j for j in range(len(result)-1,max(-1,len(result)-60),-1)
                            if i-result[j][3]<=4 and abs(l-result[j][1])<=5 and abs(r-result[j][2])<=5),None)
                if match is None:result.append([i,int(l),int(r),i])
                else:result[match][3]=i
        return [(round((p+q)/2),l,r) for p,l,r,q in result]
    H=segments(mask,max(24,int(w*.07)))
    V=segments(mask.T,max(18,int(h*.025)))
    if len(H)+len(V)>1200:return []
    n=len(H);parent=list(range(n+len(V)))
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    edges=[]
    for i,(y,l,r) in enumerate(H):
        for j,(x,t,b) in enumerate(V):
            if l-5<=x<=r+5 and t-5<=y<=b+5:
                parent[root(i)]=root(n+j);edges.append((i,j))
    groups={}
    for i,j in edges:
        hs,vs=groups.setdefault(root(i),(set(),set()));hs.add(i);vs.add(j)
    out=[]
    def unique(vals):
        z=[]
        for v in sorted(vals):
            if not z or v-z[-1]>5:z.append(v)
        return z
    for hs,vs in groups.values():
        hs={i for i in hs if sum(1 for k,j in edges if k==i and j in vs)>=2}
        vs={j for j in vs if sum(1 for k,m in edges if m==j and k in hs)>=2}
        ys=unique(H[i][0] for i in hs);xs=unique(V[j][0] for j in vs)
        if len(ys)<2 or len(xs)<2 or (len(ys)==2 and len(xs)==2):continue
        x,r=xs[0],xs[-1];y,b=ys[0],ys[-1]
        if r-x<.10*w or b-y<.025*h or (r-x)*(b-y)>.83*w*h:continue
        # Require outer edges with long spans, and a sufficient number of intersections.
        if not all(any(abs(H[i][0]-p)<=5 and H[i][1]<=x+7 and H[i][2]>=r-7 for i in hs) for p in (y,b)):continue
        if not all(any(abs(V[j][0]-p)<=5 and V[j][1]<=y+7 and V[j][2]>=b-7 for j in vs) for p in (x,r)):continue
        if len(xs)>25 or len(ys)>101:continue
        x0=max(0,x-3);x1=min(w,r+4);y0=max(0,y-3);y1=min(h,b+4)
        out.append(Candidate(x0/w*1000,y0/h*1000,(x1-x0)/w*1000,(y1-y0)/h*1000,"grid",len(xs)-1,len(ys)-1,
            tuple((v-x0)/(x1-x0) for v in xs[1:-1]),tuple((v-y0)/(y1-y0) for v in ys[1:-1])))
    return sorted(out,key=lambda c:(c.y,c.x))

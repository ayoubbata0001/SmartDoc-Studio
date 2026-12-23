from pydantic import BaseModel,Field

class CellMerge(BaseModel):
    row:int=Field(ge=0,le=99)
    col:int=Field(ge=0,le=23)
    rowspan:int=Field(ge=1,le=100)
    colspan:int=Field(ge=1,le=24)

def merge_map(rows,merges):
    """Validate bounds, overlap and absence of discarded cell text."""
    result={}
    n=max(map(len,rows),default=0)
    for m in merges:
        if m.row+m.rowspan>len(rows) or m.col+m.colspan>n:raise ValueError("Fusion hors tableau.")
        for r in range(m.row,m.row+m.rowspan):
            for c in range(m.col,m.col+m.colspan):
                if (r,c) in result:raise ValueError("Fusions superposées.")
                if (r,c)!=(m.row,m.col) and c<len(rows[r]) and rows[r][c].strip():raise ValueError("Fusion masquerait du texte.")
                result[r,c]=m
    return result

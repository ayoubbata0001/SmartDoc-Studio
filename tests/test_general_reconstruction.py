from io import BytesIO
from PIL import Image,ImageDraw
from docx import Document
from pypdf import PdfReader
from zipfile import ZipFile
import unittest
from src.geometry_regions import detect_grids
from src.layout_recognition import png,structured_recognize
from src.structured_models import StructureScan,RegionVerdict,GridCells,VisionTable,VisionFigure,StructuredVisionPage
from src.structured_layout import structured_draft
from src.vector_art import Drawing
from src.word_export import render_word
from src.digital import render_pdf
from src.vision_ocr import VisionPage

def table(draw,x,y,nr,nc,w=120,h=35):
    for r in range(nr+1):draw.line((x,y+r*h,x+nc*w,y+r*h),fill="black",width=3)
    for c in range(nc+1):draw.line((x+c*w,y,x+c*w,y+nr*h),fill="black",width=3)

def page():
    return VisionPage(language="fra",handwritten=False,complete=True,limitations="",lines=[])

class GeneralTest(unittest.TestCase):
    def test_multiple_sizes(self):
        im=Image.new("RGB",(1000,1300),"white")
        draw=ImageDraw.Draw(im)
        table(draw,80,60,5,2)
        table(draw,80,400,12,5)
        table(draw,80,1000,1,3)
        table(draw,680,120,4,1)
        found={(g.nrows,g.columns) for g in detect_grids(im)}
        self.assertEqual(found,{(5,2),(12,5),(1,3),(4,1)})
    def test_rows_recognized_individually(self):
        im=Image.new("RGB",(800,1000),"white")
        table(ImageDraw.Draw(im),50,90,7,4)
        calls=[]
        def mock(raw,lang,**kw):
            if kw.get("region_check"):return RegionVerdict(kind="table")
            if kw.get("structure_only"):return StructureScan()
            if "grid_shape" in kw:
                r,c=kw["grid_shape"]
                calls.append((r,c))
                if r>4:raise RuntimeError()
                return GridCells(rows=[[f"{i}-{j}" for j in range(c)] for i in range(r)])
            return page()
        result=structured_recognize(png(im),"fra",reader=mock)
        self.assertEqual(calls,[(7,4),(4,4),(3,4)])
        self.assertEqual(len(result.tables[0].rows),7)
        draft=structured_draft(result,png(im),"original")
        word=Document(BytesIO(render_word(draft)))
        self.assertEqual((len(word.tables[0].rows),len(word.tables[0].columns)),(7,4))
    def test_borderless_table_and_vector_chart(self):
        im=Image.new("RGB",(800,1000),"white")
        t=VisionTable(x=50,y=100,width=800,height=200,rows=[["Année","Ventes"],["2025","30"],["2026","70"]],header_rows=1,uncertain=False)
        f=VisionFigure(x=100,y=500,width=700,height=300,kind="chart",uncertain=True)
        def mock(raw,lang,**kw):
            if kw.get("region_check"):return RegionVerdict(kind="table")
            if kw.get("structure_only"):return StructureScan()
            if kw.get("drawing"):
                return Drawing(shapes=[dict(kind="rect",x=100,y=100,u=300,v=900,color="#112233",label="30"),dict(kind="rect",x=500,y=100,u=700,v=900,color="#112233",label="70")])
            if kw.get("structured"):return StructuredVisionPage(**page().model_dump(),tables=[t],figures=[f])
            return page()
        result=structured_recognize(png(im),"fra",reader=mock)
        draft=structured_draft(result,png(im),"original")
        self.assertEqual(len(draft.figures),1)
        word=render_word(draft)
        with ZipFile(BytesIO(word)) as z:
            self.assertFalse(any(n.startswith("word/media/") for n in z.namelist()))
        self.assertIn("2026",PdfReader(BytesIO(render_pdf(draft))).pages[0].extract_text())
    def test_merged_cell(self):
        im=Image.new("RGB",(800,1000),"white")
        t=VisionTable(x=50,y=100,width=800,height=200,rows=[["Total",""],["A","B"]],header_rows=1,uncertain=False,merges=[dict(row=0,col=0,rowspan=1,colspan=2)])
        draft=structured_draft(StructuredVisionPage(**page().model_dump(),tables=[t]),png(im),"original")
        doc=Document(BytesIO(render_word(draft)))
        self.assertEqual(doc.tables[0].cell(0,0)._tc,doc.tables[0].cell(0,1)._tc)
        self.assertIn("Total",PdfReader(BytesIO(render_pdf(draft))).pages[0].extract_text())

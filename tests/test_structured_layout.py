import base64
from io import BytesIO
import unittest
from PIL import Image,ImageDraw
from pypdf import PdfReader
from src.structured_models import StructuredVisionPage,VisionFigure
from src.structured_layout import structured_draft
from src.digital import render_pdf,DigitalDraft
from test_structured_reader import DATA

def synthetic():
    img=Image.new("RGB",(1000,1400),"white")
    draw=ImageDraw.Draw(img)
    draw.rectangle((250,770,749,1189),fill="#229988")
    buf=BytesIO();img.save(buf,"PNG")
    return img,buf.getvalue()

class StructuredLayoutTest(unittest.TestCase):
    def test_only_table_no_image(self):
        _,raw=synthetic()
        data={**DATA,"figures":[]}
        draft=structured_draft(StructuredVisionPage.model_validate(data),raw,"original")
        page=PdfReader(BytesIO(render_pdf(draft))).pages[0]
        self.assertFalse(page.images)
        self.assertIn("12,50",page.extract_text())
    def test_nonrectangular_table_preserves_cells(self):
        _,raw=synthetic()
        data={**DATA,"figures":[],"tables":[{**DATA["tables"][0],"rows":[["A","B","C"],["X","Y"]]}]}
        draft=structured_draft(StructuredVisionPage.model_validate(data),raw,"original")
        self.assertEqual(draft.tables[0].rows,[["A","B","C"],["X","Y",""]])
        self.assertTrue(any("irrégulières" in w for w in draft.warnings))
    def test_vector_and_word(self):
        from src.structured_models import VectorRegion
        from src.word_export import render_word
        from docx import Document
        from zipfile import ZipFile
        _,raw=synthetic()
        source=StructuredVisionPage.model_validate(DATA)
        draft=structured_draft(source,raw,"original")
        self.assertFalse(draft.figures)
        source.figures=[VectorRegion(x=100,y=600,width=400,height=200,kind="diagram",uncertain=True,shapes=[dict(kind="rect",x=10,y=10,u=900,v=900,label="Projet",color="#125511")])]
        draft=structured_draft(source,raw,"original")
        page=PdfReader(BytesIO(render_pdf(draft))).pages[0]
        self.assertFalse(page.images)
        self.assertIn("Projet",page.extract_text())
        word=render_word(draft)
        self.assertEqual(len(Document(BytesIO(word)).tables),1)
        with ZipFile(BytesIO(word)) as z:
            self.assertFalse(any(i.startswith("word/media/") for i in z.namelist()))
            self.assertIn(b"Projet",z.read("word/document.xml"))

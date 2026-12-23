import unittest
from io import BytesIO
from pypdf import PdfReader
from src.vision_ocr import VisionPage
from src.digital import render_pdf
from src.digital_sources import clean_handwritten_draft, vision_draft
from test_local_vision import PAGE

class LocalLayoutTest(unittest.TestCase):
    def test_clean_page_even_if_source_positions_overlap(self):
        line=PAGE["lines"][0]
        result=VisionPage.model_validate({**PAGE,"lines":[line,{**line,"text":"Les organisations sont diverses."}]})
        draft=clean_handwritten_draft(result,"original")
        self.assertEqual(draft.engine,"local_vision")
        self.assertTrue(draft.review_required)
        self.assertGreater(draft.lines[1].y,draft.lines[0].y+draft.lines[0].h)
        page=PdfReader(BytesIO(render_pdf(draft))).pages[0]
        self.assertIn(line["text"],page.extract_text())
        self.assertIn("Les organisations sont diverses.",page.extract_text())
        self.assertFalse(page.images)

    def test_original_layout_engine(self):
        draft=vision_draft(VisionPage.model_validate(PAGE),1000,1414,"original",engine="local_vision")
        self.assertEqual(draft.engine,"local_vision")
        self.assertTrue(draft.review_required)
        self.assertFalse(PdfReader(BytesIO(render_pdf(draft))).pages[0].images)

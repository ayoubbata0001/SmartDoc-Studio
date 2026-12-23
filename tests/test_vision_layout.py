"""No paid calls: exercise layout/PDF after a simulated vision transcription."""
import unittest
from io import BytesIO

from pypdf import PdfReader
from src.vision_ocr import VisionPage
from src.digital_sources import vision_draft
from src.digital import render_pdf

class VisionLayoutTest(unittest.TestCase):
    def test_native_pdf_and_uncertainty(self):
        result=VisionPage.model_validate({"language":"fra","handwritten":True,"complete":False,
             "limitations":"Un mot peu lisible","lines":[
               {"text":"Chapitre 1 : Organisations","x":80,"y":75,"width":850,"height":38,"role":"heading","family":"sans","bold":True,"italic":False,"color":"red","uncertain":False},
               {"text":"Une organisation est un collectif humain.","x":80,"y":150,"width":850,"height":20,"role":"body","family":"sans","bold":False,"italic":False,"color":"blue","uncertain":False},
               {"text":"Donnée [illisible]","x":80,"y":200,"width":900,"height":20,"role":"body","family":"sans","bold":False,"italic":False,"color":"black","uncertain":True}]})
        draft=vision_draft(result,1500,2200,"original")
        self.assertTrue(draft.review_required)
        self.assertEqual(draft.engine,"vision")
        self.assertEqual(draft.lines[-1].confidence,0)
        page=PdfReader(BytesIO(render_pdf(draft))).pages[0]
        self.assertIn("Chapitre 1 : Organisations",page.extract_text())
        self.assertIn("[illisible]",page.extract_text())
        self.assertFalse(page.images)

if __name__=="__main__":
    unittest.main()

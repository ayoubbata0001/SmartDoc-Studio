import unittest
from PIL import Image, ImageDraw
from src.geometry_regions import detect_candidates, Candidate
from src.layout_recognition import structured_recognize,png
from src.structured_models import RegionVerdict,StructureScan,VisionTable
from src.vision_ocr import VisionPage
from test_local_vision import PAGE

class FidelityTests(unittest.TestCase):
    def test_notebook_background_and_real_table(self):
        im=Image.new("RGB",(850,1000),"#c9c8c4");d=ImageDraw.Draw(im)
        for x in range(20,850,28):d.line((x,0,x,1000),fill="#b6b5b1")
        for y in range(20,1000,14):d.line((0,y,850,y),fill="#b6b5b1")
        for y in range(80,350,35):d.text((90,y),"A paragraph over ruled paper.",fill="#333333")
        for y in [480,525,570,615]:d.line((120,y,720,y),fill="#222222",width=3)
        for x in [120,320,520,720]:d.line((x,480,x,615),fill="#222222",width=3)
        found=detect_candidates(im)
        self.assertEqual([(x.kind,x.nrows,x.columns) for x in found],[("grid",3,3)])

    def test_fake_candidate_rejected_without_cell_ocr(self):
        im=Image.new("RGB",(800,1000),"white")
        c=Candidate(30,20,900,600,"grid",5,9)
        def mock(raw,lang,**kw):
            if kw.get("region_check"):return RegionVerdict(kind="prose")
            if kw.get("structure_only"):return StructureScan()
            self.assertNotIn("grid_shape",kw)
            self.assertFalse(kw["structured"])
            return VisionPage.model_validate(PAGE)
        result=structured_recognize(png(im),"auto",reader=mock,candidate_finder=lambda _: [c])
        self.assertFalse(result.tables)
        self.assertEqual(result.lines,VisionPage.model_validate(PAGE).lines)

    def test_model_proposed_fake_table_rejected(self):
        im=Image.new("RGB",(800,1000),"white")
        table=VisionTable(x=50,y=60,width=900,height=800,layout="grid",rows=[["a","b"],["c","d"]],header_rows=0,uncertain=True)
        def mock(raw,lang,**kw):
            if kw.get("region_check"):return RegionVerdict(kind="prose")
            if kw.get("structure_only"):return StructureScan(tables=[table])
            self.assertFalse(kw["structured"])
            return VisionPage.model_validate(PAGE)
        result=structured_recognize(png(im),"auto",reader=mock,candidate_finder=lambda _: [])
        self.assertFalse(result.tables)
        self.assertEqual(result.lines,VisionPage.model_validate(PAGE).lines)

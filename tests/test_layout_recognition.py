from io import BytesIO
import unittest
from PIL import Image,ImageDraw
from pypdf import PdfReader
from src.geometry_regions import detect_candidates
from src.layout_recognition import structured_recognize, png
from src.structured_models import StructureScan, RegionVerdict, VisionTable, VisionFigure
from src.vision_ocr import VisionPage
from src.structured_layout import structured_draft
from src.digital import render_pdf
from test_local_vision import PAGE

def notebook():
    im=Image.new("RGB",(800,1000),"#f8f7f0")
    d=ImageDraw.Draw(im)
    for x in range(0,800,20):d.line((x,0,x,1000), fill="#deded9",width=1)
    for y in range(0,1000,20):d.line((0,y,800,y),fill="#deded9",width=1)
    d.text((60,70),"Before the diagram",fill="#222222")
    for x,label in [(75,"A"),(300,"B"),(525,"C")]:
        d.rectangle((x,300,x+170,350),outline="#222222",width=3)
        d.text((x+30,315),label,fill="#222222")
        d.line((x+85,350,x+85,395),fill="#222222",width=3)
        d.text((x+45,405),"Label "+label,fill="#222222")
    d.text((60,590),"After the diagram",fill="#222222")
    return im

def branch():
    return VisionTable(x=50,y=50,width=900,height=900,rows=[["A","B","C"],["Label A","Label B","Label C"]],header_rows=1,uncertain=False,layout="branches")
class LayoutRecognitionTest(unittest.TestCase):
    def test_geometry_on_notebook(self):
        found=detect_candidates(notebook())
        self.assertEqual(len(found),1)
        self.assertLess(found[0].x,100)
        self.assertLess(found[0].y,300)
        self.assertGreater(found[0].y+found[0].height,410)
        self.assertEqual(detect_candidates(Image.new("RGB",(800,1000),"white")),[])
    def test_retry_and_vector_branch(self):
        im=notebook();calls=[]
        def reader(raw,lang,**kw):
            calls.append(kw)
            if kw.get("structure_only"):
                return StructureScan(tables=[branch()] if kw.get("focus") else [],figures=[])
            self.assertFalse(kw["structured"])
            masked=Image.open(BytesIO(raw))
            self.assertEqual(masked.getpixel((75,300)),(255,255,255))
            self.assertNotEqual(masked.getpixel((20,20)),(255,255,255))
            return VisionPage.model_validate(PAGE)
        result=structured_recognize(png(im),"auto",reader=reader)
        self.assertEqual(len(calls),3);self.assertEqual(result.tables[0].layout,"branches")
        draft=structured_draft(result,png(im),"original")
        pdf=PdfReader(BytesIO(render_pdf(draft))).pages[0]
        self.assertIn("Label C",pdf.extract_text());self.assertFalse(pdf.images)
        self.assertGreaterEqual(pdf.get_contents().get_data().count(b" re"),3)
        self.assertGreaterEqual(pdf.get_contents().get_data().count(b" l S"),3)
    def test_failed_geometry_preserves_prose(self):
        im=notebook()
        def reader(raw,lang,**kw):
            if kw.get("structure_only"):return StructureScan()
            return VisionPage.model_validate(PAGE)
        result=structured_recognize(png(im),"auto",reader=reader)
        self.assertFalse(result.figures)
        self.assertFalse(result.tables)
        self.assertEqual(result.lines,VisionPage.model_validate(PAGE).lines)
        pdf=PdfReader(BytesIO(render_pdf(structured_draft(result,png(im),"original")))).pages[0]
        self.assertFalse(pdf.images)
    def test_dedicated_scan_finds_table_and_photo(self):
        im=Image.new("RGB",(800,1000),"white")
        table=VisionTable(x=100,y=200,width=800,height=200,rows=[["N","Prix"],["1","10"]],header_rows=1,uncertain=False)
        figure=VisionFigure(x=100,y=600,width=400,height=200,kind="photo",uncertain=False)
        def reader(raw,lang,**kw):
            if kw.get("region_check"):return RegionVerdict(kind="table")
            if kw.get("structure_only"):return StructureScan(tables=[table],figures=[figure])
            return VisionPage.model_validate(PAGE)
        result=structured_recognize(png(im),"fra",reader=reader)
        pdf=PdfReader(BytesIO(render_pdf(structured_draft(result,png(im),"original")))).pages[0]
        self.assertIn("Prix",pdf.extract_text());self.assertFalse(pdf.images)
    def test_simple_branch_request(self):
        import httpx,json
        from src.local_vision import transcribe,DEFAULT_MODEL
        def reply(req):
            if req.url.path=="/api/tags":return httpx.Response(200,json={"models":[{"name":DEFAULT_MODEL}]})
            body=json.loads(req.content)
            self.assertEqual(list(body["format"]["properties"]),["columns"])
            self.assertNotIn("x",body["format"]["$defs"]["BranchColumn"]["properties"])
            return httpx.Response(200,json={"done":True,"message":{"content":json.dumps({"columns":[{"heading":x,"below":"Label "+x} for x in "ABC"]})}})
        scan=transcribe(b"test",structure_only=True,branch_count=3,transport=httpx.MockTransport(reply))
        self.assertEqual(scan.tables[0].rows,[["A","B","C"],["Label A","Label B","Label C"]])
    def test_printed_grid_geometry(self):
        im=Image.new("RGB",(800,1000),"white");d=ImageDraw.Draw(im)
        for y in [300,335,370,405,440]:d.line((100,y,700,y),fill="black",width=3)
        for x in [100,300,500,700]:d.line((x,300,x,440),fill="black",width=3)
        self.assertEqual(detect_candidates(im)[0].kind,"grid")
    def test_structure_only_request(self):
        import httpx,json
        from src.local_vision import transcribe,DEFAULT_MODEL
        def reply(req):
            if req.url.path=="/api/tags":return httpx.Response(200,json={"models":[{"name":DEFAULT_MODEL}]})
            b=json.loads(req.content)
            self.assertNotIn("lines",b["format"]["properties"])
            self.assertIn("branches",b["messages"][0]["content"])
            return httpx.Response(200,json={"done":True,"message":{"content":json.dumps({"tables":[branch().model_dump()],"figures":[]})}})
        self.assertEqual(transcribe(b"test",structure_only=True,transport=httpx.MockTransport(reply)).tables[0].layout,"branches")

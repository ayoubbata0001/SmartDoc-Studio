import json
import os
import unittest
from unittest.mock import patch
import httpx
from src.local_vision import DEFAULT_MODEL,transcribe
from src.structured_models import StructuredVisionPage,structured_schema

DATA={"language":"fra","handwritten":True,"complete":True,"limitations":"","lines":[],
      "tables":[{"x":100,"y":250,"width":800,"height":200,"rows":[["Article","Prix"],["Stylo","12,50"]],"header_rows":1,"uncertain":False}],
      "figures":[{"x":250,"y":550,"width":500,"height":300,"kind":"chart","uncertain":False}]}

class StructuredReaderTest(unittest.TestCase):
    def test_schema_contains_separate_regions(self):
        schema=structured_schema()
        self.assertTrue({"lines","tables","figures"}<=set(schema["required"]))
        self.assertIn("rows",schema["$defs"]["VisionTable"]["properties"])
    def test_recognition_request_and_result(self):
        def mock(req):
            if req.url.path=="/api/tags":
                return httpx.Response(200,json={"models":[{"name":DEFAULT_MODEL}]})
            body=json.loads(req.content)
            self.assertEqual(req.url.host,"127.0.0.1")
            self.assertNotIn("Authorization",req.headers)
            self.assertIn("figures",body["format"]["properties"])
            return httpx.Response(200,json={"done":True,"done_reason":"stop","message":{"content":json.dumps(DATA)}})
        with patch.dict(os.environ,{"SMARTDOC_LOCAL_MODEL":DEFAULT_MODEL,"OPENAI_API_KEY":""}):
            page=transcribe(b"png",transport=httpx.MockTransport(mock))
        self.assertEqual(page.tables[0].rows[1],["Stylo","12,50"])
        self.assertEqual(page.figures[0].kind,"chart")
    def test_text_only_schema_still_available(self):
        def mock(req):
            if req.url.path=="/api/tags":
                return httpx.Response(200,json={"models":[{"name":DEFAULT_MODEL}]})
            body=json.loads(req.content)
            self.assertNotIn("figures",body["format"]["properties"])
            return httpx.Response(200,json={"done":True,"done_reason":"stop","message":{"content":json.dumps({"lines":[{"text":"Texte","x":20,"y":30,"width":800,"height":30,"role":"body","family":"sans","bold":False,"italic":False,"color":"black","uncertain":False}],"language":"fra","handwritten":False,"complete":True,"limitations":""})}})
        with patch.dict(os.environ,{"SMARTDOC_LOCAL_MODEL":DEFAULT_MODEL}):
            page=transcribe(b"png",transport=httpx.MockTransport(mock),structured=False)
        self.assertEqual(page.lines[0].text,"Texte")

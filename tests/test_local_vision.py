"""Offline tests: no Ollama server, credentials, or cloud requests needed."""
import base64
import json
import os
import unittest
from unittest.mock import patch
import httpx
from src.local_vision import BASE_URL, DEFAULT_MODEL, status, transcribe

PAGE = {"language":"fra","handwritten":True,"complete":True,"limitations":"",
        "lines":[{"text":"L’organisation est un collectif humain.","x":80,"y":100,
                  "width":850,"height":30,"role":"body","family":"sans",
                  "bold":False,"italic":False,"color":"blue","uncertain":False}]}

def local_tags():
    return httpx.Response(200,json={"models":[{"name":DEFAULT_MODEL}]})

class LocalVisionTest(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {"SMARTDOC_LOCAL_MODEL":DEFAULT_MODEL,"OPENAI_API_KEY":""})
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_local_transcription_without_secret(self):
        paths=[]
        def mock(request):
            self.assertEqual(str(request.url), BASE_URL+request.url.path)
            self.assertNotIn("Authorization",request.headers)
            paths.append(request.url.path)
            if request.url.path=="/api/tags":
                return local_tags()
            self.assertEqual(request.method,"POST")
            body=json.loads(request.content)
            self.assertEqual(body["model"],DEFAULT_MODEL)
            self.assertEqual(body["messages"][-1]["images"],[base64.b64encode(b"png").decode()])
            self.assertFalse(body["stream"])
            self.assertEqual(body["options"]["temperature"],0)
            self.assertIn("lines",body["format"]["properties"])
            return httpx.Response(200,json={"done":True,"done_reason":"stop","message":{"content":json.dumps(PAGE)}})
        result=transcribe(b"png","fra",transport=httpx.MockTransport(mock))
        self.assertEqual(result.lines[0].text,PAGE["lines"][0]["text"])
        self.assertEqual(paths,["/api/tags","/api/chat"])

    def test_missing_model(self):
        transport=httpx.MockTransport(lambda _:httpx.Response(200,json={"models":[]}))
        self.assertFalse(status(transport=transport)[0])
        with self.assertRaisesRegex(RuntimeError,"ollama pull"):
            transcribe(b"png",transport=transport)

    def test_remote_model_rejected(self):
        transport=httpx.MockTransport(lambda _:httpx.Response(200,json={"models":[{"name":DEFAULT_MODEL,"remote_model":"cloud"}]}))
        self.assertFalse(status(transport=transport)[0])

    def test_offline(self):
        def mock(request):
            raise httpx.ConnectError("offline",request=request)
        self.assertFalse(status(transport=httpx.MockTransport(mock))[0])

    def test_unapproved_model(self):
        with patch.dict(os.environ,{"SMARTDOC_LOCAL_MODEL":"some-model:cloud"}):
            self.assertFalse(status(transport=httpx.MockTransport(lambda _:self.fail("unexpected request")))[0])

    def test_errors_no_fake_pdf(self):
        for response,expected in [
            (httpx.Response(500,json={}),"500"),
            (httpx.Response(200,json={"done":True,"done_reason":"length"}),"interrompue"),
            (httpx.Response(200,json={"done":True,"message":{"content":"not JSON"}}),"structurée"),
        ]:
            with self.subTest(expected=expected):
                def mock(request):
                    return local_tags() if request.url.path=="/api/tags" else response
                with self.assertRaisesRegex(RuntimeError,expected):
                    transcribe(b"png",transport=httpx.MockTransport(mock))
    def test_empty_page(self):
        def mock(request):
            if request.url.path=="/api/tags":
                return local_tags()
            return httpx.Response(200,json={"done":True,"message":{"content":json.dumps({**PAGE,"lines":[]})}})
        with self.assertRaisesRegex(ValueError,"Aucun texte"):
            transcribe(b"png",transport=httpx.MockTransport(mock))

if __name__=="__main__":
    unittest.main()

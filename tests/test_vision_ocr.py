"""Offline tests of the API boundary: no API key or paid request needed."""
import json
import os
import unittest
from unittest.mock import patch
import httpx
from src.vision_ocr import transcribe, configured

class VisionRequestTest(unittest.TestCase):
    def test_requires_key(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY":""}):
            self.assertFalse(configured())
            with self.assertRaises(ValueError):
                transcribe(b"png")

    def test_structured_transcription(self):
        line={"text":"L’organisation est un collectif humain.","x":100,"y":80,
              "width":800,"height":28,"role":"body","family":"sans",
              "bold":False,"italic":False,"color":"blue","uncertain":False}
        data={"lines":[line],"language":"fra","handwritten":True,"complete":True,"limitations":""}
        def mock(req):
            self.assertEqual(str(req.url),"https://api.openai.com/v1/responses")
            body=json.loads(req.content)
            self.assertFalse(body["store"])
            self.assertEqual(body["input"][0]["content"][1]["detail"],"high")
            self.assertTrue(body["text"]["format"]["strict"])
            return httpx.Response(200,json={"status":"completed","output":[{"type":"message","content":[{"type":"output_text","text":json.dumps(data)}]}]})
        with patch.dict(os.environ,{"OPENAI_API_KEY":"test-key"}):
            result=transcribe(b"png","fra",transport=httpx.MockTransport(mock))
        self.assertEqual(result.lines[0].text,line["text"])
        self.assertTrue(result.handwritten)

    def test_incomplete_and_quota(self):
        with patch.dict(os.environ,{"OPENAI_API_KEY":"test-key"}):
            with self.assertRaisesRegex(ValueError,"incomplète"):
                transcribe(b"png",transport=httpx.MockTransport(lambda _:httpx.Response(200,json={"status":"incomplete"})))
            with self.assertRaisesRegex(RuntimeError,"429"):
                transcribe(b"png",transport=httpx.MockTransport(lambda _:httpx.Response(429,json={})))

if __name__=="__main__":
    unittest.main()

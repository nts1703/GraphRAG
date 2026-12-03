import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import ms_official as ms
import classic_api as api

class BaseTests(unittest.TestCase):
    def test_classic_methods(self):
        self.assertEqual(api.METHODS, ('naive','hyde','graphrag'))

    def test_extract_plaintext(self):
        self.assertEqual(ms.extract_text(b'Hello from PDF and DOCX import testing example', 'demo.txt'),
                         'Hello from PDF and DOCX import testing example')

    def test_dedup_documents(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            with patch.object(ms,'WORKSPACE',root), patch.object(ms,'INPUT',root/'input'), \
                 patch.object(ms,'ORIGINALS',root/'originals'), patch.object(ms,'MANIFEST',root/'documents.json'):
                raw=b'This is a valid test content about corporate board governance and compliance.'
                a=ms.add_document('one.txt',raw)
                b=ms.add_document('duplicate.txt',raw)
                self.assertEqual(a['status'],'added')
                self.assertEqual(b['status'],'duplicate')
                self.assertEqual(len(ms.load_manifest()['documents']),1)
                self.assertTrue((root/a['input']).exists())

    def test_config_patch(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            (root/'settings.yaml').write_text('''completion_models:\n  default_completion_model:\n    model_provider: openai\n    model: gpt\n    api_key: abc\nembedding_models:\n  default_embedding_model:\n    model_provider: openai\n    model: embedding\nchunking:\n  size: 1200\nvector_store:\n  type: lancedb\n''')
            with patch.object(ms,'WORKSPACE',root):
                ms.configure_from_init()
                text=(root/'settings.yaml').read_text()
                self.assertIn('model_provider: ollama',text)
                self.assertIn('size: 512',text)
                self.assertIn('overlap: 128',text)
                self.assertIn('vector_size: 1024',text)
                self.assertNotIn('api_key:',text)

    def test_cli_invocation_builds_real_command(self):
        with patch.object(ms,'graphrag_exe',return_value='graphrag.exe'),patch.object(ms.subprocess,'Popen') as process:
            ms.command_run(['query','--method','local','Hello'])
            argv=process.call_args[0][0]
            self.assertEqual(argv[0:3], ['graphrag.exe','query','--root'])
            self.assertEqual(argv[-1], 'Hello')

if __name__=='__main__': unittest.main()

class StreamingTests(unittest.TestCase):
    def test_sse_event_parsing(self):
        from unittest.mock import MagicMock
        import json as _json
        class FakeResponse:
            def __enter__(self): return self
            def __exit__(self,*x): return False
            def raise_for_status(self): return None
            def iter_lines(self,decode_unicode=True):
                yield 'event: token'
                yield 'data: {"method":"naive","delta":"Xin chào"}'
                yield ''
                yield 'event: result'
                yield 'data: {"method":"naive","answer":"Xin chào","sources":[]}'
                yield ''
        with patch.object(api.requests,'post',return_value=FakeResponse()):
            events=list(api.stream_answers('Test', ['naive']))
        self.assertEqual(events[0][0], 'token')
        self.assertEqual(events[0][1]['delta'], 'Xin chào')
        self.assertEqual(events[1][1]['answer'], 'Xin chào')

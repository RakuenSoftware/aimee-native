"""Unit tests for vLLM selection hint extraction and persona/role forwarding."""
import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from aimee_vllm.selection import extract_task_hint, select


class SelectionTests(unittest.IsolatedAsyncioTestCase):
    def test_extracts_user_multimodal_and_compacted_tool_loop_hints(self):
        self.assertEqual(
            extract_task_hint({'messages': [{'role': 'user', 'content': '  What is my codename?  '}]}),
            'What is my codename?',
        )
        self.assertEqual(
            extract_task_hint({
                'messages': [{
                    'role': 'user',
                    'content': [{'type': 'text', 'text': 'Part A'}, {'type': 'text', 'text': 'Part B'}],
                }]
            }),
            'Part A\nPart B',
        )
        self.assertEqual(
            extract_task_hint({
                'messages': [
                    {'role': 'system', 'content': 'Goal: parity'},
                    {'role': 'assistant', 'content': None},
                    {'role': 'tool', 'content': 'exit_code: 0'},
                ]
            }),
            'exit_code: 0',
        )
        self.assertEqual(extract_task_hint({'prompt': 'legacy completion prompt'}), 'legacy completion prompt')
        self.assertIsNone(extract_task_hint({'messages': []}))

    async def test_select_forwards_optional_persona_and_role_over_unix_socket(self):
        received = []
        with tempfile.TemporaryDirectory() as tmp:
            sock = Path(tmp) / 'selection.sock'

            async def handle(reader, writer):
                line = await reader.readline()
                received.append(json.loads(line))
                writer.write(json.dumps({'publication': 'pub-1', 'catalog_digest': 'dig-1'}).encode() + b'\n')
                await writer.drain()
                writer.close()
                await writer.wait_closed()

            server = await asyncio.start_unix_server(handle, path=str(sock))
            try:
                res1 = await select(str(sock), {'messages': [{'role': 'user', 'content': 'hello'}]})
                self.assertEqual(res1, {'publication': 'pub-1', 'catalog_digest': 'dig-1'})
                res2 = await select(
                    str(sock),
                    {'messages': []},
                    persona='engineer',
                    role='reviewer',
                )
                self.assertEqual(res2, {'publication': 'pub-1', 'catalog_digest': 'dig-1'})
            finally:
                server.close()
                await server.wait_closed()

        self.assertEqual(received[0], {'query': 'hello'})
        self.assertEqual(received[1], {'query': None, 'persona': 'engineer', 'role': 'reviewer'})

    async def test_admission_middleware_forwards_persona_and_role_headers_to_select(self):
        import sys
        from types import SimpleNamespace
        from unittest.mock import patch

        with patch.dict(sys.modules, {'torch': SimpleNamespace()}):
            from aimee_vllm.admission import NativeAdmission

        captured = []
        forwarded = []

        async def fake_select(*args):
            captured.append(args)
            return {'publication': None, 'catalog_digest': 'dig-1'}

        async def app(scope, receive, send):
            forwarded.append(json.loads((await receive())['body']))
            await send({'type': 'http.response.start', 'status': 200, 'headers': []})
            await send({'type': 'http.response.body', 'body': b'ok'})

        m = NativeAdmission.__new__(NativeAdmission)
        m.app = app
        m.poisoned = False
        m.paused = False
        m.active = 0
        m.idle = asyncio.Event()
        m.idle.set()
        m.config = {'selection_socket': '/tmp/unused.sock'}
        m.catalog_digest = 'dig-1'
        m.banks = {}

        async def receive():
            return {'type': 'http.request', 'body': json.dumps({'messages': [{'role': 'user', 'content': 'hi'}]}).encode()}

        events = []

        async def send(event):
            events.append(event)

        scope = {
            'type': 'http',
            'method': 'POST',
            'path': '/v1/chat/completions',
            'headers': [(b'x-aimee-persona', b' architect '), (b'X-Aimee-Role', b'reviewer')],
        }
        with patch('aimee_vllm.selection.select', fake_select):
            await m(scope, receive, send)

        self.assertEqual(events[0]['status'], 200)
        self.assertEqual(len(captured), 1)
        self.assertEqual(captured[0][2], 'architect')
        self.assertEqual(captured[0][3], 'reviewer')
        self.assertEqual(len(forwarded), 1)


if __name__ == '__main__':
    unittest.main()

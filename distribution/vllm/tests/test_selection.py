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


if __name__ == '__main__':
    unittest.main()

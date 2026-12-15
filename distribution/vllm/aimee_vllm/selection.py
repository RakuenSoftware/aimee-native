"""Thin local selection RPC; Aimee's reader owns selection and approval."""
import asyncio
import json

MAX_TASK_HINT_BYTES = 1024


def _truncate_utf8(text, max_bytes=MAX_TASK_HINT_BYTES):
    raw = text.encode('utf-8')
    if len(raw) <= max_bytes:
        return text
    return raw[:max_bytes].decode('utf-8', errors='ignore')


def _extract_message_text(msg):
    if not isinstance(msg, dict):
        return None
    content = msg.get('content')
    if isinstance(content, str) and content.strip():
        return _truncate_utf8(content.strip())
    if isinstance(content, list):
        parts = [
            part.get('text')
            for part in content
            if isinstance(part, dict)
            and part.get('type') == 'text'
            and isinstance(part.get('text'), str)
        ]
        joined = '\n'.join(parts).strip()
        if joined:
            return _truncate_utf8(joined)
    return None


def extract_task_hint(body):
    """Extract a bounded task hint matching Radiance's fallback order."""
    messages = body.get('messages')
    if isinstance(messages, list):
        for msg in reversed(messages):
            if isinstance(msg, dict) and msg.get('role') == 'user':
                hint = _extract_message_text(msg)
                if hint is not None:
                    return hint
        for role in ('assistant', 'tool', 'system'):
            for msg in reversed(messages):
                if isinstance(msg, dict) and msg.get('role') == role:
                    hint = _extract_message_text(msg)
                    if hint is not None:
                        return hint
    prompt = body.get('prompt')
    if isinstance(prompt, str) and prompt.strip():
        return _truncate_utf8(prompt.strip())
    return None


async def select(path, body, persona=None, role=None):
    payload = {'query': extract_task_hint(body)}
    if isinstance(persona, str) and persona.strip():
        payload['persona'] = persona.strip()
    if isinstance(role, str) and role.strip():
        payload['role'] = role.strip()
    reader, writer = await asyncio.wait_for(asyncio.open_unix_connection(path), 5)
    try:
        writer.write(json.dumps(payload).encode() + b'\n')
        await writer.drain()
        result = json.loads(await asyncio.wait_for(reader.readline(), 1320))
        if set(result) != {'publication', 'catalog_digest'} or (
            result['publication'] is not None and not isinstance(result['publication'], str)
        ):
            raise RuntimeError('selection unavailable')
        return result
    finally:
        writer.close()
        await writer.wait_closed()

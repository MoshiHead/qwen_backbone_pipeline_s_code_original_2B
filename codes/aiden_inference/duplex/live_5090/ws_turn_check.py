"""Stream one clip, keep the socket open, and print the reply events."""
import asyncio
import json
import sys

import aiohttp

ORIGIN = 'https://1ykc4jivnhagre-8998.proxy.runpod.net'
WAV = '/tmp/utt16.wav'


async def main():
    pcm = open(WAV, 'rb').read()
    body = pcm[44:] + b'\x00' * 24000
    seen = []
    async with aiohttp.ClientSession() as c:
        async with c.ws_connect('ws://127.0.0.1:8998/ws',
                                headers={'Origin': ORIGIN}) as ws:
            for i in range(0, len(body), 1024):
                await ws.send_bytes(body[i:i + 1024])
                await asyncio.sleep(0.032)
            deadline = asyncio.get_event_loop().time() + 75
            while asyncio.get_event_loop().time() < deadline:
                try:
                    m = await asyncio.wait_for(ws.receive(), 10)
                except asyncio.TimeoutError:
                    continue
                if m.type != aiohttp.WSMsgType.TEXT:
                    continue
                d = json.loads(m.data)
                t = d.get('type')
                if t == 'error':
                    print('ERROR', d, flush=True)
                    break
                if t in ('user', 'reply', 'complete'):
                    print(t, json.dumps({k: v for k, v in d.items()
                                         if k in ('text', 'sentences', 'ms')})[:220],
                          flush=True)
                seen.append(t)
                if t == 'complete':
                    break
    print('EVENTS', seen[:12], flush=True)


asyncio.run(main())

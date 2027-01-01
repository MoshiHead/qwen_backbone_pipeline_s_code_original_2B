"""Stream a real user clip over the browser path to exercise the ASR lane."""
import asyncio
import json
import sys

import aiohttp

ORIGIN = 'https://1ykc4jivnhagre-8998.proxy.runpod.net'
WAV = '/tmp/utt16.wav'


async def main():
    pcm = open(WAV, 'rb').read()
    # strip the 44-byte WAV header; the server wants raw PCM16
    body = pcm[44:] + b'\x00' * 24000
    async with aiohttp.ClientSession() as c:
        async with c.ws_connect('ws://127.0.0.1:8998/ws', headers={'Origin': ORIGIN}) as ws:
            for i in range(0, len(body), 1024):
                await ws.send_bytes(body[i:i + 1024])
                await asyncio.sleep(0.032)
            heard = None
            for _ in range(60):
                m = await asyncio.wait_for(ws.receive(), 30)
                if m.type != aiohttp.WSMsgType.TEXT:
                    continue
                d = json.loads(m.data)
                if d['type'] == 'error':
                    print('ERROR', d, flush=True)
                    sys.exit(2)
                if d['type'] == 'user':
                    heard = d.get('text')
                    break
            print('ASR_OK', json.dumps({'text': heard}), flush=True)


asyncio.run(main())

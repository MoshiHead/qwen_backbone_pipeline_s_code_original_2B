"""WebSocket smoke test. Pass a 16 kHz mono PCM16 WAV for spoken correction."""
import argparse
import asyncio
import base64
import io
import json
import time
import wave

import aiohttp


async def main(args):
    async with aiohttp.ClientSession() as client:
        async with client.ws_connect(args.url) as ws:
            started = time.monotonic()

            async def receive():
                msg = await asyncio.wait_for(ws.receive(), 30)
                assert msg.type == aiohttp.WSMsgType.TEXT, msg
                d = json.loads(msg.data)
                print(round(time.monotonic() - started, 2), {k: v for k, v in d.items() if k != 'b64'}, flush=True)
                assert d['type'] != 'error', d
                return d

            await ws.send_json({'type': 'text', 'text': 'Check the weather in London tomorrow.'})
            pending = result = first_audio = False
            while not (pending and first_audio and (args.overlap or result)):
                d = await receive()
                if d.get('name') == 'get_weather':
                    pending |= d.get('stage') == 'pending' and 'london' in d['args']['city'].lower()
                    result |= d.get('stage') == 'ready' and 'london' in d['result']['city'].lower()
                if d['type'] == 'audio':
                    with wave.open(io.BytesIO(base64.b64decode(d['b64']))) as wav:
                        assert wav.getframerate() == 24000 and wav.getnframes() > 0
                    await ws.send_json({'type': 'playing', 'seq': d['seq'], 'epoch': d['epoch']})
                    first_audio = True
            assert pending
            if not args.overlap:
                await ws.send_json({'type': 'stop'})
                while (d := await receive())['type'] != 'cancel':
                    pass
            if not args.wav:
                return
            with wave.open(args.wav, 'rb') as wav:
                assert wav.getparams()[:3] == (1, 2, 16000)
                pcm = wav.readframes(wav.getnframes()) + b'\x00' * 20000
            for i in range(0, len(pcm), 1024):
                await ws.send_bytes(pcm[i:i+1024])
                await asyncio.sleep(.032)
            cancelled, heard = False, False
            while not (heard and (cancelled or not args.overlap)):
                d = await receive()
                if args.overlap:
                    assert not (d['type'] == 'tool' and d['stage'] == 'ready' and d['epoch'] == 1), d
                    cancelled |= d['type'] == 'cancel' and d['epoch'] == 1
                if d['type'] == 'user':
                    assert 'berlin' in d['text'].lower(), d
                    heard = True
            while (d := await receive())['type'] != 'audio':
                pass
            assert d['epoch'] > 1


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--url', default='ws://127.0.0.1:8998/ws')
    ap.add_argument('--wav')
    ap.add_argument('--overlap', action='store_true', help='Send the WAV during old audio and HOLD')
    asyncio.run(main(ap.parse_args()))

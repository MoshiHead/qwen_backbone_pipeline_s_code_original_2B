"""Six-turn live conversation: follow-ups, memory, and a reconnect."""
import asyncio
import json
import sys
import time

import aiohttp

ORIGIN = 'https://1ykc4jivnhagre-8998.proxy.runpod.net'
URL = 'ws://127.0.0.1:8998/ws'
TURNS = [
    'What is the current price of Bitcoin?',
    'about ethereum',
    'towards its price',
    'and bitcoin again?',
]


async def turn(ws, text, t0):
    await ws.send_json({'type': 'text', 'text': text})
    tools, spoken, reply, audio = [], [], None, 0
    while True:
        m = await asyncio.wait_for(ws.receive(), 120)
        if m.type != aiohttp.WSMsgType.TEXT:
            if m.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSED,
                          aiohttp.WSMsgType.ERROR):
                raise RuntimeError('closed mid-turn')
            continue
        d = json.loads(m.data)
        if d['type'] == 'tool' and d.get('stage') == 'ready':
            tools.append(d['name'])
        elif d['type'] == 'audio':
            spoken.append(d.get('text', ''))
            await ws.send_json({'type': 'playing', 'seq': d['seq'], 'epoch': d['epoch']})
            audio += 1
        elif d['type'] == 'reply':
            reply = d['text']
        if reply is not None and audio:
            return {'tools': tools, 'reply': (reply or '')[:260],
                    'secs': round(time.monotonic() - t0, 1)}


async def main():
    async with aiohttp.ClientSession() as c:
        t0 = time.monotonic()
        async with c.ws_connect(URL, headers={'Origin': ORIGIN}) as ws:
            for text in TURNS:
                print('TURN', json.dumps({'q': text, **await turn(ws, text, t0)}), flush=True)
        # reconnect: a fresh socket must resume the same conversation
        async with c.ws_connect(URL, headers={'Origin': ORIGIN}) as ws:
            print('TURN', json.dumps({'q': '<reconnect> what have we been talking about?',
                                      **await turn(ws, 'what have we been talking about?',
                                                   t0)}), flush=True)


asyncio.run(main())

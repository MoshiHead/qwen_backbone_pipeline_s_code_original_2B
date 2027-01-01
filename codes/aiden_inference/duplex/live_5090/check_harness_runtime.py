"""Runtime check: real thinker, harness prompt, sampling, tool round, guardrails.

No TTS, no websocket. Exercises exactly the paths the server uses per turn.
"""
import json
import sys
import threading

sys.path.insert(0, '/workspace/chroma_duplex_demo/stage1')
sys.path.insert(0, '/workspace/chroma_duplex_demo/duplex/live_5090')

import harness
import server as S
from live_session import Prompt

system, tools = S.corpus_prompts()
tools = tools + [harness.RECALL_TOOL]
brain = S.Brain(S.DEFAULT_CKPT, system, tools)


def run(events, history, tools_ctx, note=None, ctx=None, available=None):
    ctx = ctx or harness.ctx_block()
    p = Prompt(events, history, tools_ctx=list(tools_ctx), available_tools=available,
               memory=None, harness_note=note, ctx=ctx)
    out, sentences = [], []
    ev = threading.Event()

    def emit(kind, **payload):
        out.append((kind, payload))
        if kind == 'sentence':
            sentences.append(payload['text'])

    raw = brain.turn(p, emit, ev)
    return raw, sentences, out


# 1) plain answer turn: no tools in play
raw1, s1, _ = run([{'text': 'What is a good way to learn a new language?'}], [], [])
print('PLAIN', json.dumps({'chars': len(raw1), 'sentence': s1[0][:80] if s1 else None,
                           'starts_tool': raw1.lstrip().startswith('<tool_call>')}))

# 2) tool turn: prompt carries a fresh envelope, model should answer with its value
env = harness.tool_envelope('web_search', {'query': 'ethereum price'},
                            {'result': 'Ethereum is 3,412.55 dollars, up 1.2 percent today.'})
ctx2 = harness.ctx_block()
tools_ctx = [
    {'role': 'assistant', 'content': '', 'tool_calls': [
        {'type': 'function', 'function': {'name': 'web_search',
                                          'arguments': {'query': 'ethereum price'}}}]},
    {'role': 'tool', 'content': env},
]
raw2, s2, _ = run([{'text': 'what is the price of ethereum right now'}], [], tools_ctx,
                  note='the web search for this turn has already run and its sources '
                       'follow; answer from them and do not call a tool', ctx=ctx2)
fix = harness.guard_refusal(raw2) or harness.guard_ungrounded(
    raw2, harness.tool_envelope('web_search', {}, {'result': env}), user_text='')
print('TOOL', json.dumps({'chars': len(raw2), 'text': raw2[:110],
                          'mentions_3412': '3,412' in raw2 or '3412' in raw2,
                          'called_tool_again': '<tool_call>' in raw2,
                          'guard_fired': bool(fix)}))

# 3) same ctx twice -> identical prompt ids (prefix stability inside a turn)
ids_a, _, _ = brain.build(Prompt([{'text': 'hello'}], [], [], ctx=ctx2))
ids_b, _, _ = brain.build(Prompt([{'text': 'hello'}], [], [], ctx=ctx2))
print('STABLE', json.dumps({'same_ids': ids_a == ids_b, 'same_len': len(ids_a) == len(ids_b)}))

"""Template + prefix-cache acceptance check for the harness layout (no GPU model)."""
import json
import sys

sys.path.insert(0, '/workspace/chroma_duplex_demo/stage1')
sys.path.insert(0, '/workspace/chroma_duplex_demo/duplex/live_5090')

import harness
from eval_stage2_tf import load_all

ROOT = '/workspace/chroma_duplex_demo'
(tok, pid, ctrl, model, vocab, proj, bias, ckemb, ckn, cko, aux, ck) = load_all(
    f'{ROOT}/stage2/checkpoints/consolidated/stage2_final.pt')


def corpus_prompts():
    with open(f'{ROOT}/stage2/examples/train.jsonl') as f:
        for line in f:
            r = json.loads(line)
            if r.get('system') and r.get('tools'):
                return r['system'], r['tools']
    raise RuntimeError('no prompt')


system, tools = corpus_prompts()
system = system.rstrip() + '\n\n' + harness.VOICE_RULES
tools = tools + [harness.RECALL_TOOL]


def render(msgs):
    return tok.apply_chat_template(msgs, tools=tools, tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)


def ids(text):
    return tok(text, add_special_tokens=False)['input_ids']


# Turn 1: user asks a price, the model calls web_search, the tool answers, it replies.
u1 = {'role': 'user', 'content': harness.ctx_block() + '\nwhat is the price of ethereum right now'}
a1 = {'role': 'assistant', 'content': '', 'tool_calls': [{'type': 'function', 'function': {
    'name': 'web_search', 'arguments': {'query': 'ethereum price'}}}]}
t1 = {'role': 'tool', 'content': harness.tool_envelope(
    'web_search', {'query': 'ethereum price'}, {'result': 'ETH 3412.55 USD, up 1.2 percent'})}
r1 = {'role': 'assistant', 'content': 'Ethereum is 3,412 dollars right now.'}
hist1 = [u1, a1, t1, r1]

# Turn 2 request: the ctx is frozen at turn start, exactly as Connection.begin does.
ctx2 = harness.ctx_block()
u2 = {'role': 'user', 'content': ctx2 + '\nand bitcoin?'}
p1 = render([{'role': 'system', 'content': system}] + hist1 + [u2])

# Next request: turn 2 is stored *with its frozen ctx*, then turn 3 is appended.
stored = harness.compact_turn([u2, {'role': 'assistant', 'content': 'Bitcoin is 70,000 dollars.'}])
ctx3 = harness.ctx_block()
u3 = {'role': 'user', 'content': ctx3 + '\nthanks, what about gold?'}
p2 = render([{'role': 'system', 'content': system}] + hist1 + stored + [u3])

i1, i2 = ids(p1), ids(p2)
n = min(len(i1), len(i2))
first = next((k for k in range(n) if i1[k] != i2[k]), None)
print('TEMPLATE_RENDER', json.dumps({
    'xml_function_tag': '<function=web_search>' in p1,
    'tool_call_tags_balanced': p1.count('<tool_call>') == p1.count('</tool_call>'),
    'tool_response_block': '<tool_response>' in p1,
    'ctx_blocks_rendered': p1.count('<ctx>'),
    'envelope_line': '[web_search | query=ethereum price | fetched ' in p1,
    'prompt_tokens_1': len(i1),
    'prompt_tokens_2': len(i2),
    'first_diff': first,
    # the shared prefix must run to the end of this request's prompt
    'prefix_shared': first is None or first >= len(i1) - 8,
}))

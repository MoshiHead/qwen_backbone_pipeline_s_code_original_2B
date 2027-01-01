"""Real Qwen tokenizer reconstruction tests for transcript transport.

Skipped automatically when the local Qwen3.5-4B tokenizer is unavailable.
Run on the pod with:
    PYTHONDONTWRITEBYTECODE=1 \
    /workspace/chroma_duplex_demo/qwen_env/bin/python -B -m unittest -v \
      test_asr_tokenizer_stream
"""
from pathlib import Path
import unittest

from transcript_stream import ASRTokenQueue

TOKENIZER_PATH = Path('/workspace/chroma_duplex_demo/models/qwen3.5-4b')


@unittest.skipUnless(TOKENIZER_PATH.exists(), 'local Qwen tokenizer not available')
class RealTokenizerTranscriptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(TOKENIZER_PATH),
                                            local_files_only=True)
        tok.add_special_tokens({'additional_special_tokens': [
            '<|user_start|>', '<|user_end|>']})
        cls.tok = tok
        cls.start = int(tok.convert_tokens_to_ids('<|user_start|>'))
        cls.end = int(tok.convert_tokens_to_ids('<|user_end|>'))

    def make_queue(self):
        def tokenize(text):
            return [int(i) for i in self.tok(text, add_special_tokens=False)['input_ids']]
        return ASRTokenQueue(tokenize, self.start, self.end)

    def drain(self, q, n=4):
        ids = []
        while True:
            part = q.pop_upto(n)
            if not part:
                return ids
            ids.extend(part)

    def decode_turns(self, ids):
        turns, cur, opened = [], [], False
        for tid in ids:
            if tid == self.start:
                cur, opened = [], True
            elif tid == self.end:
                if opened:
                    turns.append(self.tok.decode(cur))
                cur, opened = [], False
            else:
                cur.append(tid)
        return turns

    def test_final_only_two_turns_preserve_names_numbers_punctuation_and_newline(self):
        q = self.make_queue()
        first = "Turn left at 2:30, Mr. O'Connor! Don't call 911 twice."
        second = "Set the timer for 15 minutes; read line 2.\nNew paragraph?"
        r1 = q.finalize(text=first, rev=1)
        r2 = q.finalize(text=second, rev=2)
        self.assertTrue(r1['applied'] and r2['applied'])
        self.assertFalse(r1['revision'] or r2['revision'])
        ids = self.drain(q)
        self.assertEqual(ids.count(self.start), 2)
        self.assertEqual(ids.count(self.end), 2)
        self.assertEqual(self.decode_turns(ids), [first, second])

    def test_revision_before_body_consumption_replaces_pending_exactly(self):
        q = self.make_queue()
        q.queue(words=['turn', 'left'], start=True, end=False, rev=1)
        self.assertEqual(q.pop_upto(1), [self.start])
        res = q.finalize(text='Turn right, please.', rev=1)
        self.assertTrue(res['applied'])
        self.assertTrue(res['revision'])
        ids = [self.start] + self.drain(q)
        self.assertEqual(ids.count(self.start), 1)
        self.assertEqual(ids.count(self.end), 1)
        self.assertEqual(self.decode_turns(ids), ['Turn right, please.'])

    def test_revision_before_start_consumed_retains_start_marker_real_bpe(self):
        q = self.make_queue()
        q.queue(words=['turn', 'left'], start=True, end=False, rev=1)
        res = q.finalize(text='Turn right, please.', rev=1, start=False)
        self.assertTrue(res['applied'])
        self.assertTrue(res['revision'])
        ids = self.drain(q)
        self.assertEqual(ids[0], self.start)
        self.assertEqual(ids[-1], self.end)
        self.assertEqual(self.decode_turns(ids), ['Turn right, please.'])

    def test_consumed_partial_revision_keeps_prefix_closes_span_and_preserves_other_turn(self):
        q = self.make_queue()
        q.queue(words=['Mr.', 'Quilter'], start=True, end=False, rev=1)
        q.queue(text='Second queue stays.', start=True, end=True, rev=2)
        prefix = q.pop_upto(4)
        self.assertIn(self.start, prefix)
        self.assertGreaterEqual(q.text_consumed, 1)
        res = q.finalize(text='Mister Quilter.', rev=1)
        self.assertFalse(res['applied'])
        self.assertTrue(res['revision'])
        rest = self.drain(q)
        # Stale turn closes first; the later turn's queued text is untouched.
        self.assertEqual(rest[0], self.end)
        self.assertEqual(self.decode_turns(rest), ['Second queue stays.'])
        prefix_text = self.tok.decode([t for t in prefix
                                       if t not in (self.start, self.end)])
        self.assertTrue(prefix_text.startswith('Mr'))


if __name__ == '__main__':
    unittest.main()

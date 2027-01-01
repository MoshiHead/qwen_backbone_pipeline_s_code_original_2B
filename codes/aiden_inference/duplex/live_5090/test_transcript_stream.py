"""Unit tests for pure transcript update/token-queue transport."""
import threading
import time
import unittest

from transcript_stream import (ASRTokenQueue, TranscriptTracker, hypothesis_words,
                              words_text)

START, END = 1, 2


def char_tok(s):
    return [100 + ord(c) for c in s]


def char_decode(ids):
    return ''.join(chr(i - 100) for i in ids if i not in (START, END))


def decode_turns(ids):
    """Decode START..END turn spans individually (char test tokenizer)."""
    turns, cur, open_span = [], [], False
    for i in ids:
        if i == START:
            cur, open_span = [], True
        elif i == END:
            if open_span:
                turns.append(''.join(cur))
            cur, open_span = [], False
        else:
            cur.append(chr(i - 100))
    return turns


def drain(q, n=4096):
    out = []
    while True:
        part = q.pop_upto(n)
        if not part:
            return out
        out.extend(part)


class TranscriptTrackerTests(unittest.TestCase):
    def test_holds_back_unstable_tail_and_commits_stable_prefix(self):
        t = TranscriptTracker(holdback=1)
        a = t.partial(['hello', 'wor'])
        self.assertEqual(a['delta'], [])
        self.assertEqual(a['visible_text'], 'hello wor')
        b = t.partial(['hello', 'world'])  # only hello is common; held back
        self.assertEqual(b['delta'], [])
        c = t.partial(['hello', 'world'])  # two identical hypotheses -> hello stable
        self.assertEqual(c['delta'], ['hello'])
        d = t.partial(['hello', 'world', 'now'])
        self.assertEqual(d['delta'], [])
        e = t.final(['hello', 'world', 'now'])
        self.assertEqual(e['delta'], ['world', 'now'])
        self.assertFalse(e['revision'])
        self.assertEqual(e['committed'], ['hello', 'world', 'now'])

    def test_final_revision_is_reported_not_silently_appended(self):
        t = TranscriptTracker(holdback=1)
        t.partial(['turn', 'left', 'now'])
        t.partial(['turn', 'left', 'now'])
        self.assertEqual(t.committed, ['turn', 'left'])
        f = t.final(['turn', 'right', 'now'])
        self.assertTrue(f['revision'])
        self.assertEqual(f['delta'], [])
        self.assertEqual(f['visible_text'], 'turn right now')

    def test_partial_feed_can_be_disabled_for_correction_safe_mode(self):
        t = TranscriptTracker(holdback=1, commit_partials=False)
        t.partial(['hello', 'world'])
        t.partial(['hello', 'world'])
        self.assertEqual(t.committed, [])
        f = t.final(['hello', 'world'])
        self.assertFalse(f['revision'])
        self.assertEqual(f['delta'], ['hello', 'world'])

    def test_shorter_final_also_reports_revision(self):
        t = TranscriptTracker(holdback=0)
        t.partial(['one', 'two'])
        t.partial(['one', 'two'])
        self.assertEqual(t.committed, ['one', 'two'])
        self.assertTrue(t.final(['one'])['revision'])

    def test_hypothesis_extraction_and_text(self):
        self.assertEqual(hypothesis_words({'words': [{'w': 'Hi,'}, {'word': 'there'}]}),
                         ['Hi,', 'there'])
        self.assertEqual(hypothesis_words({'text': 'Hello world'}), ['Hello', 'world'])
        self.assertEqual(words_text(['Hello,', 'world!']), 'Hello, world!')
        self.assertEqual(words_text(text='  keep   spaces  '), 'keep   spaces')


class ASRTokenQueueTests(unittest.TestCase):
    def test_incremental_words_keep_spaces_and_boundaries(self):
        q = ASRTokenQueue(char_tok, START, END)
        q.queue(words=['Hello,'], start=True, end=False, rev=1)
        q.queue(words=['world!'], start=False, end=True, rev=1)
        got = drain(q)
        self.assertEqual(got[0], START)
        self.assertEqual(got[-1], END)
        self.assertEqual(char_decode(got), 'Hello, world!')
        self.assertEqual(decode_turns(got), ['Hello, world!'])

    def test_drain_multiple_tokens_per_tick_and_count_consumed(self):
        q = ASRTokenQueue(char_tok, START, END)
        q.queue(text='abcdef', start=True, end=True, rev=1)
        first = q.pop_upto(4)
        self.assertEqual(len(first), 4)
        self.assertTrue(q.start_consumed)
        self.assertEqual(q.text_consumed, 3)  # start + 3 chars consumed
        rest = q.pop_upto(99)
        self.assertEqual(len(rest), 4)  # remaining 3 chars + end
        self.assertEqual(char_decode(first + rest), 'abcdef')

    def test_revision_before_body_consumed_replaces_pending_cleanly(self):
        q = ASRTokenQueue(char_tok, START, END)
        q.queue(words=['bad'], start=True, end=False, rev=1)
        got = q.pop_upto(1)  # only start token reached thinker
        self.assertEqual(got, [START])
        res = q.finalize(words=['good'], text='good', rev=1)
        self.assertTrue(res['applied'])
        self.assertTrue(res['revision'])
        rest = q.pop_upto(99)
        self.assertEqual(char_decode(got + rest), 'good')
        self.assertEqual(rest[-1], END)

        # Fresh queue: nothing consumed at all.
        q2 = ASRTokenQueue(char_tok, START, END)
        q2.queue(words=['bad'], start=True, end=False, rev=2)
        res2 = q2.finalize(text='good', rev=2)
        self.assertTrue(res2['applied'])
        self.assertTrue(res2['revision'])
        self.assertEqual(char_decode(q2.pop_upto(99)), 'good')

    def test_revision_before_start_consumed_retains_start_marker(self):
        q = ASRTokenQueue(char_tok, START, END)
        q.queue(words=['bad'], start=True, end=False, rev=9)
        res = q.finalize(text='good', rev=9, start=False)
        self.assertTrue(res['applied'])
        self.assertTrue(res['revision'])
        ids = drain(q)
        self.assertEqual(ids[0], START)
        self.assertEqual(ids[-1], END)
        self.assertEqual(decode_turns(ids), ['good'])

    def test_revision_after_body_consumed_is_explicitly_unapplied(self):
        q = ASRTokenQueue(char_tok, START, END)
        q.queue(words=['bad'], start=True, end=False, rev=3)
        got = q.pop_upto(99)
        self.assertEqual(char_decode(got), 'bad')
        res = q.finalize(text='good', rev=3)
        self.assertFalse(res['applied'])
        self.assertTrue(res['revision'])
        self.assertEqual(res['consumed_text_tokens'], 3)
        self.assertEqual(q.pop_upto(99), [END])

    def test_final_only_turns_preserve_exact_text_and_order(self):
        q = ASRTokenQueue(char_tok, START, END)
        a = q.finalize(text='first  turn\nline', rev=10)
        b = q.finalize(text='second, please!', rev=11)
        self.assertTrue(a['applied'])
        self.assertFalse(a['revision'])
        self.assertTrue(b['applied'])
        got = drain(q)
        self.assertEqual(decode_turns(got), ['first  turn\nline', 'second, please!'])

    def test_revision_does_not_discard_other_turn_pending(self):
        q = ASRTokenQueue(char_tok, START, END)
        q.queue(text='keep me', start=True, end=False, rev=1)
        before = list(q.tokens)
        q.queue(text='wrong second', start=True, end=False, rev=2)
        res = q.finalize(text='right second', rev=2)
        self.assertTrue(res['applied'])
        after = list(q.tokens)
        self.assertEqual(after[:len(before)], before)
        # Turn 1 remains open and first; turn 2's replacement waits behind it.
        self.assertEqual(q.pop_upto(len(before)), before)

    def test_consumed_revision_preserves_later_turns(self):
        q = ASRTokenQueue(char_tok, START, END)
        q.queue(text='bad', start=True, end=False, rev=1)
        got = q.pop_upto(99)
        self.assertEqual(char_decode(got), 'bad')
        q.queue(text='keep', start=True, end=True, rev=2)
        res = q.finalize(text='corrected', rev=1)
        self.assertFalse(res['applied'])
        self.assertTrue(res['revision'])
        rest = drain(q)
        self.assertEqual(rest[0], END)
        self.assertEqual(decode_turns(rest), ['keep'])

    def test_empty_final_clears_unconsumed_and_closes_consumed_span(self):
        q = ASRTokenQueue(char_tok, START, END)
        q.queue(text='bad', start=True, end=False, rev=1)
        res = q.finalize(text='', rev=1)
        self.assertTrue(res['applied'])
        self.assertTrue(res['revision'])
        self.assertEqual(drain(q), [])

        q2 = ASRTokenQueue(char_tok, START, END)
        q2.queue(text='bad', start=True, end=False, rev=2)
        self.assertEqual(q2.pop_upto(1), [START])
        res2 = q2.finalize(text='', rev=2)
        self.assertTrue(res2['applied'])
        self.assertEqual(drain(q2), [END])

        q3 = ASRTokenQueue(char_tok, START, END)
        q3.queue(text='bad', start=True, end=False, rev=3)
        self.assertEqual(char_decode(q3.pop_upto(99)), 'bad')
        res3 = q3.finalize(text='', rev=3)
        self.assertFalse(res3['applied'])
        self.assertEqual(res3['consumed_text_tokens'], 3)
        self.assertEqual(drain(q3), [END])

    def test_identical_final_keeps_pending_suffix_and_appends_end(self):
        q = ASRTokenQueue(char_tok, START, END)
        q.queue(text='hello world', start=True, end=False, rev=4)
        got = q.pop_upto(2)  # START + 'h'
        self.assertEqual(char_decode(got), 'h')
        res = q.finalize(text='hello world', rev=4)
        self.assertTrue(res['applied'])
        self.assertFalse(res['revision'])
        rest = q.pop_upto(99)
        self.assertEqual(char_decode(got + rest), 'hello world')
        self.assertEqual(rest[-1], END)

    def test_concurrent_queue_and_pop_are_synchronized(self):
        q = ASRTokenQueue(char_tok, START, END)
        errors, consumed = [], []
        stop = threading.Event()

        def producer(rev, text):
            try:
                q.queue(text=text, start=True, end=False, rev=rev)
                q.finalize(text=text, rev=rev)
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        def consumer():
            try:
                while not stop.is_set():
                    part = q.pop_upto(5)
                    if part:
                        consumed.extend(part)
                    else:
                        time.sleep(0.0005)
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        c = threading.Thread(target=consumer)
        c.start()
        ts = [threading.Thread(target=producer, args=(i, f'turn {i}'))
              for i in range(1, 13)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        stop.set()
        c.join()
        consumed.extend(drain(q))
        self.assertEqual(errors, [])
        self.assertEqual(set(decode_turns(consumed)),
                         {f'turn {i}' for i in range(1, 13)})
        self.assertEqual(consumed.count(START), consumed.count(END))


if __name__ == '__main__':
    unittest.main()

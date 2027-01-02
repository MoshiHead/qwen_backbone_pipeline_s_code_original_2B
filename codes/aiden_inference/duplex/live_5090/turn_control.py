"""What a spoken or typed message means for the answer that is under way.

Only text rules, no model and no state: `native_stream.py` asks these functions and acts.

  split_stop("Actually, stop! Can you explain how rain forms?")
      -> (True, "Can you explain how rain forms?")
  split_stop("How do trains stop?")
      -> (False, "How do trains stop?")
"""
from __future__ import annotations

import re

# A command must be the whole sentence. "Stop" inside a sentence is an ordinary word.
_LEAD = (r'(?:(?:actually|ok|okay|oh|no|hey|well|yeah|yes|um|uh|ah|hm+|please|sorry|alright|all right|'
         r'right|so|and|but|just|now|aiden|aidan|ayden|i said|can you|could you|would you|will you) )*')
_TAIL = (r'(?: (?:now|right now|please|already|for now|for a (?:second|moment|minute)|a (?:second|moment|minute)|'
         r'thanks|thank you|aiden|aidan|ayden|ok|okay))*')
_COMMAND = (
    r"(?:stop(?: (?:it|that|this|talking|speaking|there|the answer|answering|what you(?:'re| are) (?:saying|doing)))?"
    r'|(?:be|keep|stay) (?:quiet|silent)|quiet|silence|hush|shush|shut up|shut it'
    r"|cancel(?: (?:it|that|this|the answer|your answer|my question|that question))?"
    r"|never ?mind(?: (?:that|it))?|forget (?:it|that|about it)|that(?:'s| is) enough|enough"
    r"|wait|hold on|hang on|pause|you can stop(?: (?:talking|speaking))?)")
STOP = re.compile(rf'{_LEAD}{_COMMAND}(?: (?:and )?{_COMMAND})*{_TAIL}')

# Without a full stop in the transcript ("stop can you explain ..."), or after a comma, the
# rest counts as a new request only if it begins like one. "Stop signs are red" does not.
_REQUEST = re.compile(
    r"^(?:(?:and|now|so|please|instead|just|actually|okay|ok) )*"
    r"(?:can|could|would|will) (?:you|i|we)\b|"
    r"^(?:(?:and|now|so|please|instead|just|actually|okay|ok) )*"
    r"(?:tell me|explain|describe|search|look up|show me|give me|let's|let us|i want|i'd like|i would like|"
    r"i need|who(?:'s)?|what(?:'s)?|when|where|which|why|how(?:'s)?|is|are|do|does|did)\b")

_FILLER = frozenset('actually um uh er ah hmm hm so well and but or like okay ok oh'.split())
_BACKCHANNEL = frozenset('yeah yes yep yup ok okay right sure great nice cool wow oh ah aha uh um hm hmm mhm mm '
                         'huh i see really good true exactly interesting got it thanks'.split())
# Alone, and not over Aiden's voice, these ask for nothing. "Thanks", "really" or "no" might.
_NOD = frozenset('yeah yes yep yup ok okay right uh um ah oh hm hmm mhm mm'.split())
# After such a sentence of Aiden's, "yeah" is an answer.
_OFFER = re.compile(r"\?|\b(?:let me know|tell me|just (?:ask|say)|(?:if|whether|do|would) you(?:'d| would)? (?:like|want)|"
                    r"want me to|shall i|should i|i can|i could)\b", re.I)
# One of these at the start is enough: nobody says "actually" or "wait" just to agree.
_OPENER = frozenset('actually wait stop no hey but sorry excuse hold hang listen aiden aidan cancel'.split())
# With one of these, two words are enough. Anything else may be a misheard "yeah, okay".
_ASKING = frozenset('what how who when where why which can could would will is are do does did tell explain '
                    'give show search let'.split())
_SENTENCE = re.compile(r'(?<=[.!?;\u2026])["\')\]]*\s+|\s+[\u2014-]\s+')


def plain(text):
    """Lower case, no punctuation, single spaces. Apostrophes stay."""
    t = str(text or '').lower().replace('\u2019', "'")
    return ' '.join(re.sub(r"[^\w' ]+", ' ', t).split())


def is_stop(text):
    return bool(STOP.fullmatch(plain(text)))


def split_stop(text):
    """(Is it a command to stop?, what remains to be answered)."""
    given, text = str(text or ''), ' '.join(str(text or '').split())
    if is_stop(text):
        return True, ''
    parts = [p for p in _SENTENCE.split(text) if p.strip()]
    # "Tell me about trains. Actually, stop." takes the request back.
    if len(parts) > 1 and is_stop(parts[-1]):
        return True, ''
    n = 0
    while n < len(parts) and is_stop(parts[n]):
        n += 1
    stopped, rest = n > 0, ' '.join(parts[n:])
    # "Stop, can you explain ..." and "stop can you explain ...": the longest command in front
    words = rest.split()
    for k in range(min(len(words) - 1, 8), 0, -1):
        if is_stop(' '.join(words[:k])) and _REQUEST.match(plain(' '.join(words[k:]))):
            if words[k - 1].endswith(',') or not _joined(words[:k], words[k:]):
                return True, _capital(' '.join(words[k:]))
    return stopped, rest if stopped else given


def _joined(front, rest):
    """Without a comma, a command and its object can be one sentence: "Wait what?",
    "Cancel what I said", "can you stop when I speak". Only a clear request splits it."""
    return not re.match(r"(?:(?:and|now|so|please|instead|just|actually|okay|ok) )*"
                        r"(?:(?:can|could|would|will) you|tell me|explain|describe|what(?:'s| is| are)|"
                        r"who(?:'s| is)|how (?:do|does|did|is|are|can|many|much)|why (?:do|does|did|is|are))\b",
                        plain(' '.join(rest)))


def _capital(text):
    return text[:1].upper() + text[1:]


def is_filler(text):
    """"Actually," or "So, um": the beginning of a sentence, not yet a request."""
    words = plain(text).split()
    return bool(words) and len(words) <= 3 and all(w in _FILLER for w in words)


def is_backchannel(text):
    """"Yeah", "I see", "okay, great": the listener agrees and does not want the floor."""
    words = plain(text).split()
    return bool(words) and len(words) <= 4 and all(w in _BACKCHANNEL for w in words)


def asks_nothing(text, over_aiden, said):
    """A complete utterance such as "yeah, okay" or a breath taken for "yeah".

    `over_aiden`: it began while Aiden was audible. `said`: the text of Aiden's last answer.
    It is an answer if Aiden has just asked or offered something. Otherwise it needs none."""
    last = [s for s in _SENTENCE.split(str(said or '').strip()) if s.strip()][-2:]
    if any(_OFFER.search(s) for s in last):
        return False
    words = plain(text).split()
    return is_backchannel(text) if over_aiden else 0 < len(words) <= 4 and all(w in _NOD for w in words)


def wants_floor(text, spoken, least_words=3):
    """The first words of an utterance, heard while Aiden speaks. Is it an interruption?"""
    words = plain(text).split()
    if not words:
        return False
    need = 1 if words[0] in _OPENER or words[0].startswith('cancel') else min(2, least_words) if words[0] in _ASKING else least_words
    return (len(words) >= need
            and not is_backchannel(text) and not is_echo(text, spoken))


def is_echo(text, spoken):
    """The microphone picked up Aiden's own words: three or more of them, in the same order."""
    words, said = plain(text), plain(spoken)
    return len(words.split()) >= 3 and f' {words} ' in f' {said} '


def join(first, second):
    """Two parts of one request: "Can you explain" + "how rain forms?"."""
    first, second = str(first or '').strip(), str(second or '').strip()
    if not first or not second:
        return first or second
    if is_filler(first):
        return f'{first.rstrip(" .!?,")}, {second}'
    return f'{first} {second}'

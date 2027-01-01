"""Single-user duplex demo: independent receive, floor, thinker and TTS work."""
from __future__ import annotations

import ast
import asyncio
import base64
import hashlib
import hmac
import io
import json
import logging
import math
import operator
import re
import struct
import threading
import time
import wave
from collections import deque
from dataclasses import dataclass, field
from urllib.parse import urlsplit

import numpy as np
import aiohttp
from aiohttp import WSMsgType, web

from avatar_sink import AvatarSink
import harness

LOG = logging.getLogger(__name__)
RATE = 16000
ACCESS_COOKIE = '__Host-aiden_access'
LOGIN = '''<!doctype html><html><head><meta charset="utf-8"><meta name="viewport"
content="width=device-width,initial-scale=1"><title>Aiden · private demo</title></head>
<body style="max-width:36rem;margin:3rem auto;padding:1rem;font:1rem system-ui">
<h1>Aiden · live demo</h1><form method="post" action="/access">
<label>Access code <input type="password" name="code" required autofocus></label>
<button>Open demo</button></form></body></html>'''
PLAYBACK_TAIL = .45
# Filler spoken while a search runs. It is spoken only if the tool is slow, it is
# rotated so it never repeats twice in a row, it backs off after use, and it is
# marked as filler: kept out of the transcript the model sees and out of history.
FILLERS = ('One moment.', 'Let me check that.', 'Checking that now.',
           'One second.', 'Looking that up.', 'Give me a moment.',
           'Just a moment.', 'Hang on a second.')
FILLER_FIRST = 1.2           # speak only if the tool takes longer than this
FILLER_REPEAT = 2.5          # ...and longer again on the turn after a filler
HISTORY_TURNS = 60          # a five-minute conversation is 20-40 short turns
HISTORY_CHARS = 60000       # ~18k tokens: keep the session, compact by epoch
ACK_WORD = r'(?:ok(?:ay)?|(?:m+\s*h+m+|m{2,})|uh\s*huh|yeah|yep|yup|right|sure|thanks|thank you|got it|I see)'
BACKCHANNEL = re.compile(rf'{ACK_WORD}(?:\s+{ACK_WORD})*', re.I)
STOP_REQUEST = re.compile(r'(?:stop|wait|hold on|one second|just a second)', re.I)
BLOCK = re.compile(r'<tool_call>\s*<function=(\w+)>\s*(.*?)\s*</function>\s*</tool_call>', re.S)
PARAM = re.compile(r'<parameter=(\w+)>\s*(.*?)\s*</parameter>', re.S)
WEATHER = re.compile(r'\b(?:weather|forecast|temperature\s+(?:in|for)|chance of rain|will it rain)\b', re.I)
WEATHER_FOLLOWUP = re.compile(
    r'^\s*(?:and (?:in|for)|what about|how about|no[,.]?\s+|ok(?:ay)?[,.]?\s+but\s+)\b', re.I)
STORE_RETURNS = re.compile(
    r'\b(?:returns?|refunds?)\s+(?:policy|rules|window|period)|'
    r'\b(?:store|product|laptop)\s+returns?\b|\b(?:can|may|how (?:do|can)) I return\b|'
    r'\breturns?\s+for\s+(?:a |the )?(?:laptops?|products?|orders?)\b', re.I)
ARITHMETIC = re.compile(r'\b(?:calculate|compute)\b|\d\s*(?:[%+*/×÷−=-]|plus\b|minus\b|times\b)|'
                        r'\b(?:tip|total|percent)\b.*\d|\d.*\b(?:tip|total|percent)\b', re.I)
WEB_PREFIX = re.compile(r'^\s*(?:please\s+)?(?:/search\s+|(?:search|check) (?:the )?(?:web|internet)\b|'
                        r'search online\b|look up online\b|find online\b|google\b)\s*(?:for\s+)?', re.I)
SEARCH_VERB = re.compile(r'\b(?:search|look\s*up|find|check|google|browse)\b', re.I)
SEARCH_NOUN = re.compile(r'\b(?:web|net|internet|online)\b', re.I)
# A bare imperative search verb is already an explicit request: "search up the movie
# obsession", "search for X", "look up X", "google X". These used to need a web noun,
# and when the noun was missing no tool was offered, so the no-tool prompt made Aiden
# answer "I can't search". Missing the verb is far worse than an extra search.
SEARCH_IMPERATIVE = re.compile(
    r'^\s*(?:(?:ok(?:ay)?|now|hey|please|so|and|but|um+|uh+)[,.]?\s+)*'
    r'(?:search|look\s*up|google|browse|find\s+out)\b', re.I)
# ...but "search results", "search history" name a thing, they are not requests.
SEARCH_META = re.compile(r'^\s*(?:results?|history|bar|box|engine|settings?|terms?)\b', re.I)
SEARCH_FILLER = re.compile(r'^\s*(?:(?:up|around|for|about|on|at|of|the|a|an|'
                           r'web|net|internet|online|please)\s+)+', re.I)
# "and ethereum?" names a new subject and still needs a fresh lookup; without this
# the model reuses the previous turn's number and calls it the new subject.
FOLLOWUP = re.compile(r'^\s*(?:and|no|nope|yes|yeah|sorry|actually|'
                      r'what\s+about|how\s+about|also|plus)\b', re.I)
# Questions about the conversation itself must never spend a search.
# Social chit-chat about anyone's day, and rhetorical weather comments, are conversation,
# not lookups. "how has your day been so far" used to force a web search (question word +
# time deictic) and "nice weather we're having" used to call get_weather.
SMALL_TALK = re.compile(
    r"\b(?:how\s+(?:are\s+(?:you|things|you\s+doing)|is\s+it\s+going|"
    r"is\s+your\s+(?:day|morning|evening|week|weekend)|"
    r"was\s+your\s+(?:day|morning|evening|week|weekend)|have\s+you\s+been)|"
    r"how'?s\s+(?:it\s+going|things|everything|"
    r"your\s+(?:day|morning|evening|week|weekend))|"
    r"ha(?:s|ve)\s+your\s+(?:day|morning|evening|week|weekend)\s+been|"
    r"what\s+have\s+you\s+been\s+up\s+to|been\s+up\s+to|"
    r"(?:nice|lovely|beautiful|gorgeous|pleasant|great)\s+"
    r"(?:weather|day|morning|evening|afternoon)|"
    r"weather\s+we'?re\s+having)\b", re.I)
# A named place turns a weather comment into a weather request ("nice weather in berlin
# today?" still calls the tool); without one it stays rhetorical.
WEATHER_PLACE = re.compile(r'\bin\s+(?!the\b|a\b)[a-z]+', re.I)
# Anything that names the docs is a search_local_docs request. The web-search imperative
# used to grab "search the docs for the refund policy" first, and the docs branch only
# matched returns phrasings - so "shipping terms in the product docs" offered nothing.
DOCS_MENTION = re.compile(
    r'\b(?:docs?|documentation|manual|user\s+guide|knowledge\s+base)\b', re.I)
META_TALK = re.compile(r'\b(?:what\s+did\s+i\s+(?:ask|say)|what\s+am\s+i\s+asking|'
                       r'my\s+(?:first|last|previous|original)\s+(?:question|request)|'
                       r'you\s+(?:said|told|mentioned))\b', re.I)
# A question about a value that changes (score, race, price) needs the web even
# when the user does not say "search" or name a fresh-fact noun.
LIVE_QUESTION = re.compile(r'^\s*(?:(?:ok(?:ay)?|so|and|but|now|hey)[,.]?\s+)*'
                           r'(?:who|what|when|where|which|how|is|are|was|were|did|does|do|'
                           r'will|would|can|could|should)\b', re.I)
TIME_DEICTIC = re.compile(r'\b(?:today|tonight|tomorrow|yesterday|'
                          r'last\s+(?:night|week|weekend|month|season)|'
                          r'this\s+(?:week|weekend|month|year|season)|latest|newest|'
                          r'current(?:ly)?|right\s+now|at\s+the\s+moment|'
                          r'recent(?:ly)?|upcoming|so\s+far)\b', re.I)
# Words that make a 1-3 word utterance a reaction, not a subject to look up.
FILLER_WORDS = frozenset('''that this it its is was are were be the a an great good nice
cool ok okay right yes no thanks thank you wow amazing interesting really sure ha haha
hmm mm oh ah'''.split())
# Words that carry no subject of their own: "just say what the current price is" is the
# previous question again, and searching the literal sentence returns dictionary pages.
ELLIPTICAL = frozenset('''just please now ok okay so and but say tell me us give show what is are
was were the a an current currently exactly actually again number figure amount price cost
value rate it its that this there about more state repeat quote read out'''.split())
# Leading conversational scaffolding stripped from a query before it reaches Tavily.
QUERY_LEAD = re.compile(
    r'^(?:(?:ok(?:ay)?|now|so|and|hey|please|um+|uh+|well|'
    r'no|nope|yes|yeah|yep|right|correct|sorry|actually)[,.]?\s+|'
    r'tell\s+me\s+(?:about|of|the)?\s*|what\s+about\s+|how\s+about\s+|'
    r'(?:do|can|could|would|will)\s+you\s+(?:tell|know|find)\s+|'
    r'i\s+(?:want|need)\s+to\s+know\s+(?:about\s+)?|'
    r'i\s+(?:meant|mean|said)\s+|make\s+that\s+|'
    r'(?:search|look\s*up|google|browse)\s+(?:the\s+)?(?:web|net|internet|online)?\s*)+', re.I)
# Values that change during the day: ask for today's, or Tavily returns stale pages
# (a bitcoin query once mixed values weeks apart, and an ethereum one 1,387-2,066).
LIVE_TERMS = re.compile(r'\b(?:price|prices|rate|rates|score|news|market|'
                        r'forecast|weather|salary|cost)\b', re.I)
FRESH_EXTRA = re.compile(r'\b(?:stock|share)\s+prices?\b|\bstocks?\b|\bshare\s+prices?\b|'
                         r'\bexchange\s+rates?\b|\bworld\s+cup\b|'
                         r'\bprices?\s+(?:of|for)\b|\bhow\s+much\s+is\b|'
                         r'\belections?\b|\bbreaking\s+news\b|\bcurrent\s+(?:price|value)\b|'
                         r'\b(?:dow\s+jones|nasdaq|s&p\s*500)\b', re.I)
FRESH_INFO = re.compile(r'\b(?:latest (?:news|updates?|price|version)|current (?:price|exchange rate|weather)|'
                        r'(?:price|exchange rate|news) (?:now|today)|announced today)\b', re.I)
REFERENCE = re.compile(r'\b(?:it|that|this|there|its|their|the same|both)\b', re.I)
NO_WEB = re.compile(r"\b(?:(?:do not|don['’]t|no)\s+(?:new\s+)?(?:search|look up|use the web)|"
                    r'without (?:searching|looking it up))\b', re.I)


def utterance_text(text):
    words = ' '.join(re.findall(r"[^\W_]+(?:['’][^\W_]+)?", text.lower()))
    return re.sub(r'\bo k\b', 'ok', words)


def is_backchannel(text):
    return BACKCHANNEL.fullmatch(utterance_text(text)) is not None


def confirms_interruption(text):
    """Require lexical evidence before turning a speculative YIELD into a stop."""
    normalized = utterance_text(text)
    if STOP_REQUEST.fullmatch(normalized):
        return True
    if not normalized or BACKCHANNEL.fullmatch(normalized):
        return False
    content = re.sub(rf'^(?:{ACK_WORD}\s+)+', '', normalized, flags=re.I)
    return len(content.split()) >= 2 and content.split()[-1] not in ('but', 'and', 'so')


def _norm_words(text):
    return ' '.join(re.findall(r"[a-z0-9']+", text.lower()))


def split_lead(text, max_words=8):
    """Short first clause: TTS cost scales with audio length, so a ~1 s lead-in
    gets the avatar moving while the rest of the sentence synthesises."""
    words = text.split()
    if len(words) <= max_words:
        return text, ''
    cut = text.find(',')
    if 0 < cut < len(text) - 1 and len(text[:cut].split()) <= max_words:
        return text[:cut + 1].strip(), text[cut + 1:].strip()
    return ' '.join(words[:max_words]), ' '.join(words[max_words:])


def clean_query(text, limit=256):
    """Strip spoken scaffolding so the search box gets the topic, not the sentence."""
    query = text.strip(' .,:?!')
    for _ in range(4):
        stripped = QUERY_LEAD.sub('', query, count=1).strip(' .,:?!')
        if stripped == query:
            break
        query = stripped
    return query[:limit].strip()


def _previous_turn_used_tool(history):
    """True when the most recent turn already ran a tool."""
    for m in reversed(history):
        if m.get('role') == 'tool':
            return True
        if m.get('role') == 'user':
            return False
    return False


def query_from_envelope(content: str) -> str:
    """The query out of a tool envelope header.

    Tool content is a text envelope (`[web_search | query=... | fetched ... | fresh]`),
    NOT JSON.  Parsing it as JSON is why the follow-up chain silently stopped working
    and "what about ethereum" produced no query at all.
    """
    head = (content or '').split('\n')[0]
    m = re.search(r'\b(?:query|q)=("?)([^|"]+?)\1\s*(?:\||$)', head)
    if m:
        return m.group(2).strip()[:115]
    return ''


def _previous_query(history):
    """The query string of the last search, so a pronoun can be resolved against it."""
    for m in harness.flat_messages(history):
        if m.get('role') == 'tool':
            query = query_from_envelope(m.get('content') or '')
            if query:
                return query
    return ''


def _topic_query(text, history):
    query = clean_query(text)
    if not query:
        return ''
    if REFERENCE.search(query):
        topic = _previous_query(history)
        if topic and topic.lower() not in query.lower():
            return f'{query} — topic: {topic}'[:256]
    if LIVE_TERMS.search(query) and not TIME_DEICTIC.search(query):
        query = f'{query} today'
    return query[:256]


def _subject_words(text):
    return [w for w in (x.strip('.,!?;:').lower() for x in text.split())
            if w and w not in ELLIPTICAL]


VALUE_WORDS = re.compile(r'\b(?:price|prices|cost|costs|rate|rates|worth|value|score|'
                         r'quote|market cap)\b', re.I)
SUBJECT_STOP = re.compile(
    r'\b(?:price|prices|cost|costs|rate|rates|worth|value|score|quote|current(?:ly)?|'
    r'now|today|tonight|latest|live|realtime|real|time|again|please|the|a|an|of|for|is|'
    r'are|was|were|what|whats|what\'s|how|much|about|towards|its|it|that|this|tell|me|'
    r'give|and|no|yes|sorry|actually)\b', re.I)


# Words that are never the *subject* of a lookup. Without this, "thank you" became the
# topic and every later query inherited it ("thank you price today").
CHIT_CHAT = frozenset('''thank thanks you hello hi hey yourself myself stop wait whatever
okay ok sure great nice bye goodbye please the a an and but so now yes no yeah nope
right correct sorry actually really very much good morning evening night'''.split())


def search_subject(text):
    """The item a query is about: 'What is the price of Bitcoin?' -> 'bitcoin'."""
    q = clean_query(text)
    q = SUBJECT_STOP.sub(' ', q)
    words = [w for w in re.findall(r"[A-Za-z0-9][\w'-]*", q)][:4]
    words = [w for w in words if w.lower() not in CHIT_CHAT]
    return ' '.join(words).strip()


def search_aspect(text, previous=None):
    """The value being asked for: price / weather / news / score, else the previous."""
    if WEATHER.search(text or ''):
        return 'weather'
    if VALUE_WORDS.search(text or ''):
        return 'price'
    if re.search(r'\bnews\b', text or '', re.I):
        return 'news'
    if re.search(r'\bscore\b', text or '', re.I):
        return 'score'
    return previous


def _last_tool_query(history, user_turns=2):
    """The last search query if it happened within the last `user_turns` user turns.

    The old rule only looked at the immediately preceding turn, so one non-tool turn
    broke the chain: "ethereum" (searched) -> chit-chat -> "bitcoin's price today" got
    no tool at all and the model had to answer without a fresh result.
    """
    seen = 0
    for m in reversed(history):
        if m.get('role') == 'user':
            seen += 1
            if seen > user_turns:
                return ''
        elif m.get('role') == 'tool':
            q = query_from_envelope(m.get('content') or '')
            if q:
                return q
    return ''


def followup_search(text, history):
    """A short follow-up inherits the previous lookup instead of reusing its numbers.

    "the price of bitcoin" then "and ethereum?" must search ethereum. Otherwise the
    model answers with bitcoin's price and presents it as ethereum.
    """
    recent = _last_tool_query(history, 2) if history else ''
    if not recent:
        return None
    if (WEATHER.search(text) or META_TALK.search(text) or NO_WEB.search(text)
            or SMALL_TALK.search(text)):
        return None
    content = [w for w in _subject_words(text) if w not in CHIT_CHAT]
    if not content:
        # Every content word is chit-chat ("hello you", "stop stop", "between"):
        # inheriting the last lookup here is what produced "hello you price today".
        return None
    if not _subject_words(text):
        # No subject of its own: repeat the previous lookup instead of searching
        # "what is the current price" and answering from dictionary pages.
        return recent[:256]
    words = text.split()
    # a bare one-word utterance with no follow-up marker is a fragment, not a lookup
    if len(words) <= 1 and not FOLLOWUP.match(text) and not REFERENCE.search(text):
        return None
    if not (FOLLOWUP.match(text) or len(words) <= 3
            or (REFERENCE.search(text) and len(words) <= 8)):
        return None
    if len(words) <= 3 and all(w.strip('.,!?;:').lower() in FILLER_WORDS for w in words):
        return None
    query = _topic_query(text, history)
    if not query or SEARCH_META.match(query):
        return None
    if not (VALUE_WORDS.search(query) or WEATHER.search(query) or LIVE_TERMS.search(query)):
        aspect = search_aspect(recent)          # 'price' from "bitcoin price today"
        if aspect and aspect.lower() not in query.lower():
            query = f'{query} {aspect} today'
    return query


def requested_search(text, history=()):
    """Return a query for explicit searches and narrowly recognized fresh facts.

    Deliberately tolerant about phrasing: people say "Now, we'll search the web
    for X", "search the net for X", "look up X online", "search up X". Missing the
    verb phrase is worse than an extra search, because the fallback prompt then
    refuses the request outright.
    """
    if NO_WEB.search(text):
        return None
    # The docs tool owns docs requests unless the user explicitly said the web.
    if DOCS_MENTION.search(text) and not SEARCH_NOUN.search(text):
        return None
    # Before any keyword rule: an utterance with no subject of its own ("just say what
    # the current price is") is the previous question again, and must reuse its query
    # instead of sending the literal sentence to the search engine.
    if (history and _previous_turn_used_tool(history) and not _subject_words(text)
            and not WEATHER.search(text) and not META_TALK.search(text)
            and not SMALL_TALK.search(text)):
        previous = _previous_query(history)
        if previous:
            return previous[:256]
    verb = SEARCH_VERB.search(text)
    if verb and SEARCH_NOUN.search(text[verb.end():]):
        tail = text[verb.end():]
        m = re.search(r'\bfor\b\s*(.+)', tail, re.I)
        query = m.group(1) if m else SEARCH_NOUN.sub(' ', tail)
        query = query.strip(' .,:?!')
        if not query:
            query = next((x['content'] for x in reversed(history)
                          if x['role'] == 'user'), '')
        return query[:256].strip() or None
    bare = SEARCH_IMPERATIVE.match(text)
    if bare:
        rest = text[bare.end():].strip(' .,:?!')
        if rest and not SEARCH_META.match(rest):
            query = SEARCH_FILLER.sub('', rest).strip(' .,:?!')
            if query:
                return clean_query(query)
    if FRESH_EXTRA.search(text) or FRESH_INFO.search(text):
        # "Now tell me about stocks." is a request for current facts but carries no
        # URL-shaped query, so it still needs the pronoun/topic resolution below.
        query = clean_query(text)
    else:
        if (LIVE_QUESTION.match(text) and TIME_DEICTIC.search(text)
                and not META_TALK.search(text) and not WEATHER.search(text)
                and not SMALL_TALK.search(text)):
            # "What's the latest NBA score?" must search, not produce a plausible number.
            return _topic_query(text, history) or None
        # An elliptical value question about a named subject: "bitcoin's price today",
        # "the score". These carry no question word and no "price of", so the old rules
        # offered nothing and the model had to answer from memory.
        if (VALUE_WORDS.search(text) and _subject_words(text)
                and (TIME_DEICTIC.search(text) or len(text.split()) <= 4)):
            return _topic_query(text, history) or clean_query(text)
        match = WEB_PREFIX.match(text)
        if not match:
            return followup_search(text, history)
        query = clean_query(text[match.end():].strip(' :?.'))
    if REFERENCE.search(query) and len(query.split()) <= 8:
        # Use only the immediately preceding user topic, never the whole history.
        topic = next((m['content'] for m in reversed(history) if m['role'] == 'user'), '')
        if topic and not WEB_PREFIX.fullmatch(topic):
            query = f'{query} — topic: {clean_query(topic)[:115]}'
    return query[:256].strip() or None


# Function words that are never the topic of a search on their own. "between" used to
# reach Tavily as a whole query; "ethereum" must not be blocked with it.
QUERY_STOP = frozenset('''between about with from into over under than then because while
after before during through against without within across along around'''.split())


def query_is_sane(q):
    """Reject a query with no content word at all; length alone is not the test."""
    words = [w.strip('.,!?;:\'"').lower() for w in (q or '').split()]
    content = [w for w in words if w and w not in CHIT_CHAT and w not in QUERY_STOP
               and w not in FILLER_WORDS and w not in ELLIPTICAL]
    return bool(content)


def tools_for_turn(tools, text, history=()):
    """Offer only native tools relevant to the latest utterance."""
    query = requested_search(text, history)
    if query and query_is_sane(query):
        # A value fetched seconds ago is still current: answer from it instead of
        # searching again. An explicit request to search always bypasses the cache.
        explicit = bool(WEB_PREFIX.match(text) or SEARCH_IMPERATIVE.match(text)
                        or (SEARCH_VERB.search(text) and SEARCH_NOUN.search(text)))
        if explicit or not harness.fresh_match(history, text):
            web = [t for t in tools if t['function']['name'] == 'web_search']
            if web:
                return web
    wanted = set()
    previous = next((m['content'] for m in reversed(history) if m['role'] == 'user'), '')
    weather_followup = (WEATHER.search(previous) and WEATHER_FOLLOWUP.match(text)
                        and len(text.split()) <= 7 and not STORE_RETURNS.search(text)
                        and not ARITHMETIC.search(text))
    weather_request = WEATHER.search(text) and not (
        SMALL_TALK.search(text) and not WEATHER_PLACE.search(text))
    if weather_followup or weather_request:
        wanted.add('get_weather')
    if STORE_RETURNS.search(text) or DOCS_MENTION.search(text):
        wanted.add('search_local_docs')
    if ARITHMETIC.search(text):
        wanted.add('calculate')
    return [t for t in tools if t['function']['name'] in wanted]


class PublicSpeech:
    """Never send markup or reasoning to TTS, even across token boundaries."""

    def __init__(self):
        self.offset = 0

    @staticmethod
    def public(raw):
        raw = re.sub(r'^\s*<think>.*?</think>\s*', '', raw, flags=re.S)
        return raw.split('<', 1)[0]

    @staticmethod
    def in_tool(raw):
        return raw.rfind('<tool_call>') > raw.rfind('</tool_call>')

    def feed(self, raw, final=False):
        text = self.public(raw)
        out = []
        while rest := text[self.offset:]:
            # Wait for following whitespace so decimal points do not split numbers.
            boundary = re.search(r'[.!?](?=\s)|[,;](?=\s)', rest)
            end = boundary.end() if boundary and boundary.end() >= 18 else 0
            if not end:
                phrase = re.search(r'[.!?](?=\s)', rest[18:])
                end = 18 + phrase.end() if phrase else 0
            if not end and len(rest) > 75:
                end = rest.rfind(' ', 24, 76)
            if end <= 0 and (final or text != raw and '<tool_call>' in raw):
                end = len(rest)
            if end <= 0:
                break
            if rest[:end].strip():
                out.append(rest[:end].strip())
            self.offset += end
        return out


def compact_search(result):
    """Flat, small web result: the answer plus two source lines and short excerpts."""
    if not isinstance(result, dict) or result.get('status') != 'ok':
        return result
    out = {'status': 'ok', 'answer': str(result.get('answer') or '')[:320]}
    rows = [r for r in (result.get('results') or []) if isinstance(r, dict)][:2]
    out['sources'] = len(result.get('results') or [])
    for i, row in enumerate(rows, 1):
        host = ''
        try:
            host = urlsplit(str(row.get('url') or '')).hostname or ''
        except ValueError:
            pass
        out[f'source_{i}'] = f'{host} — {str(row.get("title") or "")[:70]}'
        out[f'excerpt_{i}'] = str(row.get('excerpt') or '')[:170]
    return out


def tool_calls(raw, tools):
    schema = {t['function']['name']: t['function']['parameters'] for t in tools}
    tail = re.sub(r'^\s*<think>.*?</think>\s*', '', raw, flags=re.S)
    if '<' not in tail:
        return []
    tail = tail[tail.index('<'):].strip()
    calls = []
    while tail:
        match = BLOCK.match(tail)
        if not match:
            raise ValueError('Incomplete or invalid tool block; nothing executed')
        name, body = match.groups()
        args = {}
        while body:
            arg = PARAM.match(body)
            if not arg or arg[1] in args or not 0 < len(arg[2].strip()) <= 256 or '<' in arg[2]:
                raise ValueError('Invalid tool arguments; nothing executed')
            args[arg[1]] = arg[2].strip()
            body = body[arg.end():].strip()
        spec = schema.get(name, {})
        if name == 'get_weather' and 'date' in spec.get('properties', {}):
            args.setdefault('date', 'today')
        if not spec or not set(spec.get('required', ())) <= args.keys() <= spec['properties'].keys():
            raise ValueError('Unknown tool or invalid arguments; nothing executed')
        calls.append({'type': 'function', 'function': {'name': name, 'arguments': args}})
        if len(calls) > 4:
            raise ValueError('Too many calls; nothing executed')
        tail = tail[match.end():].strip()
    return calls


def demo_tool(call):
    name, args = call['function']['name'], call['function']['arguments']
    if name == 'get_weather':
        k = hashlib.sha256(args['city'].lower().encode()).digest()[0]
        return {'status': 'ok', 'mock': True, **args, 'condition': 'partly cloudy',
                'temperature_c': 10 + k % 15, 'precipitation_chance_percent': 20 + k % 20,
                'wind_kph': 8 + k % 12}
    if name == 'search_local_docs':
        if not STORE_RETURNS.search(args['query']):
            return {'status': 'no_match', 'mock': True,
                    'message': 'No matching store-return document.'}
        return {'status': 'ok', 'mock': True, **args,
                'policy': 'Returns are accepted within 30 days with the original receipt.'}
    if name == 'calculate':
        ops = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
               ast.Div: operator.truediv, ast.Mod: operator.mod, ast.Pow: operator.pow}

        def number(node, depth=0):
            if depth > 12:
                raise ValueError('expression too deep')
            if isinstance(node, ast.Constant) and type(node.value) in (int, float):
                v = float(node.value)
            elif isinstance(node, ast.UnaryOp) and type(node.op) in (ast.UAdd, ast.USub):
                v = number(node.operand, depth + 1) * (-1 if isinstance(node.op, ast.USub) else 1)
            elif isinstance(node, ast.BinOp) and type(node.op) in ops:
                x, y = number(node.left, depth + 1), number(node.right, depth + 1)
                if isinstance(node.op, ast.Pow) and (abs(y) > 10 or x < 0 and not y.is_integer()):
                    raise ValueError('power out of range')
                v = ops[type(node.op)](x, y)
            else:
                raise ValueError('not arithmetic')
            if not math.isfinite(v) or abs(v) > 1e15:
                raise ValueError('number out of range')
            return v

        try:
            expr = args['expression'].replace('×', '*').replace('÷', '/')
            result = number(ast.parse(expr, mode='eval').body)
            return {'status': 'ok', 'expression': args['expression'], 'result': result}
        except (ValueError, SyntaxError, ArithmeticError):
            return {'status': 'error', 'message': 'Unsupported arithmetic expression.'}
    return {'status': 'error', 'message': 'Tool not available in this demo.'}


def audio_payload(pcm, op):
    f = io.BytesIO()
    with wave.open(f, 'wb') as w:
        w.setparams((1, 2, RATE, 0, 'NONE', 'not compressed'))
        w.writeframes(pcm)
    return {'op': op, 'wav_b64': base64.b64encode(f.getvalue()).decode()}


@dataclass
class Prompt:
    events: list
    history: list = field(default_factory=list)
    played: str = ''
    tools_ctx: list = field(default_factory=list)
    available_tools: list | None = None
    memory: str | None = None
    location: str | None = None
    harness_note: str | None = None
    ctx: str | None = None


@dataclass
class Reply:
    epoch: int
    text: str
    ctx: str = ''               # frozen at turn start so history bytes never move
    cancelled: threading.Event = field(default_factory=threading.Event)
    speech: asyncio.Queue = field(default_factory=asyncio.Queue)
    chunks: dict = field(default_factory=dict)
    heard: dict = field(default_factory=dict)
    playing: set = field(default_factory=set)
    playback: asyncio.Event = field(default_factory=asyncio.Event)
    messages: list = field(default_factory=list)
    holding: bool = False
    generated: bool = False
    task: asyncio.Task | None = None
    filler: str = ''
    filler_seqs: set = field(default_factory=set)
    draft: str = ''

    @property
    def played(self):
        # Filler was spoken but is not part of what the reply *said*; keeping it out
        # of history is what stopped the model from repeating "I'll check the web".
        return ' '.join(self.heard[k] for k in sorted(self.heard)
                        if k not in self.filler_seqs)


@dataclass
class MicTurn:
    onset_at: float
    overlap: Reply | None
    prosody_control: str | None = None
    checks: int = 0
    floor_job: asyncio.Task | None = None


class Connection:
    def __init__(self, demo, ws):
        self.demo, self.ws = demo, ws
        # One demo, one conversation: reuse the session's history/memory/archive and
        # topic so a reconnect resumes instead of forgetting (harness doc 8.5).
        state = getattr(demo, 'session', None)
        self.state = state
        self.history = state['history'] if state else deque()
        self.memory = state.get('memory') if state else None   # [B] compaction summary
        self.archive = state['archive'] if state else []       # recall_conversation
        self.topic_subject = state.get('subject') if state else None
        self.topic_aspect = state.get('aspect') if state else None
        self.last_filler = None     # rotate, never repeat back-to-back
        self.filler_turn = -99      # the turn that last spoke a filler
        self.filler_idx = -1
        self.epoch, self.reply = 0, None
        self.pre = deque(maxlen=6)
        self.pcm, self.quiet, self.voiced = bytearray(), 0, 0
        self.mic: MicTurn | None = None
        self.recent_playback: tuple[float, Reply] | None = None
        self.input_jobs = set()
        self.input_clear = asyncio.Event()
        self.input_clear.set()
        self.end_lock = asyncio.Lock()
        self.send_lock = asyncio.Lock()
        self.asr_revision = 0
        self.finishing = set()

    async def send(self, kind, **payload):
        if not self.ws.closed:
            async with self.send_lock:
                await self.ws.send_json({'type': kind, **payload})

    async def send_raw(self, data: bytes):
        if not self.ws.closed:
            async with self.send_lock:
                await self.ws.send_bytes(data)

    def spawn(self, coro):
        async def observe():
            try:
                await coro
            except asyncio.CancelledError:
                raise
            except Exception:
                LOG.exception('Live demo task failed')
                await self.send('error', message='A live worker failed. Check the server log.')
        task = asyncio.create_task(observe())
        self.finishing.add(task)
        task.add_done_callback(self.finishing.discard)
        return task

    async def cancel(self, reason):
        r = self.reply
        if not r:
            return
        if r.playing:
            self.recent_playback = (time.monotonic(), r)
        r.cancelled.set()
        if r.task:
            r.task.cancel()
        turn = [{'role': 'user', 'content': (((r.ctx + '\n') if r.ctx else '') + r.text)
                 .replace('<', '‹').replace('>', '›')}]
        # An interrupted reply must keep what it already learned. Dropping the tool
        # messages here left the next turn blind to a search it had just run, so
        # "now just state the price" went out with no tool and no figure.
        stored = [m for m in r.messages if not (m.get('content') or '').startswith('<harness>')]
        turn.extend({**m, 'content': ''} if m.get('tool_calls') else m for m in stored)
        if r.played or r.draft:
            # Barge-in marker is permanent history (doc 5.4). Store the full drafted
            # answer (not just the heard prefix) so an interruption does not erase what
            # the model had just worked out; the marker says the user did not hear it.
            turn.append({'role': 'assistant',
                         'content': harness.interrupted(r.draft or r.played)})
        self.history.append(turn)
        self.reply = None
        await self.send('cancel', epoch=r.epoch, reason=reason)
        await self.send('state', state='listening')

    def search_query(self, text, history):
        """Compose the query from topic + aspect, so follow-ups keep their subject.

        "about ethereum" and "towards its price" used to be sent literally: the first
        returned Ethereum *definitions* and the second returned **gold** prices.
        """
        if NO_WEB.search(text) or META_TALK.search(text) or SMALL_TALK.search(text):
            return None
        q = requested_search(text, history)
        subject = search_subject(text)
        aspect = search_aspect(text, self.topic_aspect)
        asked_value = bool(VALUE_WORDS.search(text)) or bool(WEATHER.search(text))
        is_question = re.match(r'^\s*(?:who|what|when|where|which|how|why)\b', text, re.I)
        short = subject and len(text.split()) <= 4 and not is_question
        if q is None and not (asked_value or short):
            return None
        # Only a real information request may move the topic. A chit-chat turn used to
        # set topic_subject and poison every later query ("hello you weather today").
        if (q is not None or asked_value) and subject:
            self.topic_subject = subject
        if (q is not None or asked_value) and aspect:
            self.topic_aspect = aspect
        if self.state is not None:
            self.state['subject'] = self.topic_subject
            self.state['aspect'] = self.topic_aspect
        # A complete query already carries its subject and aspect; composing on top of it
        # produced "weather in tokyo tomorrow weather today". Compose only when the
        # utterance is elliptical and produced no query of its own.
        if q is not None:
            return q
        if WEATHER.search(text):
            return None            # get_weather carries its own city and date
        if self.topic_subject and (asked_value or short):
            return f'{self.topic_subject} {self.topic_aspect or "price"} today'.lower()[:256]
        return None

    def next_filler(self):
        """Rotate filler phrases so two consecutive turns never sound the same."""
        self.filler_idx = (self.filler_idx + 1) % len(FILLERS)
        return FILLERS[self.filler_idx]

    async def begin(self, text, words=(), *, reason='new request'):
        # If the floor lane is being (re)loaded, let it finish first: a concurrent model
        # load blocks the brain's prefill inside cudaMalloc and the turn never starts.
        boot = getattr(self.demo, 'duplex_task', None)
        if boot is not None and not boot.done():
            try:
                await asyncio.wait_for(asyncio.shield(boot), 150)
            except (asyncio.TimeoutError, Exception):
                pass
        await self.cancel(reason)
        # A new user message ends the previous turn: rewrite only that turn's tool
        # envelopes to STALE. Older turns are already STALE and byte-identical, so
        # the prefix up to here still caches (harness doc 4.4).
        if self.history:
            self.history[-1] = harness.compact_turn(self.history[-1])
        self.epoch += 1
        r = self.reply = Reply(self.epoch, text)
        # Freeze [D]'s dynamic header once, at turn start. Rendering a fresh timestamp
        # per request (or per retry) changes the bytes of an earlier turn and moves the
        # prefix-cache hit back to that point.
        fresh = harness.fresh_match(self.history, text)
        note = '; '.join(x for x in (harness.reuse_note(fresh),
                                     'answer in at most two short sentences') if x)
        r.ctx = harness.ctx_block(note=note)
        await self.send('state', state='thinking', epoch=r.epoch)
        events = [{'text': w['w'], 'vec': w.get('vec_b64')} for w in words]
        r.task = self.spawn(self.generate(r, events or [{'text': text}]))

    def history_messages(self):
        """Most recent turns that fit the budget, oldest dropped first.

        A fixed 6-turn deque made the model forget the start of any real
        conversation. The window is large; this cap is what should bound it.
        """
        turns, size = [], 0
        for turn in reversed(self.history):
            tsize = sum(len(m.get('content') or '') for m in turn)
            if turns and (len(turns) >= HISTORY_TURNS or size + tsize > HISTORY_CHARS):
                break
            turns.append(turn)
            size += tsize
        return [m for turn in reversed(turns) for m in turn]

    async def generate(self, r, events):
        loop = asyncio.get_running_loop()
        queue = asyncio.Queue()

        def emit(kind, **payload):
            loop.call_soon_threadsafe(queue.put_nowait, (kind, payload))

        audio = self.spawn(self.speak(r))
        public = []
        ack_norm = ''
        seen = set()
        history = self.history_messages()
        available = tools_for_turn(self.demo.brain.tools, r.text, history)
        all_tools = self.demo.brain.tools or []
        ctx_note = None
        try:
            search_query = self.search_query(r.text, history)
            if search_query:
                print(f'[search {r.epoch}] q={search_query!r} offered='
                      f'{[t["function"]["name"] for t in available]}', flush=True)
            if not available and search_query and query_is_sane(search_query):
                lane = getattr(self.demo.duplex, 'state', None) or {}
                peak = float(lane.get('action_max') or 0.0)
                if peak >= 0.70:
                    web = [t for t in all_tools
                           if t['function']['name'] == 'web_search']
                    if web:
                        available = web
                        print(f'[duplex] offered web_search from audio '
                              f'(action={peak:.2f} name={lane.get("name")})', flush=True)
            if search_query and any(t['function']['name'] == 'web_search' for t in available):
                call = {'type': 'function', 'function': {'name': 'web_search',
                                                         'arguments': {'query': search_query}}}
                # Speak filler only if the lookup is actually slow, and only rotate
                # through it: the old unconditional "I'll check the web." was spoken on
                # every turn and ended up in history, so the model started repeating it.
                task = asyncio.create_task(self.resolve_tools(r, [call]))
                print(f'[tool {r.epoch}] start q={search_query!r}', flush=True)
                limit = FILLER_REPEAT if (r.epoch - self.filler_turn) <= 1 else FILLER_FIRST
                try:
                    results = await asyncio.wait_for(asyncio.shield(task), limit)
                except asyncio.TimeoutError:
                    r.filler = self.next_filler()
                    r.speech.put_nowait(r.filler)
                    self.last_filler = r.filler
                    self.filler_turn = r.epoch
                    results = await task
                if results is None:
                    return
                # Tools stay offered so [A] (system + tools) never changes; the <ctx>
                # note is what stops a second lookup in this turn.
                available = []
                ctx_note = ('the web search for this turn has already run and its sources '
                            'follow; answer from them in plain spoken English and do not '
                            'call a tool')
                if results[0]['status'] != 'ok':
                    notice = 'I couldn’t verify that with web search right now.'
                    public.append(notice)
                    r.speech.put_nowait(notice)
                    await self.complete(r, audio, public)
                    return
            for attempt in range(3):
                # A round that already has tool results must not speak its draft before
                # the grounding check (doc 5.3): buffer its clauses.
                gated = bool(r.messages)
                held = []
                print(f'[prompt {r.epoch}] history_msgs={len(history)} '
                      f'chars={sum(len(m.get("content") or "") for m in history)} '
                      f'tools_ctx={len(r.messages)} note={bool(ctx_note)}', flush=True)
                prompt = Prompt(events, history, tools_ctx=list(r.messages),
                                available_tools=available, memory=self.memory,
                                location=getattr(self.demo, 'location', None),
                                harness_note=ctx_note, ctx=r.ctx)

                async def inference():
                    try:
                        return await asyncio.to_thread(self.demo.brain.turn, prompt, emit, r.cancelled)
                    finally:
                        queue.put_nowait((None, {}))

                task = asyncio.create_task(inference())
                round_pub = []
                try:
                    while True:
                        kind, payload = await queue.get()
                        if kind is None:
                            break
                        if kind == 'sentence':
                            text = payload['text']
                            if not round_pub and not public and self.demo.avatar:
                                head, tail = split_lead(text)
                                if tail:
                                    if gated:
                                        held.extend([head, tail])
                                    else:
                                        r.speech.put_nowait(harness.normalize_for_speech(head))
                                        r.speech.put_nowait(harness.normalize_for_speech(tail))
                                    round_pub.append(text)
                                    continue
                            round_pub.append(text)
                            if gated:
                                held.append(text)
                            else:
                                r.speech.put_nowait(harness.normalize_for_speech(text))
                        else:
                            await self.send(kind, epoch=r.epoch, **payload)
                    raw = await task
                    print(f'[turn {r.epoch}] inference done chars={len(raw)}', flush=True)
                finally:
                    if not task.done():
                        task.cancel()
                try:
                    calls = tool_calls(raw, all_tools)
                except ValueError as exc:
                    await self.send('error', message=str(exc))
                    message = 'I couldn’t complete that lookup. Could you rephrase the request?'
                    public.append(message)
                    r.speech.put_nowait(message)
                    break
                if calls:
                    if gated:
                        held.clear()          # this round was a tool round after all
                    keys = [json.dumps(c, sort_keys=True) for c in calls]
                    if attempt == 2 or len(set(keys)) != len(keys) or seen.intersection(keys):
                        await self.send('error', message='Repeated tool call suppressed.')
                        break
                    seen.update(keys)
                    if await self.resolve_tools(r, calls) is None:
                        return
                    available = all_tools     # after the first round, always auto
                    ctx_note = None
                    if any(c['function']['name'] == 'get_weather' for c in calls):
                        notice = 'This is a demo forecast, not live weather.'
                        public.append(notice)
                        r.speech.put_nowait(notice)
                    continue
                # Final answering round: one-shot refusal / ungrounded-number guard.
                # A live-value question must not be answered from memory even when no
                # tool ran; chit-chat facts keep the old gated-only behaviour.
                live_value = bool(LIVE_TERMS.search(r.text) or WEATHER.search(r.text)
                                  or VALUE_WORDS.search(r.text))
                if gated or live_value:
                    fresh = self._fresh_text(r)
                    fix = (harness.guard_refusal(raw)
                           or harness.guard_ungrounded(raw, fresh, user_text=r.text))
                    if fix and attempt < 2:
                        print(f'[guard {r.epoch}] retry: {fix[:60]}', flush=True)
                        r.messages.append({'role': 'user', 'content': fix})
                        queue = asyncio.Queue()
                        continue
                    for clause in held:
                        r.speech.put_nowait(harness.normalize_for_speech(clause))
                # Keep the whole drafted answer on the reply: if the user barges in,
                # the turn is stored from this, so the facts survive the interruption.
                r.draft = raw.strip()
                public.extend(round_pub)
                break
            print(f'[turn {r.epoch}] complete', flush=True)
            await self.complete(r, audio, public)
        finally:
            audio.cancel()

    def _fresh_text(self, r):
        """Everything the answer may legitimately quote: this turn's tool results plus
        any still-fresh cached result (otherwise a cached value looks ungrounded)."""
        out = []
        for m in r.messages:
            if m.get('role') == 'tool':
                c = m.get('content') or ''
                if '| STALE]' in c.split('\n')[0]:
                    continue
                out.append(c)
        for m in harness.flat_messages(self.history):
            if m.get('role') != 'tool':
                continue
            c = m.get('content') or ''
            if '| STALE]' in c.split('\n')[0]:
                continue
            if harness.is_fresh(c):
                out.append(c)
        return '\n'.join(out)

    async def resolve_tools(self, r, calls):
        # A small model sometimes emits the same call twice in one round (parallel
        # duplicates). Running both costs a second search, a second wait and two
        # pending events in the UI for identical data.
        unique, seen_keys = [], set()
        for call in calls:
            key = (call['function']['name'],
                   json.dumps(call['function']['arguments'], sort_keys=True))
            if key not in seen_keys:
                seen_keys.add(key)
                unique.append(call)
        calls = unique
        r.holding = True
        await self.send('state', state='hold', epoch=r.epoch)
        for call in calls:
            f = call['function']
            await self.send('tool', stage='pending', name=f['name'], args=f['arguments'], epoch=r.epoch)

        async def run(call):
            f = call['function']
            if f['name'] == 'web_search' and self.demo.web_search:
                return compact_search(await self.demo.web_search(f['arguments']['query']))
            if f['name'] == 'recall_conversation':
                return {'result': harness.recall(f['arguments'].get('query', ''), self.archive)}
            await asyncio.sleep(self.demo.tool_delay)
            return demo_tool(call)

        results = await asyncio.gather(*(run(c) for c in calls))
        print(f'[tool {r.epoch}] gathered {[x.get("status") for x in results]}', flush=True)
        # If user audio is being resolved, do not let an old result race it.
        print(f'[tool {r.epoch}] waiting input_clear set={self.input_clear.is_set()} '
              f'jobs={len(self.input_jobs)}', flush=True)
        await self.input_clear.wait()
        print(f'[tool {r.epoch}] cleared', flush=True)
        if self.reply is not r:
            return None
        r.messages.append({'role': 'assistant', 'content': r.played if not r.messages else '',
                           'tool_calls': calls})
        for call, result in zip(calls, results):
            name = call['function']['name']
            args = call['function'].get('arguments') or {}
            # Labeled envelope, never raw API JSON: a 4B copies the wrong field out of a
            # large payload (harness doc 4.4).
            r.messages.append({'role': 'tool',
                               'content': harness.tool_envelope(name, args, result)})
            await self.send('tool', stage='ready', name=name, result=result, epoch=r.epoch)
        r.holding = False
        await self.send('state', state='thinking', epoch=r.epoch)
        return results

    async def complete(self, r, audio, public):
        print(f'[complete {r.epoch}] sentinel, awaiting audio', flush=True)
        r.speech.put_nowait(None)
        await audio
        print(f'[complete {r.epoch}] audio done sentences={len(r.chunks)} heard={len(r.heard)}', flush=True)
        if self.reply is r:
            r.generated = True
            await self.send('reply', text=' '.join(public), epoch=r.epoch)
            # The avatar keeps emitting frames after the text is done; the UI must
            # not wait for the frame clock to accept input again.
            await self.send('state', state='listening')
            await self.finish(r)
            # The turn is over: this is the safe gap to load the floor lane.
            self.demo.duplex_maybe_start()

    async def speak(self, r):
        done = False
        while not done:
            while not self.demo.avatar and len(r.chunks) - len(r.heard) >= 2:
                # The avatar's own PCM return stream is the pacing clock in avatar
                # mode; only the browser-audio path needs this client-ack gate.
                r.playback.clear()
                try:
                    await asyncio.wait_for(r.playback.wait(), 10)
                except asyncio.TimeoutError:
                    # A client that never acknowledges (headless test, flaky tab)
                    # must degrade, not kill the turn: assume the oldest clause played.
                    for seq in sorted(r.chunks):
                        if seq not in r.heard:
                            r.heard[seq] = r.chunks[seq]
                            break
                    r.playback.set()
            # Serial synthesis is measurably faster than the model's list path
            # (4.6 s vs 2.3 s for the first sentence), so one clause at a time.
            batch = []
            item = await r.speech.get()
            if item is None:
                done = True
            else:
                batch.append(item)
            if not batch:
                break
            # Two clauses per synthesis call: the TTS model runs at ~1x real time
            # per sentence, so batching is what lets it feed ahead of playback.
            result = await self.demo.tts.call({'op': 'tts', 'texts': batch})
            if self.reply is not r:
                return
            audios = result.get('audios') or [{
                'audio_b64': result['audio_b64'], 'dur': result.get('dur')}]
            for text, audio in zip(batch, audios):
                if self.demo.duplex and audio.get('audio_b64'):
                    try:
                        self.demo.duplex.feed('agent',
                                              base64.b64decode(audio['audio_b64']))
                    except Exception:
                        pass
                seq = len(r.chunks) + 1
                r.chunks[seq] = text
                if r.filler and text == r.filler:
                    r.filler_seqs.add(seq)
                if self.demo.avatar:
                    await self.demo.avatar.speak_wav(audio['audio_b64'], r.epoch, seq)
                else:
                    await self.send('audio', epoch=r.epoch, seq=seq, text=text,
                                    b64=audio['audio_b64'], ms=result.get('ms'),
                                    dur=audio.get('dur'))
            print(f'[speak {r.epoch}] batch={len(batch)} tts={result.get("ms")}ms', flush=True)
        if self.demo.avatar:
            await self.demo.avatar.end_reply()
            print(f'[speak {r.epoch}] end_reply done', flush=True)

    async def mark_played(self, seq):
        r = self.reply
        if r and seq in r.chunks and seq not in r.heard:
            r.heard[seq] = r.chunks[seq]
            r.playback.set()
            await self.finish(r)

    async def compact(self):
        """Compaction epoch (doc 8.2): summarize dropped turns, keep the last 6."""
        if self.reply is not None:
            return
        older, kept = harness.split_for_compaction(list(self.history))
        if not older:
            return
        excerpt = harness.turns_as_plain_text(older)
        at = time.strftime('%H:%M')
        for turn in older:
            self.archive.append({'at': at, 'text': harness.turns_as_plain_text([turn])})
        try:
            summary = await asyncio.to_thread(
                self.demo.brain.summarize, harness.summary_messages(self.memory, excerpt))
        except Exception:
            LOG.exception('compaction failed')
            return
        if not summary:
            return
        self.memory = summary
        self.history = deque(kept)
        if self.state is not None:
            self.state['memory'] = summary
            self.state['history'] = self.history
        print(f'[compact] dropped={len(older)} kept={len(kept)} '
              f'memory_chars={len(summary)}', flush=True)

    async def finish(self, r):
        if self.reply is r and r.generated and len(r.chunks) == len(r.heard):
            turn = [{'role': 'user', 'content': (((r.ctx + '\n') if r.ctx else '') + r.text)
                     .replace('<', '‹').replace('>', '›')}]
            # The final played transcript already contains the audible preamble.
            stored = [m for m in r.messages if not (m.get('content') or '').startswith('<harness>')]
            turn.extend({**m, 'content': ''} if m.get('tool_calls') else m for m in stored)
            if r.played:
                turn.append({'role': 'assistant', 'content': r.played})
            self.history.append(turn)
            self.reply = None
            await self.send('state', state='listening')
            # An epoch is cheaper than a sliding window and keeps the prefix valid
            # between epochs (doc 7.2 / 8.1).
            brain = getattr(self.demo, 'brain', None)
            if brain is not None and harness.should_compact(
                    brain.system, self.memory, self.history_messages()):
                self.spawn(self.compact())

    def overlap_at(self, now):
        r = self.reply
        # Keep the context during synthesis gaps and between queued audio chunks.
        if r and (r.holding or r.chunks):
            return r
        if self.recent_playback and now - self.recent_playback[0] <= PLAYBACK_TAIL:
            return self.recent_playback[1]
        return None

    def pcm_frame(self, pcm):
        if not 0 < len(pcm) <= 8192 or len(pcm) % 2:
            return
        x = np.frombuffer(pcm, dtype='<i2').astype(np.float32)
        voiced = np.sqrt(np.mean(x * x)) > 360
        if not self.pcm and not voiced:
            self.pre.append(pcm)
            return
        if not self.pcm:
            self.pcm.extend(b''.join(self.pre))
            self.pre.clear()
            at = time.monotonic()
            self.mic = MicTurn(at, self.overlap_at(at))
            self.input_clear.clear()
        mic = self.mic
        assert mic is not None
        if self.demo.duplex:
            self.demo.duplex.feed('user', pcm)
        self.pcm.extend(pcm)
        self.voiced += len(x) if voiced else 0
        self.quiet = 0 if voiced else self.quiet + len(x)
        if (voiced and mic.overlap and self.reply is mic.overlap and mic.checks < 2
                and self.voiced >= (3200, 9600)[mic.checks]
                and (not mic.floor_job or mic.floor_job.done())):
            mic.checks += 1
            mic.floor_job = self.spawn(self.floor(mic, bytes(self.pcm)[-25600:], mic.checks == 2))
        if self.quiet >= int(.56 * RATE) or len(self.pcm) >= 28 * RATE:
            self.endpoint()

    async def floor(self, mic, pcm, confirmed):
        r = mic.overlap
        if not r or self.mic is not mic or self.reply is not r:
            return
        v = (await self.demo.input.call(audio_payload(pcm, 'onset')))['vec']
        if not v or self.mic is not mic or self.reply is not r:
            return
        ctrl, _ = await asyncio.to_thread(self.demo.brain.decide,
                                          Prompt([{'vec': v}], played=r.played))
        if self.mic is not mic or self.reply is not r:
            return
        mic.prosody_control = ctrl
        await self.send('floor', control=ctrl, source='prosody', provisional=True,
                        epoch=r.epoch, ms=round((time.monotonic()-mic.onset_at)*1000))
        duplex = {}
        if self.demo.duplex:
            duplex = await self.demo.duplex.evaluate()
            print('[duplex] tail=%s yield=%s run=%s action=%s name=%s' % (
                duplex.get('floor'), duplex.get('yield'), duplex.get('yield_run'),
                duplex.get('action'), duplex.get('name')), flush=True)
        if ctrl == '<|yield|>' and confirmed and self.mic is mic and self.reply is r:
            partial = await self.demo.input.call(audio_payload(pcm, 'partial'))
            if self.demo.duplex:
                self.demo.duplex.words((partial.get('text') or '').split())
            agree = (duplex.get('yield') if duplex else True)
            if (self.mic is mic and self.reply is r
                    and confirms_interruption(partial.get('text', '')) and agree):
                await self.send('floor', control='<|yield|>', source='confirmed interruption',
                                epoch=r.epoch, ms=round((time.monotonic()-mic.onset_at)*1000))
                await self.cancel('voice interruption')

    def endpoint(self):
        pcm, mic, voice = bytes(self.pcm), self.mic, self.voiced
        self.pcm.clear()
        self.voiced = self.quiet = 0
        self.mic = None
        if mic is not None and voice >= .11 * RATE:
            task = self.spawn(self.transcribe(pcm, mic, self.asr_revision))
            self.input_jobs.add(task)
            task.add_done_callback(self.input_done)
        else:
            self.input_done(None)

    def input_done(self, task):
        self.input_jobs.discard(task)
        if not self.pcm and not self.input_jobs:
            self.input_clear.set()

    @staticmethod
    def _looks_like_echo(text, r):
        """Ignore the mic hearing Aiden: words already in his own output.

        Speaker bleed arrives as one or two half-recognised words, so a short
        transcript must be entirely his, while a longer one only needs half. The
        flat 0.6 threshold let a two-word echo become a "voice interruption".
        """
        words = re.findall(r"[a-z0-9']+", text.lower())
        if not words:
            return False
        own = set(re.findall(r"[a-z0-9']+", ' '.join(r.chunks.values()).lower()))
        if not own:
            return False
        hit = sum(1 for w in words if w in own)
        if len(words) <= 2:
            return hit == len(words)
        return hit / len(words) >= 0.5

    async def transcribe(self, pcm, mic, revision):
        async with self.end_lock:
            if revision != self.asr_revision:
                return
            res = await self.demo.input.call(audio_payload(pcm, 'asr'))
            text = res['text'].strip()
            if not text or revision != self.asr_revision:
                return
            if self.demo.duplex:
                span = int(round(len(pcm) / 2 / RATE / 0.16))
                self.demo.duplex.words(text.split(), span)
                st = await self.demo.duplex.evaluate()
                print('[duplex] endpoint ready=%s ticks=%s action=%.3f peak=%.3f@-%s '
                      'name=%s floor=%s' % (
                          st.get('ready'), st.get('ticks'), st.get('action') or 0.0,
                          st.get('action_max') or 0.0, st.get('action_at'),
                          st.get('name'), st.get('floor')), flush=True)
            overlap = mic.overlap
            if overlap and self._looks_like_echo(text, overlap):
                await self.send('floor', control='<|continue|>', source='echo of own speech',
                                text=text, epoch=overlap.epoch)
                return
            if overlap and is_backchannel(text):
                await self.send('floor', control='<|continue|>', source='acknowledgment only',
                                epoch=overlap.epoch, prosody_control=mic.prosody_control,
                                ms=round((time.monotonic()-mic.onset_at)*1000), asr_ms=res.get('ms'))
                return
            if overlap and STOP_REQUEST.fullmatch(utterance_text(text)):
                if self.reply is overlap:
                    await self.cancel('voice stop request')
                return
            if overlap and self.reply is overlap:
                await self.send('floor', control='<|yield|>', source='finalized spoken request',
                                epoch=overlap.epoch, prosody_control=mic.prosody_control,
                                ms=round((time.monotonic()-mic.onset_at)*1000))
            await self.send('user', text=text, asr_ms=res.get('ms'))
            await self.begin(text, res.get('words') or [],
                             reason='voice interruption' if overlap else 'new request')

    async def message(self, data):
        kind = data.get('type')
        r = self.reply
        if kind in ('stop', 'text'):
            self.asr_revision += 1
            self.pcm.clear()
            self.mic = None
            self.pre.clear()
            self.voiced = self.quiet = 0
            self.input_done(None)
        if kind == 'stop':
            await self.cancel('Stop button')
        elif kind == 'text' and isinstance(data.get('text'), str):
            text = data['text'][:1500].strip()
            if text:
                await self.begin(text)
        elif kind in ('playing', 'played') and r and data.get('epoch') == r.epoch:
            seq = data.get('seq')
            if type(seq) is int and seq in r.chunks:
                if kind == 'playing':
                    r.playing.add(seq)
                    if self.mic and not self.mic.overlap:
                        self.mic.overlap = r
                elif seq not in r.heard:
                    r.playing.discard(seq)
                    r.heard[seq] = r.chunks[seq]
                    self.recent_playback = (time.monotonic(), r)
                    r.playback.set()
                    await self.finish(r)


class Demo:
    def __init__(self, page, ckpt, tool_delay, *, public_origin=None, access_code=None,
                 web_search=None, avatar_origin=None):
        self.page, self.ckpt, self.tool_delay = page, ckpt, tool_delay
        self.connection = None
        # One demo, one conversation: the session outlives a socket. A reconnect or a
        # page reload resumes the same history, memory, archive and topic instead of
        # starting blank (harness doc 8.5).
        self.session = {'history': deque(), 'memory': None, 'archive': [],
                        'subject': None, 'aspect': None}
        self.last_seen = 0.0
        self.fresh_after_s = 120.0   # a new entry after this gap starts clean
        self.public_origin = public_origin
        self.access_code = access_code
        self.web_search = web_search
        self.session_key = (hmac.new(access_code.encode(), b'aiden-demo-cookie-v1', 'sha256').hexdigest()
                            if access_code else None)
        self.avatar = (AvatarSink(avatar_origin, self._avatar_relay, self._avatar_played)
                       if avatar_origin else None)
        self.duplex = None      # DuplexLane (learned floor/action), started on demand
        self.duplex_factory = None    # set by the server when --duplex-ckpt is given
        self.duplex_task = None
        self.duplex_last = 0.0
        self.duplex_idle_s = 180.0    # unload 3 min after the page closes

    async def _avatar_relay(self, packet, epoch):
        conn = self.connection
        if conn is None:
            return
        try:
            await conn.send_raw(struct.pack('<4sI', b'ADAV', epoch) + packet)
        except Exception as exc:
            LOG.warning('avatar relay stopped: %r', exc)

    async def _avatar_played(self, seq):
        conn = self.connection
        if conn:
            await conn.mark_played(seq)

    def authorized(self, request):
        return self.session_key is None or hmac.compare_digest(
            request.cookies.get(ACCESS_COOKIE, '').encode(), self.session_key.encode())

    def valid_origin(self, request):
        origin = request.headers.get('Origin')
        if self.public_origin:
            return origin == self.public_origin
        return not origin or urlsplit(origin).netloc == request.host

    async def health(self, _request):
        ready = all(not w.reader.done() for w in (self.input, self.tts))
        payload = {'ready': ready}
        if not self.public_origin:
            payload.update(ckpt=self.ckpt, warm_ms=self.brain.warm_ms)
        return web.json_response(payload, status=200 if ready else 503)

    async def index(self, request):
        return web.Response(text=self.page if self.authorized(request) else LOGIN,
                            content_type='text/html', headers={'Cache-Control': 'no-store'})

    async def access(self, request):
        if not self.access_code or not self.valid_origin(request):
            raise web.HTTPForbidden()
        data = await request.post()
        code = data.get('code')
        if not isinstance(code, str) or not hmac.compare_digest(
                code.strip().encode(), self.access_code.encode()):
            return web.Response(text=LOGIN.replace('</form>', '</form><p>Incorrect access code.</p>'),
                                status=403, content_type='text/html',
                                headers={'Cache-Control': 'no-store'})
        response = web.HTTPSeeOther('/', headers={'Cache-Control': 'no-store'})
        response.set_cookie(ACCESS_COOKIE, self.session_key, secure=True, httponly=True,
                            samesite='Strict', path='/')
        return response

    def duplex_touch(self):
        """Mark the lane as in use. It is *not* started here."""
        self.duplex_last = time.monotonic()

    def duplex_maybe_start(self):
        """Boot the floor lane only when no turn is running.

        It costs ~9.7 GB, and a model load concurrent with the brain's prefill blocks the
        brain inside cudaMalloc (GPU 0 %, the turn never starts). So it is started in the
        gap after a reply, or by the watcher, never during a turn.
        """
        if not self.duplex_factory or self.duplex_task is not None:
            return
        if self.duplex is not None and getattr(self.duplex, 'proc', None) is not None:
            return
        conn = self.connection
        if conn is not None and getattr(conn, 'reply', None) is not None:
            return
        self.duplex = self.duplex_factory()
        self.duplex_task = asyncio.create_task(self._duplex_boot())

    async def _duplex_boot(self):
        try:
            await self.duplex.start()
            print('DUPLEX_READY', flush=True)
        except Exception as exc:
            print('[duplex] start failed', repr(exc), flush=True)
            self.duplex = None
        finally:
            self.duplex_task = None

    async def duplex_watch(self):
        """Start the lane in an idle gap, unload it after the conversation ends."""
        while True:
            await asyncio.sleep(30)
            if (self.duplex is None and self.duplex_factory
                    and self.connection is not None
                    and getattr(self.connection, 'reply', None) is None):
                self.duplex_maybe_start()
            if (self.duplex is not None and self.connection is None
                    and self.duplex_task is None
                    and time.monotonic() - self.duplex_last > self.duplex_idle_s):
                print('[duplex] unloading idle lane', flush=True)
                try:
                    await self.duplex.close()
                except Exception:
                    pass
                self.duplex = None

    async def ws(self, request):
        if not self.authorized(request) or not self.valid_origin(request):
            raise web.HTTPForbidden()
        previous = self.connection
        if previous is not None:
            # One live session, but the newest tab wins. A stale or abandoned session
            # used to lock everyone else out with a 503, which the UI shows as
            # "disconnected" with no audio.
            self.connection = None
            LOG.info('replacing an existing demo session')
            try:
                await previous.cancel('replaced by a newer session')
            except Exception:
                LOG.exception('old session cancel failed')
            try:
                await previous.ws.close()
            except Exception:
                pass
        ws = web.WebSocketResponse(heartbeat=20, max_msg_size=16384)
        if previous is None and time.monotonic() - self.last_seen > self.fresh_after_s:
            # A genuine new entry starts a new conversation; a quick reload resumes, and
            # replacing a live tab must not wipe the conversation mid-turn.
            self.session = {'history': deque(), 'memory': None, 'archive': [],
                            'subject': None, 'aspect': None}
            print('[session] new conversation', flush=True)
        conn = self.connection = Connection(self, ws)
        try:
            await ws.prepare(request)
            self.duplex_touch()
            await conn.send('state', state='listening')
            async for msg in ws:
                if msg.type == WSMsgType.BINARY:
                    conn.pcm_frame(msg.data)
                elif msg.type == WSMsgType.TEXT:
                    try:
                        data = json.loads(msg.data)
                    except ValueError:
                        continue
                    if isinstance(data, dict):
                        await conn.message(data)
        finally:
            if self.avatar:
                await self.avatar.cancel()
            if conn.reply:
                conn.reply.cancelled.set()
            pending = list(conn.finishing)
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            if self.connection is conn:
                self.connection = None   # never clear a newer tab's session
            self.duplex_last = time.monotonic()
            self.last_seen = time.monotonic()
        return ws

"""Is this an answer to that question? The rules every live and replay test uses.

A reply fails when it begins before the question ends, when nothing was asked, when it
does not mention the subject, or when it is not a sentence. The subject check is a simple
word list: it catches answers about something else, not wrong facts.
"""
import re

# 'scheduling' and 'braking' are from the thinker's own trained sentences about trains.
TRAINS = 'scheduling braking train trains rail rails railway railways railroad freight locomotive locomotives track tracks passenger passengers station stations wagon wagons'
MOON = 'moon moons lunar'
RAIN = 'rain rains rainy raining rainfall raindrop raindrops droplet droplets drops cloud clouds'
EIFFEL = 'eiffel tower'
# Published heights: 330 m / 1,083 ft today, 324 m / 1,063 ft before 2022, 300 to 312 m / 984 to 1,024 ft without antennas.
EIFFEL_HEIGHTS = (330, 324, 300, 312, 1083, 1063, 984, 1024, 1082)
QUESTIONS = {
    'trains': ('Tell me what you know about trains.', TRAINS, None),
    'moon': ('Tell me something interesting about the moon.', MOON, None),
    'rainy days': ('What do you like about rainy days?', RAIN, None),
    'eiffel tower': ('Search the web for the height of the Eiffel Tower.', EIFFEL, EIFFEL_HEIGHTS),
}
# More web questions with a fixed answer, for the time from a search result to the first word.
WEB_QUESTIONS = {
    'everest': ('Search the web for the height of Mount Everest.', 'everest mountain',
                (8848, 8849, 8848.86, 8849.9, 8.8, 29029, 29031, 29032, 29035)),
    'burj khalifa': ('Search the web for the height of the Burj Khalifa.', 'burj khalifa', (828, 829.8, 830, 2717, 2722)),
    'world cup': ('Search the web for who won the 2022 World Cup.', 'argentina', None),
}
RAIN_QUESTION = ('Explain how rain forms.', RAIN, None)
HANGING = frozenset('a an the of to in on at for from with and or but so as is are was were that than which when if because'.split())


def words(text):
    return re.findall(r"[a-z]+(?:'[a-z]+)?", (text or '').lower())


def numbers(text):
    return [float(n.replace(',', '')) for n in re.findall(r'\d[\d,]*(?:\.\d+)?', text or '') if n.strip(',')]


def loops(text):
    """The same six words twice, or a word or phrase three times in a row."""
    w = re.findall(r"[a-z']+", (text or '').lower())
    six = [tuple(w[i:i + 6]) for i in range(len(w) - 5)]
    return len(set(six)) < len(six) or any(
        w[i:i + k] == w[i + k:i + 2 * k] == w[i + 2 * k:i + 3 * k]
        for k in range(1, 9) for i in range(len(w) - 3 * k + 1))


def problems(text, topic='', expect_numbers=None, started_s=None, asked=True, complete=True):
    """Every reason why this reply fails; an empty list means it passes.

    started_s: first word of the reply in seconds after the question ended (negative = before).
    complete: False when the reply was cut off on purpose (Stop, interruption).
    """
    out, text = [], (text or '').strip()
    if not asked:
        return [f"spoke although nothing was asked: '{text[:80]}'"] if text else []
    if not text:
        return ['no answer']
    if started_s is not None and started_s < 0:
        out.append(f'started {-started_s:.1f} s before the question ended')
    w = words(text)
    if topic and not set(w) & set(topic.split()):
        out.append('off topic')
    if expect_numbers and not any(abs(n - e) < 1 for n in numbers(text) for e in expect_numbers):
        out.append('the expected number is missing')
    if re.search(r"\b([a-z]+) \1\b", text.lower()) and not re.search(r'\b(very very|had had|that that)\b', text.lower()):
        out.append('a word is repeated')
    if text[0].islower():
        out.append('begins in the middle of a sentence')
    if complete and w and w[-1] in HANGING and not re.search(r'\d\W*$', text):
        out.append(f"ends in the middle of a sentence ('... {w[-1]}')")
    if re.search(r'[\[\]<>{}]|interrupted by', text):
        out.append('says an internal note')
    if loops(text):
        out.append('repeats itself')
    return out

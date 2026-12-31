import json
import re
import sys
import unicodedata
from collections import Counter, namedtuple
from math import log2
from pathlib import Path
from urllib.parse import unquote

Syllable = namedtuple("Syllable", "start end previous word bits")


def normalize_transcript(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def is_syllable(word):
    return "ཀ" <= word[0] <= "ཬ"


def segments(text):
    # Keep bracketed tags whole and attach the tsheg to its syllable.
    pattern = r"\[[^\]]*\]|[ཀ-ཬ][\u0f39\u0f40-\u0fbc]*[་༌]?|[A-Za-z0-9]+|\S"
    part = []
    for match in re.finditer(pattern, text):
        part.append(match)
        if match.group() in "།༎༏༐༑༔?!.":
            yield part
            part = []
    if part:
        yield part


def add_k(count, previous_count, vocabulary_size, k=1.0):
    if k <= 0:
        raise ValueError("Use a positive k for smoothing.")
    return (count + k) / (previous_count + k * vocabulary_size)


def surprise_bits(probability):
    return -log2(probability)


def load_manual(path):
    params = json.loads(path.read_text(encoding="utf-8"))
    order, k = params["order"], params["k"]
    counts, totals = Counter(), Counter()
    for *tokens, count in params["counts"]:
        counts[tuple(tokens)] = count
        totals[tuple(tokens[:-1])] += count

    def bits(history, word):
        if order == 1:
            context = ()
        elif order == 2:
            context = (history[-1],)
        else:
            context = (history[-2] if len(history) >= 2 else "<s>", history[-1])
        probability = add_k(counts[context + (word,)], totals[context], params["vocab_size"], k)
        return surprise_bits(probability)

    return bits


def load_model(path):
    scores, backoff = {}, {}
    with path.open(encoding="utf-8") as file:
        for line in file:
            fields = line.strip().split("\t")
            if len(fields) < 2:
                continue
            key = tuple(unquote(w) for w in fields[1].split())
            scores[key] = float(fields[0])
            if len(fields) == 3:
                backoff[key] = float(fields[2])

    order = max(map(len, scores))
    if ("<unk>",) not in scores or order < 2:
        raise ValueError("Expected a KenLM model of order 2 or higher.")

    def bits(history, word):
        context = history[-(order - 1):] + [word]
        key = tuple(w if (w,) in scores else "<unk>" for w in context)
        # Back off to shorter contexts until the n-gram is in the model.
        penalty = 0
        while key not in scores:
            penalty += backoff.get(key[:-1], 0)
            key = key[1:]
        return -(penalty + scores[key]) * log2(10)

    return bits


def score(text, model):
    rows = []
    for part in segments(text):
        history = ["<s>"]
        for match in part:
            word = match.group()
            if is_syllable(word):
                end = match.start() + len(word.rstrip("་༌"))
                bits = model(history, word)
                rows.append(Syllable(match.start(), end, history[-1], word, bits))
            history.append(word)
    return rows


def mean_bits(rows):
    return sum(s.bits for s in rows) / len(rows)


def review(text, model, cutoff):
    text = normalize_transcript(text)
    rows = score(text, model)
    if not rows:
        print("No Dzongkha syllables to score. Check manually.")
        return

    for s in reversed(rows):
        if s.bits >= cutoff:
            text = text[:s.start] + "【" + text[s.start:s.end] + "】" + text[s.end:]
    avg = mean_bits(rows)
    print(text)
    print(f"Mean surprise {avg:.2f} bits, perplexity {2 ** avg:.2f}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    folder = Path(__file__).resolve().parent
    settings = json.loads((folder / "settings.json").read_text(encoding="utf-8"))
    path = folder / settings["model_file"]
    model = load_model(path) if settings["k"] is None else load_manual(path)
    if len(sys.argv) > 1:
        text = " ".join(sys.argv[1:])
    else:
        sys.stdin.reconfigure(encoding="utf-8-sig")
        text = sys.stdin.read().rstrip("\r\n")
    review(text, model, settings["cutoff_bits"])

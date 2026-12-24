"""Error rates. The same tidy-up is applied to the true and the predicted text before they are compared."""
import re

_ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
         "seventeen eighteen nineteen").split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def _number(n):
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ("" if n % 10 == 0 else " " + _ONES[n % 10])
    if n < 1000:
        return _ONES[n // 100] + " hundred" + ("" if n % 100 == 0 else " " + _number(n % 100))
    return " ".join(_ONES[int(d)] for d in str(n))


def tidy(text):
    """Lower case, no punctuation, numbers as words: 'Texting: 100%' -> 'texting one hundred percent'"""
    text = text.lower().replace("’", "'").replace("%", " percent ").replace("&", " and ")
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    text = re.sub(r"\d+", lambda m: f" {_number(int(m.group()))} ", text)
    text = re.sub(r"[^a-z' ]", " ", text)
    return " ".join(w.strip("'") for w in text.split() if w.strip("'"))


def alignment(truth, guess):
    """Pairs (i, j) of the cheapest way to turn one word list into the other; None marks a missing or extra word."""
    n, m = len(truth), len(guess)
    d = [[i + j if not i or not j else 0 for j in range(m + 1)] for i in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (truth[i - 1] != guess[j - 1]))
    pairs, i, j = [], n, m
    while i or j:
        if i and j and d[i][j] == d[i - 1][j - 1] + (truth[i - 1] != guess[j - 1]):
            i, j = i - 1, j - 1
            pairs.append((i, j))
        elif i and d[i][j] == d[i - 1][j] + 1:
            i -= 1
            pairs.append((i, None))
        else:
            j -= 1
            pairs.append((None, j))
    return pairs[::-1]


def distance(a, b):
    return sum(i is None or j is None or a[i] != b[j] for i, j in alignment(a, b))


def wer(truths, guesses):
    """Word error rate: wrong, missing and extra words divided by the number of true words."""
    pairs = [(tidy(t).split(), tidy(g).split()) for t, g in zip(truths, guesses)]
    return sum(distance(t, g) for t, g in pairs) / max(1, sum(len(t) for t, _ in pairs))


def cer(truths, guesses):
    pairs = [(tidy(t), tidy(g)) for t, g in zip(truths, guesses)]
    return sum(distance(t, g) for t, g in pairs) / max(1, sum(len(t) for t, _ in pairs))

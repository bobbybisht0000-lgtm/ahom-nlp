"""Approximate converter from the corpus romanization to Ahom Unicode script (U+11700-U+1174F).

The sources give romanized text, so the Ahom-script column of the corpus is
machine-generated with simple syllable rules. It is good enough to demonstrate
Unicode handling (character counts, script detection, syllable segmentation)
but it is NOT an edition of the manuscripts: tones and several vowel
distinctions are not recoverable from the romanization.
"""
import re

CONS = {  # onset / coda consonants
    "kh": "\U00011701", "ng": "\U00011702", "ny": "\U00011710", "th": "\U0001170C",
    "ph": "\U00011707", "ch": "\U0001170B", "sh": "\U0001170F", "dh": "\U00011714",
    "k": "\U00011700", "n": "\U00011703", "t": "\U00011704", "p": "\U00011706",
    "b": "\U00011708", "m": "\U00011709", "j": "\U0001170A", "r": "\U0001170D",
    "l": "\U0001170E", "s": "\U0001170F", "h": "\U00011711", "d": "\U00011713",
    "g": "\U00011715", "y": "\U0001170A", "w": "\U00011708",
}
VOWEL_CARRIER = "\U00011712"   # AHOM LETTER A
MEDIAL = {"l": "\U0001171D", "r": "\U0001171E"}
VSIGN = {  # nucleus -> vowel sign(s); "a" is inherent
    "a": "", "i": "\U00011722", "ü": "\U00011723", "u": "\U00011724", "e": "\U00011726",
    "o": "\U00011728", "ö": "\U00011727", "ai": "\U00011729", "au": "\U00011727",
    "aw": "\U00011727", "aü": "\U00011727", "ia": "\U00011722", "üa": "\U00011723",
    "ua": "\U00011724", "eu": "\U00011726\U00011724", "iu": "\U00011722\U00011724",
    "oi": "\U00011728\U00011729", "ui": "\U00011724\U00011729", "üw": "\U00011723\U00011724",
    "uu": "\U00011725", "ee": "\U00011726",
}
KILLER = "\U0001172B"
ONSETS = sorted(CONS, key=len, reverse=True)
VOWELS = "aeiouüö"
SYL = re.compile(r"^(?P<on>kh|ng|ny|th|ph|ch|sh|dh|[kntpbmjrlshdgyw])?(?P<med>[rl])?"
                 r"(?P<nuc>[aeiouüö]+w?)(?P<coda>ng|[kptnmyw])?$")


def syllable_to_ahom(syl: str) -> str:
    m = SYL.match(syl)
    if not m:
        return syl  # leave anything unexpected untouched
    on, med, nuc, coda = m.group("on"), m.group("med"), m.group("nuc"), m.group("coda")
    if on and med is None and len(on) == 1 and on in "rl":
        pass
    out = CONS[on] if on else VOWEL_CARRIER
    if med:
        out += MEDIAL[med]
    if nuc not in VSIGN and nuc.endswith("w"):   # e.g. "aw" handled, "iw" -> i + final w
        coda, nuc = "w", nuc[:-1]
    out += VSIGN.get(nuc, "".join(VSIGN.get(c, "") for c in nuc))
    if coda:
        out += CONS[coda] + KILLER
    return out


CHUNK = re.compile(r"(kh|ng|ny|th|ph|ch|sh|dh|[kntpbmjrlshdgyw])?([rl])?([aeiouüö]+)"
                   r"(ng(?![aeiouüö])|[kptnmyw](?![aeiouüö]))?")


def split_syllables(word: str):
    """Greedy split of an unhyphenated word (e.g. 'dhoniram' -> dho-ni-ram)."""
    out, pos = [], 0
    while pos < len(word):
        m = CHUNK.match(word, pos)
        if not m or m.end() == pos:
            return [word]
        out.append(m.group(0)); pos = m.end()
    return out


def word_to_ahom(word: str) -> str:
    sylls = [s for part in word.split("-") if part for s in split_syllables(part)]
    return "".join(syllable_to_ahom(s) for s in sylls)


def to_ahom(text: str) -> str:
    return " ".join(word_to_ahom(w) for w in text.split())


if __name__ == "__main__":
    print(to_ahom("pin nang jim-müw ran-ko taü pha pai mi di"))

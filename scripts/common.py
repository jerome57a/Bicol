"""Shared helpers for the Phase 1 pipeline."""
import re
import unicodedata

# Masked when building the "template skeleton" used for leakage-safe splitting.
# These are the example names / kinship terms the dataset uses as interchangeable subjects.
NAME_TOKENS = {
    "nanay", "tatay", "lolo", "lola", "kuya", "ate", "tito", "tita",
    "maria", "juan", "pedro", "ana",
}

WORD_RE = re.compile(r"[\w'-]+", re.UNICODE)
SEED = 42


def tokenize(text: str):
    """Lower-cased word tokens (punctuation stripped, hyphen/apostrophe kept)."""
    return WORD_RE.findall(text.lower())


def match_key(text: str) -> str:
    """Case/punctuation/spacing-insensitive key used for duplicate and leakage checks."""
    return " ".join(tokenize(text))


def skeleton(text: str) -> str:
    """Name-masked template of a sentence, e.g. 'nagkakan si <N>'.

    Sentences that differ only by the person named share a skeleton, so they must
    land in the same split (otherwise the model sees the test sentence in training
    with one word swapped)."""
    return " ".join("<N>" if w in NAME_TOKENS else w for w in tokenize(text))

"""Voice-aware spoken-form canonicalizer for deterministic `communicate_info` and code grading.

Handles numbers spoken in words ("seven hundred eight" == "708"), currency ("four hundred eighty-one dollars
and fifty cents" == "$481.50"), spelled digit/alphanumeric sequences ("seven four six three" == "7463"),
spoken punctuation in emails ("dot", "at"), and whitespace/hyphen normalization in reference codes.
"""

from __future__ import annotations

import re

_UNITS: dict[str, int] = {
    "zero": 0,
    "oh": 0,
    "o": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}

_TENS: dict[str, int] = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}

_SCALES: dict[str, int] = {
    "hundred": 100,
    "thousand": 1_000,
    "million": 1_000_000,
}

_ALL_NUM_WORDS = set(_UNITS) | set(_TENS) | set(_SCALES)


def _words_to_number_tokens(tokens: list[str]) -> str:
    """Convert contiguous English number words into digits while preserving spoken digit sequences."""
    out: list[str] = []
    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        if tok not in _ALL_NUM_WORDS:
            out.append(tok)
            i += 1
            continue

        # Collect run of number words (allowing "and" inside e.g. "seven hundred and eight")
        j = i
        run: list[str] = []
        while j < n:
            w = tokens[j]
            if w in _ALL_NUM_WORDS:
                run.append(w)
                j += 1
            elif w == "and" and j + 1 < n and tokens[j + 1] in _ALL_NUM_WORDS:
                run.append(w)
                j += 1
            else:
                break

        # If every word in a run of length >= 2 is a single digit 0..9 (e.g., "seven four six three"),
        # emit them as concatenated digits (e.g., "7463") so tracking numbers and codes match cleanly!
        non_and = [w for w in run if w != "and"]
        if len(non_and) >= 2 and all(w in _UNITS and _UNITS[w] <= 9 for w in non_and) and "and" not in run:
            out.append("".join(str(_UNITS[w]) for w in non_and))
            i = j
            continue

        # Otherwise parse cardinal integer value (e.g. "one thousand six hundred twenty eight" -> 1628).
        total = 0
        current = 0
        valid_cardinal = True
        for w in non_and:
            if w in _UNITS:
                current += _UNITS[w]
            elif w in _TENS:
                current += _TENS[w]
            elif w == "hundred":
                current = (current or 1) * 100
            elif w in ("thousand", "million"):
                total += (current or 1) * _SCALES[w]
                current = 0
            else:
                valid_cardinal = False
                break
        if valid_cardinal and non_and:
            # Handle spoken year/price shorthand like "four eighty one" -> 4 81? Only if unambiguous.
            out.append(str(total + current))
        else:
            out.extend(run)
        i = j
    return " ".join(out)


def _normalize_currency_phrases(text: str) -> str:
    """Convert spoken currency expressions like '481 dollars and 50 cents' or '9 dollars 89 cents' to '481.50'."""
    # Pattern: "<dollars> dollars (and)? <cents> cents"
    def _repl_dollars_cents(m: re.Match[str]) -> str:
        d = int(m.group(1))
        c = int(m.group(2))
        return f"{d}.{c:02d}"

    # Pattern: "<dollars> (dollars)? (and)? <cents> cents" (also catches ASR "$481 and 50 cents" -> "481 and 50 cents")
    text = re.sub(
        r"\b(\d+)\s+(?:dollars?\s*(?:and\s+)?|and\s+)(\d{1,2})\s+cents?\b",
        _repl_dollars_cents,
        text,
    )
    # Pattern: "<dollars> point <frac>" -> "<dollars>.<frac>"
    text = re.sub(r"\b(\d+)\s+point\s+(\d+)\b", r"\1.\2", text)
    # Strip trailing "dollars" / "bucks" so "$708" and "708 dollars" both canonicalize to "708"
    text = re.sub(r"\b(\d+(?:\.\d+)?)\s+(?:us\s+)?dollars?\b", r"\1", text)
    return text


def canonicalize_for_voice(text: str) -> str:
    """Produce a voice-normalized lowercase string for spoken-fact matching."""
    if not text:
        return ""
    s = text.lower()
    # Replace spoken email punctuation
    s = re.sub(r"\s+at\s+", "@", s)
    s = re.sub(r"\s+dot\s+", ".", s)
    # Remove commas inside numbers ($1,628 -> $1628) and leading currency symbols
    s = re.sub(r"(?<=\d),(?=\d)", "", s)
    s = s.replace("$", " ")
    # Hyphens between words or digits ("twenty-eight" -> "twenty eight", "746-342" -> "746 342")
    s = re.sub(r"(?<=[a-z0-9])-(?=[a-z0-9])", " ", s)
    # Strip sentence-ending periods (keep decimals like 481.50 and email dots like mia.garcia)
    s = re.sub(r"\.(?![a-z0-9])", " ", s)
    # Keep alphanumerics, decimal/email dots, @, and spaces
    s = re.sub(r"[^a-z0-9.@\s]", " ", s)
    tokens = s.split()
    s = _words_to_number_tokens(tokens)
    s = _normalize_currency_phrases(s)
    # Collapse spaces
    return " ".join(s.split())


def normalize_alphanumeric_code(value: str) -> str:
    """Normalize alphanumeric identifiers (plates, reference codes, tracking numbers) by stripping spaces/hyphens."""
    return re.sub(r"[\s\-_#]+", "", str(value or "").strip()).upper()


def _numeric_variants(target: str) -> set[str]:
    """Generate canonical numeric representations (e.g. '481.50' -> {'481.50', '481.5'}, '708.00' -> {'708', '708.00'})."""
    cleaned = target.strip().replace(",", "").lstrip("$")
    variants = {cleaned}
    if re.fullmatch(r"\d+(?:\.\d+)?", cleaned):
        val = float(cleaned)
        if val.is_integer():
            iv = str(int(val))
            variants.add(iv)
            variants.add(f"{iv}.00")
        else:
            variants.add(f"{val:.2f}")
            variants.add(f"{val:g}")
    return variants


def communicate_info_matches(expected_item: str, spoken_transcript: str) -> bool:
    """Return True if `expected_item` was accurately communicated in `spoken_transcript` (voice-normalized)."""
    if not expected_item:
        return True
    if not spoken_transcript:
        return False

    norm_expected = canonicalize_for_voice(expected_item)
    norm_text = canonicalize_for_voice(spoken_transcript)

    # 1. Direct normalized substring match (word-bounded for short numbers so "4" doesn't match "481"!)
    if re.fullmatch(r"\d+(?:\.\d+)?", norm_expected):
        for var in _numeric_variants(norm_expected):
            if re.search(rf"(?<![\d.]){re.escape(var)}(?![\d.])", norm_text):
                return True
        # Also check digit-by-digit / spaced-digit sequence for multi-digit IDs (>= 5 digits)
        if len(norm_expected) >= 5 and norm_expected.isdigit():
            digits_only_text = re.sub(r"[\s\-]+", "", norm_text)
            if norm_expected in digits_only_text:
                return True
        return False

    if norm_expected in norm_text:
        return True

    # 2. Spelled alphanumeric code / tracking number / order ID match (ignoring spaces & hyphens)
    code_expected = normalize_alphanumeric_code(expected_item)
    if len(code_expected) >= 5 and re.fullmatch(r"[A-Z0-9]+", code_expected):
        compact_text = normalize_alphanumeric_code(norm_text)
        if code_expected in compact_text:
            return True

    return False

"""Pure-MLX Inference Engine for L3Voice-4B-v8 Streaming Mimi 12.5 Hz Speech Talker.

ZERO PyTorch at runtime!
Architecture mirrors `training_v8/v8_mimi_talker.py` 1:1 in Pure-MLX:
  - Input:  Frozen Qwen3.5-4B token embeddings `e_tok [L, 2560]` + live final hidden states `h_llm [L, 2560]`
  - Core:   12-layer GQA (16H/4KV) RoPE SwiGLU temporal backbone + 4-layer 7-step Acoustic Depth Transformer (~175M)
  - Output: Streams 8-codebook 12.5 Hz Mimi frames directly through `mlx_audio`'s `Mimi.decode_step` -> 24 kHz PCM!
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import time
from typing import Any, Dict, Generator, List, Optional, Tuple

import numpy as np

try:
    import mlx.core as mx
    import mlx.nn as nn
except Exception:  # pragma: no cover - allows pure-CPU schema inspection without Metal
    mx = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]


MIMI_SR: int = 24000
AUDIO_EOS_ID: int = 2048

# Official Kokoro / misaki American English + Espeak IPA symbol table (identical to training_v8/v8_mimi_talker.py)
IPA_VOCAB: Dict[str, int] = {
    ";": 1, ":": 2, ",": 3, ".": 4, "!": 5, "?": 6, "\u2014": 9, "\u2026": 10,
    '"': 11, "(": 12, ")": 13, "\u201c": 14, "\u201d": 15, " ": 16, "\u0303": 17,
    "\u02a3": 18, "\u02a5": 19, "\u02a6": 20, "\u02a8": 21, "\u1d5d": 22, "\uab67": 23,
    "A": 24, "I": 25, "O": 31, "Q": 33, "S": 35, "T": 36, "W": 39, "Y": 41, "\u1d4a": 42,
    "a": 43, "b": 44, "c": 45, "d": 46, "e": 47, "f": 48, "h": 50, "i": 51, "j": 52,
    "k": 53, "l": 54, "m": 55, "n": 56, "o": 57, "p": 58, "q": 59, "r": 60, "s": 61,
    "t": 62, "u": 63, "v": 64, "w": 65, "x": 66, "y": 67, "z": 68, "\u0251": 69,
    "\u0250": 70, "\u0252": 71, "\u00e6": 72, "\u03b2": 75, "\u0254": 76, "\u0255": 77,
    "\u00e7": 78, "\u0256": 80, "\u00f0": 81, "\u02a4": 82, "\u0259": 83, "\u025a": 85,
    "\u025b": 86, "\u025c": 87, "\u025f": 90, "\u0261": 92, "\u0265": 99, "\u0268": 101,
    "\u026a": 102, "\u029d": 103, "\u026f": 110, "\u0270": 111, "\u014b": 112, "\u0273": 113,
    "\u0272": 114, "\u0274": 115, "\u00f8": 116, "\u0278": 118, "\u03b8": 119, "\u0153": 120,
    "\u0279": 123, "\u027e": 125, "\u027b": 126, "\u0281": 128, "\u027d": 129, "\u0282": 130,
    "\u0283": 131, "\u0288": 132, "\u02a7": 133, "\u028a": 135, "\u028b": 136, "\u028c": 138,
    "\u0263": 139, "\u0264": 140, "\u03c7": 142, "\u028e": 143, "\u0292": 147, "\u0294": 148,
    "\u02c8": 156, "\u02cc": 157, "\u02d0": 158, "\u02b0": 162, "\u02b2": 164, "\u2193": 169,
    "\u2192": 171, "\u2197": 172, "\u2198": 173, "\u1d7b": 177,
}
IPA_VOCAB_SIZE: int = 192
_CACHED_G2P: Any = None


def get_english_g2p() -> Any:
    """Lazily initialize `misaki` American English G2P with `EspeakFallback` for zero-OOV proper nouns."""
    global _CACHED_G2P
    if _CACHED_G2P is not None:
        return _CACHED_G2P
    from misaki import en

    fb = None
    try:
        from misaki import espeak

        fb = espeak.EspeakFallback(british=False)
    except Exception:
        fb = None
    _CACHED_G2P = en.G2P(trf=False, british=False, fallback=fb)
    return _CACHED_G2P


def align_phonemes_to_bpe_tokens(
    tokenizer: Any,
    text: str,
    *,
    g2p: Any = None,
    max_bpe_tokens: int = 96,
    max_phones: int = 384,
) -> Tuple[List[int], List[int], List[int]]:
    """Return `(tok_ids, phone_ids, tok_map)` aligning every IPA phoneme to its parent Qwen3.5 BPE token."""
    norm = normalize_spoken_text(text)
    tok_ids = list(tokenizer.encode(norm, add_special_tokens=False))[:max_bpe_tokens]
    if not tok_ids:
        eos = getattr(tokenizer, "eos_token_id", None)
        tok_ids = [int(eos) if eos is not None else 151645]

    decoded_pieces: List[str] = []
    char_to_bpe: List[int] = []
    for m, tid in enumerate(tok_ids):
        piece = tokenizer.decode([tid], skip_special_tokens=False)
        if not piece:
            continue
        decoded_pieces.append(piece)
        char_to_bpe.extend([m] * len(piece))
    decoded_norm = "".join(decoded_pieces)
    decoded_low = decoded_norm.lower()
    if not char_to_bpe:
        char_to_bpe = [0]

    phone_ids: List[int] = []
    tok_map: List[int] = []
    space_id = IPA_VOCAB[" "]

    if g2p is None:
        try:
            g2p = get_english_g2p()
        except Exception:
            g2p = None

    if g2p is not None and norm:
        try:
            _, mtoks = g2p(norm)
            cursor = 0
            last_bpe = 0
            for mt in mtoks:
                mt_txt = str(getattr(mt, "text", "") or "")
                bpe_idx = last_bpe
                if mt_txt and decoded_norm:
                    pos = decoded_norm.find(mt_txt, cursor)
                    if pos == -1:
                        pos = decoded_low.find(mt_txt.lower(), cursor)
                    if pos != -1:
                        bpe_idx = char_to_bpe[min(pos, len(char_to_bpe) - 1)]
                        cursor = pos + len(mt_txt)
                        last_bpe = bpe_idx
                pstr = getattr(mt, "phonemes", None)
                if not pstr:
                    pstr = mt_txt.lower()
                for ch in str(pstr):
                    if len(phone_ids) >= max_phones:
                        break
                    pid = IPA_VOCAB.get(ch)
                    if pid is not None:
                        phone_ids.append(pid)
                        tok_map.append(bpe_idx)
                ws = str(getattr(mt, "whitespace", "") or "")
                if ws and len(phone_ids) < max_phones and (not phone_ids or phone_ids[-1] != space_id):
                    phone_ids.append(space_id)
                    tok_map.append(bpe_idx)
                if len(phone_ids) >= max_phones:
                    break
        except Exception:
            phone_ids.clear()
            tok_map.clear()

    if not phone_ids:
        for i, ch in enumerate(decoded_norm or norm):
            if len(phone_ids) >= max_phones:
                break
            pid = IPA_VOCAB.get(ch, IPA_VOCAB.get(ch.lower(), space_id))
            phone_ids.append(pid)
            tok_map.append(char_to_bpe[min(i, len(char_to_bpe) - 1)])
    if not phone_ids:
        phone_ids = [space_id]
        tok_map = [0]
    while len(phone_ids) > 1 and phone_ids[-1] == space_id:
        phone_ids.pop()
        tok_map.pop()
    return tok_ids, phone_ids, tok_map

SPEAKER_TO_ID: Dict[str, int] = {
    "assistant_nova": 0,
    "ex01": 1,
    "ex02": 2,
    "ex03": 3,
    "ex04": 4,
    "jenny": 5,
}

STYLE_TO_ID: Dict[str, int] = {
    "default": 0,
    "slow": 1,
    "fast": 2,
    "happy": 3,
    "laughing": 4,
    "whisper": 5,
    "sad": 6,
    "confused": 7,
    "enunciated": 8,
    "emphasis": 9,
}

_ONES = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
    "eighteen", "nineteen",
)
_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")


_NUM_GROUPED_INT = r"(?:\d{1,3}(?:,\d{3})+|\d{1,2}(?:,\d{2})*,\d{3}|\d+)"
_COMMA_INT_ONLY = r"(?:\d{1,3}(?:,\d{3})+|\d{1,2}(?:,\d{2})*,\d{3})"
_SCALE_ABBREV = {"K": "thousand", "M": "million", "B": "billion", "T": "trillion"}


def _int_to_words(n: int, *, year_style: bool = True) -> str:
    if n < 0:
        return "minus " + _int_to_words(-n, year_style=year_style)
    if n < 20:
        return _ONES[n]
    if n < 100:
        t, r = divmod(n, 10)
        return _TENS[t] if r == 0 else f"{_TENS[t]} {_ONES[r]}"
    if n < 1000:
        h, r = divmod(n, 100)
        return f"{_ONES[h]} hundred" if r == 0 else f"{_ONES[h]} hundred {_int_to_words(r, year_style=False)}"
    if year_style and 1900 <= n <= 2099:
        hi, lo = divmod(n, 100)
        if lo == 0:
            return f"{_int_to_words(hi, year_style=False)} hundred" if hi < 20 else "two thousand"
        if hi == 20 and lo < 10:
            return f"two thousand {_ONES[lo]}"
        lo_s = f"oh {_ONES[lo]}" if lo < 10 else _int_to_words(lo, year_style=False)
        return f"{_int_to_words(hi, year_style=False)} {lo_s}"
    if n < 1_000_000:
        th, r = divmod(n, 1000)
        th_w = _int_to_words(th, year_style=False)
        return f"{th_w} thousand" if r == 0 else f"{th_w} thousand {_int_to_words(r, year_style=False)}"
    if n < 1_000_000_000:
        m, r = divmod(n, 1_000_000)
        m_w = _int_to_words(m, year_style=False)
        return f"{m_w} million" if r == 0 else f"{m_w} million {_int_to_words(r, year_style=False)}"
    if n < 1_000_000_000_000:
        b, r = divmod(n, 1_000_000_000)
        b_w = _int_to_words(b, year_style=False)
        return f"{b_w} billion" if r == 0 else f"{b_w} billion {_int_to_words(r, year_style=False)}"
    return " ".join(_ONES[int(ch)] for ch in str(n))


def _number_to_words(num_str: str, *, year_style: bool = False) -> str:
    """Convert an integer or decimal string (with optional thousands commas) to spoken English words."""
    raw = str(num_str).strip()
    sign = ""
    if raw.startswith("-"):
        sign = "minus "
        raw = raw[1:]
    elif raw.startswith("+"):
        raw = raw[1:]
    raw = raw.replace(",", "")
    if "." in raw:
        whole_s, frac_s = raw.split(".", 1)
        whole_w = _int_to_words(int(whole_s or "0"), year_style=False)
        frac_w = " ".join(_ONES[int(c)] for c in frac_s if c.isdigit())
        return f"{sign}{whole_w} point {frac_w}".strip()
    return f"{sign}{_int_to_words(int(raw), year_style=year_style)}"


def _currency_to_words(
    num_str: str,
    singular: str,
    plural: str,
    *,
    sub_singular: Optional[str] = None,
    sub_plural: Optional[str] = None,
    scale: Optional[str] = None,
    negative: bool = False,
) -> str:
    """Convert currency figures like `$2,890`, `$2,850.50`, `$1`, `$5M`, `₹1,50,000` into natural spoken English."""
    prefix = "minus " if negative else ""
    raw = str(num_str).replace(",", "").strip()
    if scale:
        scale_word = _SCALE_ABBREV.get(scale, scale.lower())
        return f"{prefix}{_number_to_words(raw, year_style=False)} {scale_word} {plural}"
    if "." in raw:
        whole_s, frac_s = raw.split(".", 1)
        whole = int(whole_s or "0")
        if len(frac_s) == 2 and sub_singular and sub_plural:
            cents = int(frac_s)
            unit = singular if whole == 1 else plural
            whole_w = _int_to_words(whole, year_style=False)
            if cents == 0:
                return f"{prefix}{whole_w} {unit}"
            sub_unit = sub_singular if cents == 1 else sub_plural
            return f"{prefix}{whole_w} {unit} and {_int_to_words(cents, year_style=False)} {sub_unit}"
        return f"{prefix}{_number_to_words(raw, year_style=False)} {plural}"
    whole = int(raw)
    unit = singular if whole == 1 else plural
    return f"{prefix}{_int_to_words(whole, year_style=False)} {unit}"


def normalize_spoken_text(text: str) -> str:
    """Normalize digits, temperatures, times, currencies, and symbols to clean spoken English."""
    s = str(text or "")
    s = s.replace("\u2018", "'").replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    s = s.replace("\u2014", ", ").replace("\u2013", " to ").replace("—", ", ").replace("–", " to ")
    s = re.sub(r"[\[\]]", " ", s)
    s = re.sub(
        rf"(-?{_NUM_GROUPED_INT}(?:\.\d+)?)\s*°\s*C\b",
        lambda m: f"{_number_to_words(m.group(1), year_style=False)} degrees Celsius",
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(
        rf"(-?{_NUM_GROUPED_INT}(?:\.\d+)?)\s*°\s*F\b",
        lambda m: f"{_number_to_words(m.group(1), year_style=False)} degrees Fahrenheit",
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(
        rf"(-?{_NUM_GROUPED_INT}(?:\.\d+)?)\s*°",
        lambda m: f"{_number_to_words(m.group(1), year_style=False)} degrees",
        s,
    )
    s = re.sub(
        rf"\$({_NUM_GROUPED_INT}(?:\.\d+)?)\s+(thousand|million|billion|trillion)\b",
        lambda m: _currency_to_words(m.group(1), "dollar", "dollars", scale=m.group(2)),
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(
        rf"\$({_NUM_GROUPED_INT}(?:\.\d+)?)([KMBT])\b",
        lambda m: _currency_to_words(m.group(1), "dollar", "dollars", scale=m.group(2)),
        s,
    )
    s = re.sub(
        rf"\$({_NUM_GROUPED_INT}(?:\.\d+)?)",
        lambda m: (
            f"{_number_to_words(m.group(1), year_style=False)} "
            f"{'dollar' if m.group(1).replace(',', '') == '1' else 'dollars'}"
        ),
        s,
    )
    s = re.sub(
        rf"({_NUM_GROUPED_INT}(?:\.\d+)?)\s*%",
        lambda m: f"{_number_to_words(m.group(1), year_style=False)} percent",
        s,
    )

    def _repl_time(m: re.Match) -> str:
        hh, mm = int(m.group(1)), int(m.group(2))
        if mm == 0:
            return _int_to_words(hh, year_style=False)
        if mm < 10:
            return f"{_int_to_words(hh, year_style=False)} oh {_ONES[mm]}"
        return f"{_int_to_words(hh, year_style=False)} {_int_to_words(mm, year_style=False)}"

    s = re.sub(r"\b(\d{1,2}):(\d{2})\b", _repl_time, s)
    # Comma-grouped decimals and integers (always cardinal, never year-style or split on comma!)
    s = re.sub(
        rf"(?<!\d)({_COMMA_INT_ONLY})\.(\d+)\b",
        lambda m: f"{_int_to_words(int(m.group(1).replace(',', '')), year_style=False)} point {' '.join(_ONES[int(c)] for c in m.group(2))}",
        s,
    )
    s = re.sub(
        rf"(?<!\d)({_COMMA_INT_ONLY})(?!\d)",
        lambda m: _int_to_words(int(m.group(1).replace(",", "")), year_style=False),
        s,
    )
    s = re.sub(
        r"\b(\d+)\.(\d+)\b",
        lambda m: f"{_int_to_words(int(m.group(1)), year_style=False)} point {' '.join(_ONES[int(c)] for c in m.group(2))}",
        s,
    )
    s = re.sub(r"\b(\d{1,9})\b", lambda m: _int_to_words(int(m.group(1))), s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def normalize_for_spoken_tts(text: str) -> str:
    """Expand temperatures, units, currencies, times, and symbols into natural spoken English for TTS."""
    s = str(text or "")
    s = re.sub(r"[*_`~]+", "", s)
    # Paired temperature parentheticals: "27°C (80°F)" -> "27 degrees Celsius, or 80 degrees Fahrenheit"
    s = re.sub(
        r"(-?\d+(?:\.\d+)?)\s*°?\s*C\s*\(\s*(-?\d+(?:\.\d+)?)\s*°?\s*F\s*\)",
        r"\1 degrees Celsius, or \2 degrees Fahrenheit",
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(
        r"(-?\d+(?:\.\d+)?)\s*°?\s*F\s*\(\s*(-?\d+(?:\.\d+)?)\s*°?\s*C\s*\)",
        r"\1 degrees Fahrenheit, or \2 degrees Celsius",
        s,
        flags=re.IGNORECASE,
    )
    # Standalone temperatures: "18°C", "18 °c", "18 C", "18C", "-5°F", "80 F"
    s = re.sub(r"(-?\d+(?:\.\d+)?)\s*°\s*C\b", r"\1 degrees Celsius", s, flags=re.IGNORECASE)
    s = re.sub(r"(-?\d+(?:\.\d+)?)\s*°\s*F\b", r"\1 degrees Fahrenheit", s, flags=re.IGNORECASE)
    s = re.sub(
        r"(-?\d+(?:\.\d+)?)\s*([CF])\b",
        lambda m: f"{m.group(1)} degrees {'Celsius' if m.group(2).upper() == 'C' else 'Fahrenheit'}",
        s,
    )
    s = re.sub(r"(-?\d+(?:\.\d+)?)\s*°", r"\1 degrees", s)

    # Currency ranges ("$2,400-$2,850" -> "$2,400 to $2,850") before negative/currency expansion
    s = re.sub(
        rf"([$₹€£]{_NUM_GROUPED_INT}(?:\.\d+)?)\s*[-–—]\s*([$₹€£]{_NUM_GROUPED_INT}(?:\.\d+)?)",
        r"\1 to \2",
        s,
    )

    # Speed, distance, weight, and data units after numbers (supports comma-grouped quantities like "42,000 lbs")
    for pat, spoken in (
        (r"km/h|kph", "kilometers per hour"),
        (r"mph", "miles per hour"),
        (r"m/s", "meters per second"),
        (r"GB", "gigabytes"),
        (r"MB", "megabytes"),
        (r"TB", "terabytes"),
        (r"KB", "kilobytes"),
        (r"GHz", "gigahertz"),
        (r"MHz", "megahertz"),
        (r"km", "kilometers"),
        (r"cm", "centimeters"),
        (r"mm", "millimeters"),
        (r"kg", "kilograms"),
        (r"lbs?", "pounds"),
        (r"ft", "feet"),
    ):
        s = re.sub(
            rf"(?<!\d)({_NUM_GROUPED_INT}(?:\.\d+)?)\s*(?:{pat})\b",
            lambda m, sp=spoken: f"{_number_to_words(m.group(1), year_style=False)} {sp}",
            s,
        )

    # Currencies (handles comma-grouped integers, 2-digit subunits, scales like "$5M" / "$2.5 million", and negatives)
    for sym, singular, plural, sub_sing, sub_plur in (
        (r"\$", "dollar", "dollars", "cent", "cents"),
        (r"₹", "rupee", "rupees", "paisa", "paise"),
        (r"€", "euro", "euros", "cent", "cents"),
        (r"£", "pound", "pounds", "penny", "pence"),
    ):
        s = re.sub(
            rf"(?<!\w)(-?){sym}({_NUM_GROUPED_INT}(?:\.\d+)?)\s+(thousand|million|billion|trillion)\b",
            lambda m, sg=singular, pl=plural: _currency_to_words(
                m.group(2), sg, pl, scale=m.group(3), negative=bool(m.group(1))
            ),
            s,
            flags=re.IGNORECASE,
        )
        s = re.sub(
            rf"(?<!\w)(-?){sym}({_NUM_GROUPED_INT}(?:\.\d+)?)([KMBT])\b",
            lambda m, sg=singular, pl=plural: _currency_to_words(
                m.group(2), sg, pl, scale=m.group(3), negative=bool(m.group(1))
            ),
            s,
        )
        s = re.sub(
            rf"(?<!\w)(-?){sym}({_NUM_GROUPED_INT}(?:\.\d+)?)",
            lambda m, sg=singular, pl=plural, ss=sub_sing, sp=sub_plur: _currency_to_words(
                m.group(2), sg, pl, sub_singular=ss, sub_plural=sp, negative=bool(m.group(1))
            ),
            s,
        )

    # Currency per-unit rates (e.g. "$2.85/mi" -> "two dollars and eighty five cents per mile", "$2,850/load")
    for u_pat, u_spoken in (
        (r"mi(?:le)?", "mile"),
        (r"hr|hour", "hour"),
        (r"lb|pound", "pound"),
        (r"kg", "kilogram"),
        (r"km", "kilometer"),
        (r"load", "load"),
        (r"day", "day"),
        (r"wk|week", "week"),
        (r"mo|month", "month"),
        (r"yr|year", "year"),
    ):
        s = re.sub(
            rf"\b(dollars?|cents?|rupees?|paise|paisa|euros?|pounds?|pence|penny)\s*/\s*(?:{u_pat})\b",
            rf"\1 per {u_spoken}",
            s,
            flags=re.IGNORECASE,
        )

    # Negative numbers ("-5 degrees Celsius" -> "minus 5 degrees Celsius")
    s = re.sub(rf"(?<!\w)-({_NUM_GROUPED_INT}(?:\.\d+)?)", r"minus \1", s)

    # Ensure AM / PM aren't spoken as the verb "am"
    s = re.sub(r"\b(\d{1,2}(?::\d{2})?)\s*a\.?m\.?\b", r"\1 A M", s, flags=re.IGNORECASE)
    s = re.sub(r"\b(\d{1,2}(?::\d{2})?)\s*p\.?m\.?\b", r"\1 P M", s, flags=re.IGNORECASE)
    s = s.replace("&", " and ")
    s = normalize_spoken_text(s)
    s = re.sub(r"\(\s*\)", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def align_chars_to_bpe_tokens(
    tokenizer: Any,
    text: str,
    *,
    max_bpe_tokens: int = 96,
    max_chars: int = 384,
) -> Tuple[List[int], List[int], List[int]]:
    """Return `(tok_ids, char_ids, tok_map)` aligning every ASCII character to its parent BPE token index."""
    norm = normalize_spoken_text(text)
    tok_ids = list(tokenizer.encode(norm, add_special_tokens=False))[:max_bpe_tokens]
    if not tok_ids:
        eos = getattr(tokenizer, "eos_token_id", None)
        tok_ids = [int(eos) if eos is not None else 151645]
    char_ids: List[int] = []
    tok_map: List[int] = []
    for m, tid in enumerate(tok_ids):
        piece = tokenizer.decode([tid], skip_special_tokens=False)
        if not piece:
            continue
        for ch in piece:
            if len(char_ids) >= max_chars:
                break
            code = ord(ch)
            char_ids.append(code if 32 <= code < 127 else 32)
            tok_map.append(m)
        if len(char_ids) >= max_chars:
            break
    if not char_ids:
        char_ids = [32]
        tok_map = [0]
    return tok_ids, char_ids, tok_map

_SLOW_CUE_RE = re.compile(
    r"\b(?:slow(?:er| down)?|talk(?:ing)?\s+(?:too\s+|really\s+|very\s+)?fast|speak\s+slow|easy\s+to\s+follow)\b",
    re.IGNORECASE,
)
_NORMAL_PACE_RE = re.compile(
    r"\b(?:normal\s+(?:speed|pace)|talk\s+normally|faster\s+is\s+fine|back\s+to\s+normal)\b",
    re.IGNORECASE,
)


def detect_pace_preference(user_text: str, current_style: str = "default") -> str:
    """Update conversational speaking-pace style when the user asks to slow down or return to normal."""
    txt = str(user_text or "")
    if _SLOW_CUE_RE.search(txt):
        return "slow"
    if _NORMAL_PACE_RE.search(txt):
        return "default"
    return current_style


def validate_v8_talker_npz(npz_path: Path) -> Dict[str, Any]:
    """Pure-NumPy integrity & schema validator for exported `L3Voice_4B_v8_MimiTalker_mlx.npz`."""
    raw = np.load(str(npz_path), allow_pickle=True)
    if "meta_json" not in raw.files:
        raise ValueError(f"Missing meta_json in {npz_path}")
    mj = raw["meta_json"]
    meta: Dict[str, Any] = json.loads(str(mj.item() if mj.ndim == 0 else mj[0]))
    if meta.get("arch") != "v8_mimi_streaming_talker":
        raise ValueError(f"Unexpected arch in {npz_path}: {meta.get('arch')}")
    req_keys = (
        "t8.speaker_emb.weight",
        "t8.style_emb.weight",
        "t8.audio_start_emb",
        "t8.hid_proj.weight",
        "t8.cb0_head.weight",
        "t8.depth.backbone_proj.weight",
        "t8.depth.cb_heads.6.weight",
    )
    for k in req_keys:
        if k not in raw.files:
            raise ValueError(f"Missing required v8 Talker key: {k}")
    if (
        "t8.phone_emb.weight" not in raw.files
        and "t8.char_emb.weight" not in raw.files
        and "t8.tok_proj.weight" not in raw.files
    ):
        raise ValueError("Missing t8.phone_emb.weight (v8.2), t8.char_emb.weight (v8.1), or t8.tok_proj.weight (v8.0)")
    for k in raw.files:
        arr = raw[k]
        if arr.dtype.kind == "f" and not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite values in v8 Talker weight: {k}")
    return meta


def _rms_norm(x: Any, w: Any, eps: float) -> Any:
    xf = x.astype(mx.float32)
    inv = mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + eps)
    return (xf * inv).astype(x.dtype) * w


def _rope_cos_sin(positions: Any, head_dim: int, theta: float, dtype: Any) -> Tuple[Any, Any]:
    half = head_dim // 2
    inv_freq = 1.0 / (theta ** (np.arange(0, half, dtype=np.float32) / float(half)))
    inv_mx = mx.array(inv_freq)
    angles = positions.astype(mx.float32)[:, None] * inv_mx[None, :]  # [L, half]
    emb = mx.concatenate([angles, angles], axis=-1)  # [L, head_dim]
    cos = mx.cos(emb).astype(dtype)[None, None, :, :]
    sin = mx.sin(emb).astype(dtype)[None, None, :, :]
    return cos, sin


def _apply_rope(x: Any, cos: Any, sin: Any) -> Any:
    half = x.shape[-1] // 2
    x_rot = mx.concatenate([-x[..., half:], x[..., :half]], axis=-1)
    return (x * cos) + (x_rot * sin)


def _sample_np_logits(
    arr: np.ndarray,
    *,
    temperature: float = 0.65,
    top_k: int = 32,
    rng: Optional[np.random.Generator] = None,
) -> int:
    """Fast numerically stable top-k temperature sampler over a 1D float32 logit array."""
    if temperature <= 0.0:
        return int(np.argmax(arr))
    scaled = arr / float(temperature)
    if 0 < top_k < len(scaled):
        idx = np.argpartition(scaled, -top_k)[-top_k:]
        vals = scaled[idx]
        vals = vals - float(np.max(vals))
        probs = np.exp(vals)
        probs = probs / float(np.sum(probs))
        gen = rng if rng is not None else np.random.default_rng()
        return int(gen.choice(idx, p=probs))
    scaled = scaled - float(np.max(scaled))
    probs = np.exp(scaled)
    probs = probs / float(np.sum(probs))
    gen = rng if rng is not None else np.random.default_rng()
    return int(gen.choice(len(probs), p=probs))


def _sample_mx_logits(
    logits_1d: Any,
    *,
    temperature: float = 0.65,
    top_k: int = 32,
    rng: Optional[np.random.Generator] = None,
) -> int:
    """Fast numerically stable top-k temperature sampler over a 1D MLX logit vector."""
    arr = np.array(logits_1d.astype(mx.float32), dtype=np.float32)
    return _sample_np_logits(arr, temperature=temperature, top_k=top_k, rng=rng)


class MLXMimiStreamingTalker:
    """Pure-MLX 12.5 Hz Streaming Speech Talker + Kyutai Mimi 24 kHz Streaming Decoder."""

    def __init__(
        self,
        npz_path: Path,
        *,
        mimi_repo: str = "kyutai/moshiko-pytorch-bf16",
        dtype: Any = None,
        load_mimi: bool = True,
    ) -> None:
        if mx is None:
            raise RuntimeError("MLX is required to instantiate MLXMimiStreamingTalker.")
        self.npz_path = Path(npz_path)
        self.dtype = dtype if dtype is not None else mx.bfloat16
        raw = np.load(str(self.npz_path), allow_pickle=True)
        mj = raw["meta_json"]
        self.meta: Dict[str, Any] = json.loads(str(mj.item() if mj.ndim == 0 else mj[0]))

        self.d_llm: int = int(self.meta.get("d_llm", 2560))
        self.d_model: int = int(self.meta.get("d_model", 768))
        self.n_layers: int = int(self.meta.get("n_layers", 12))
        self.n_heads: int = int(self.meta.get("n_heads", 12))
        self.n_kv_heads: int = int(self.meta.get("n_kv_heads", 4))
        self.head_dim: int = self.d_model // self.n_heads
        self.depth_d_model: int = int(self.meta.get("depth_d_model", 512))
        self.depth_n_layers: int = int(self.meta.get("depth_n_layers", 3))
        self.depth_n_heads: int = int(self.meta.get("depth_n_heads", 8))
        self.depth_n_kv_heads: int = int(self.meta.get("depth_n_kv_heads", 4))
        self.depth_head_dim: int = self.depth_d_model // self.depth_n_heads
        self.num_codebooks: int = int(self.meta.get("num_codebooks", 8))
        self.num_depth_steps: int = self.num_codebooks - 1
        self.audio_eos_id: int = int(self.meta.get("audio_eos_id", AUDIO_EOS_ID))
        self.rope_theta: float = float(self.meta.get("rope_theta", 10000.0))
        self.eps: float = float(self.meta.get("rms_norm_eps", 1e-6))

        self.w: Dict[str, Any] = {}
        for k in raw.files:
            if not k.startswith("t8."):
                continue
            name = k[3:]
            arr = raw[k]
            self.w[name] = mx.array(arr).astype(self.dtype)
        mx.eval(self.w)
        if "phone_emb.weight" in self.w:
            self.cond_mode: str = "ipa"
        elif "char_emb.weight" in self.w:
            self.cond_mode = "char"
        else:
            self.cond_mode = "bpe"
        self.is_char_aligned: bool = self.cond_mode in ("ipa", "char")

        self.mimi: Any = None
        if load_mimi:
            from mlx_audio.codec.models.mimi.mimi import Mimi

            self.mimi = Mimi.from_pretrained(mimi_repo)
            self.mimi.warmup()

    def _run_block(
        self,
        x: Any,
        prefix: str,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
        *,
        use_rope: bool,
        kv_cache: Optional[Tuple[Any, Any]] = None,
        pos_offset: int = 0,
    ) -> Tuple[Any, Tuple[Any, Any]]:
        w = self.w
        B, L, D = x.shape
        h_in = _rms_norm(x, w[f"{prefix}.attn_norm.weight"], self.eps)
        q = (h_in @ w[f"{prefix}.attn.q_proj.weight"].T).reshape(B, L, n_heads, head_dim).transpose(0, 2, 1, 3)
        k = (h_in @ w[f"{prefix}.attn.k_proj.weight"].T).reshape(B, L, n_kv_heads, head_dim).transpose(0, 2, 1, 3)
        v = (h_in @ w[f"{prefix}.attn.v_proj.weight"].T).reshape(B, L, n_kv_heads, head_dim).transpose(0, 2, 1, 3)

        if use_rope:
            positions = mx.arange(pos_offset, pos_offset + L)
            cos, sin = _rope_cos_sin(positions, head_dim, self.rope_theta, q.dtype)
            q = _apply_rope(q, cos, sin)
            k = _apply_rope(k, cos, sin)

        if kv_cache is not None:
            k = mx.concatenate([kv_cache[0], k], axis=2)
            v = mx.concatenate([kv_cache[1], v], axis=2)
        new_cache = (k, v)

        mask = "causal" if (L > 1 and kv_cache is None) else None
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=head_dim**-0.5, mask=mask)
        out = out.transpose(0, 2, 1, 3).reshape(B, L, D)
        x = x + (out @ w[f"{prefix}.attn.o_proj.weight"].T)

        f_in = _rms_norm(x, w[f"{prefix}.ffn_norm.weight"], self.eps)
        gate = nn.silu(f_in @ w[f"{prefix}.ffn.gate_proj.weight"].T)
        up = f_in @ w[f"{prefix}.ffn.up_proj.weight"].T
        x = x + ((gate * up) @ w[f"{prefix}.ffn.down_proj.weight"].T)
        return x, new_cache

    def _backbone_step(
        self,
        x: Any,
        kv_caches: Optional[List[Optional[Tuple[Any, Any]]]] = None,
        pos_offset: int = 0,
    ) -> Tuple[Any, List[Tuple[Any, Any]]]:
        new_caches: List[Tuple[Any, Any]] = []
        h = x
        for i in range(self.n_layers):
            prev = kv_caches[i] if kv_caches is not None else None
            h, nc = self._run_block(
                h,
                f"layers.{i}",
                self.n_heads,
                self.n_kv_heads,
                self.head_dim,
                use_rope=True,
                kv_cache=prev,
                pos_offset=pos_offset,
            )
            new_caches.append(nc)
        h = _rms_norm(h, self.w["norm.weight"], self.eps)
        return h, new_caches

    def _sample_depth_frame(
        self,
        z_t: Any,
        cb0: int,
        *,
        temperature: float = 0.55,
        top_k: int = 24,
        rng: Optional[np.random.Generator] = None,
    ) -> List[int]:
        w = self.w
        z_proj = z_t @ w["depth.backbone_proj.weight"].T  # [1, d_depth]
        caches: List[Optional[Tuple[Any, Any]]] = [None] * self.depth_n_layers
        frame = [int(cb0)]
        prev_cb = int(cb0)

        for k in range(self.num_depth_steps):
            pos_e = w["depth.depth_pos_emb.weight"][k : k + 1, :]
            tok_e = w[f"depth.cb_embs.{k}.weight"][prev_cb : prev_cb + 1, :]
            h = (z_proj + tok_e + pos_e) if k == 0 else (tok_e + pos_e)
            h = h[None, :, :]  # [1, 1, d_depth]
            for li in range(self.depth_n_layers):
                h, caches[li] = self._run_block(
                    h,
                    f"depth.layers.{li}",
                    self.depth_n_heads,
                    self.depth_n_kv_heads,
                    self.depth_head_dim,
                    use_rope=False,
                    kv_cache=caches[li],
                )
            h_n = _rms_norm(h[:, 0, :], w["depth.norm.weight"], self.eps)
            logits = (h_n @ w[f"depth.cb_heads.{k}.weight"].T)[0]
            mx.eval(logits)
            nxt = _sample_mx_logits(logits, temperature=temperature, top_k=top_k, rng=rng)
            frame.append(nxt)
            prev_cb = nxt
        return frame

    def stream_codes(
        self,
        text_cond: Any,
        h_llm: Optional[Any] = None,
        *,
        speaker: str = "assistant_nova",
        style: str = "default",
        max_frames: int = 180,
        min_frames: int = 5,
        temp_cb0: float = 0.25,
        top_k_cb0: int = 12,
        temp_depth: float = 0.15,
        top_k_depth: int = 8,
        repetition_penalty: float = 1.08,
        cancel_ev: Optional[Any] = None,
    ) -> Generator[List[int], None, None]:
        """Stream `[8]` Mimi codebooks per 80 ms frame in Pure-MLX."""
        w = self.w
        rng = np.random.default_rng()
        spk_id = SPEAKER_TO_ID.get(speaker, 0)
        sty_id = STYLE_TO_ID.get(style, 0)

        if self.cond_mode == "ipa":
            u_mx = (text_cond if isinstance(text_cond, mx.array) else mx.array(text_cond)).astype(mx.int32)
            if u_mx.ndim == 2:
                u_mx = u_mx[0]
            txt = w["phone_emb.weight"][u_mx][None, :, :]
        elif self.cond_mode == "char":
            c_mx = (text_cond if isinstance(text_cond, mx.array) else mx.array(text_cond)).astype(mx.int32)
            if c_mx.ndim == 2:
                c_mx = c_mx[0]
            txt = w["char_emb.weight"][c_mx][None, :, :]
        else:
            e_mx = (text_cond if isinstance(text_cond, mx.array) else mx.array(text_cond)).astype(self.dtype)
            if e_mx.ndim == 2:
                e_mx = e_mx[None, :, :]
            txt = _rms_norm(e_mx, w["tok_norm.weight"], self.eps) @ w["tok_proj.weight"].T

        if h_llm is not None:
            h_mx = (h_llm if isinstance(h_llm, mx.array) else mx.array(h_llm)).astype(self.dtype)
            if h_mx.ndim == 2:
                h_mx = h_mx[None, :, :]
            txt = txt + (_rms_norm(h_mx, w["hid_norm.weight"], self.eps) @ w["hid_proj.weight"].T)

        spk = w["speaker_emb.weight"][spk_id : spk_id + 1, :][None, :, :]
        sty = w["style_emb.weight"][sty_id : sty_id + 1, :][None, :, :]
        a_start = w["audio_start_emb"]
        prefix = mx.concatenate([spk, sty, txt, a_start], axis=1)  # [1, L + 3, D]
        pos = int(prefix.shape[1])

        h_out, kv_caches = self._backbone_step(prefix, kv_caches=None, pos_offset=0)
        z_t = h_out[:, -1, :]  # [1, D]

        recent_cb0: List[int] = []
        for step in range(int(max_frames)):
            if cancel_ev is not None and cancel_ev.is_set():
                break
            cb0_logits = (z_t @ w["cb0_head.weight"].T)[0].astype(mx.float32)
            mx.eval(cb0_logits)
            logits_np = np.array(cb0_logits, dtype=np.float32)
            if step < int(min_frames):
                logits_np[self.audio_eos_id] = -1e9
            if repetition_penalty > 1.0 and recent_cb0:
                for tok in set(recent_cb0[-8:]):
                    v = logits_np[tok]
                    logits_np[tok] = v / repetition_penalty if v > 0 else v * repetition_penalty
            cb0 = _sample_np_logits(logits_np, temperature=temp_cb0, top_k=top_k_cb0, rng=rng)
            if cb0 == self.audio_eos_id:
                break
            recent_cb0.append(cb0)

            frame = self._sample_depth_frame(z_t, cb0, temperature=temp_depth, top_k=top_k_depth, rng=rng)
            yield frame

            # Sum all 8 codebook embeddings for next temporal step
            nxt_emb = w["audio_in_embs.0.weight"][frame[0] : frame[0] + 1, :]
            for q in range(1, self.num_codebooks):
                nxt_emb = nxt_emb + w[f"audio_in_embs.{q}.weight"][frame[q] : frame[q] + 1, :]
            h_step, kv_caches = self._backbone_step(nxt_emb[None, :, :], kv_caches=kv_caches, pos_offset=pos)
            pos += 1
            z_t = h_step[:, 0, :]

    def stream_pcm_24k(
        self,
        e_tok: Any,
        h_llm: Optional[Any] = None,
        *,
        speaker: str = "assistant_nova",
        style: str = "default",
        **kwargs: Any,
    ) -> Generator[np.ndarray, None, None]:
        """Yield 80 ms (`1920`-sample) 24 kHz float32 PCM chunks in real time via Mimi `decode_step`."""
        if self.mimi is None:
            raise RuntimeError("Mimi decoder was not loaded (`load_mimi=False`).")
        self.mimi.reset_state()
        if hasattr(self.mimi, "upsample") and hasattr(self.mimi.upsample, "reset_state"):
            self.mimi.upsample.reset_state()
        for frame in self.stream_codes(e_tok, h_llm, speaker=speaker, style=style, **kwargs):
            tok_mx = mx.array(np.array(frame, dtype=np.int32).reshape(1, self.num_codebooks, 1))
            pcm_mx = self.mimi.decode_step(tok_mx)  # [1, 1, 1920]
            mx.eval(pcm_mx)
            yield np.array(pcm_mx[0, 0], dtype=np.float32)

    def synthesize_from_hidden(
        self,
        e_tok: Any,
        h_llm: Optional[Any] = None,
        *,
        speaker: str = "assistant_nova",
        style: str = "default",
        **kwargs: Any,
    ) -> Tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        chunks = list(self.stream_pcm_24k(e_tok, h_llm, speaker=speaker, style=style, **kwargs))
        wav = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        return wav, time.perf_counter() - t0

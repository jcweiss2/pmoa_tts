"""Dictionaries and decoding of the hash-indexed rows.

Each model has one dictionary in ``data/`` (``llama33.pkl.gz`` for train_L33 and case_study_100,
``deepseekr1.pkl.gz`` for train_DSR1). It maps every opaque identifier "h:<32 hex>" of the hash-indexed release to a
reconstruction instruction and the event's original integer timestamp:

    E  exact span of body.txt or aux.txt      L  local program (grammar pmoa-v4-local-grammar/1.0)
    D  lookup string                          F  demographics / diagnoses value

A dictionary is loaded only after its SHA-256 equals the pinned value, by an unpickler that refuses any code
reference, and stays columnar (sorted 16-byte identifiers plus integer columns) rather than a dict of dicts.
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import pickle
import re
import sys
from array import array
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

DEMOGRAPHIC_FIELDS = ("age", "sex", "ethnicity")
DICTIONARY_FORMAT = "pmoa-tts-reconstruction-dictionary/1"
ID_RE = re.compile(r"h:[0-9a-f]{32}")
LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/v1"


class ReconstructionError(RuntimeError):
    """The inputs cannot be rebuilt exactly (unexpected file or revision, failed download, unknown identifier...)."""


class DecodeError(ValueError):
    """A reconstruction instruction is malformed or violates the local grammar."""


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# ===================================================================================================== dictionaries

class _NoGlobals(pickle.Unpickler):
    """The dictionaries hold only dicts, lists, str, bytes and int: any code reference is refused."""

    def find_class(self, module, name):
        raise ReconstructionError(f"dictionary file refers to {module}.{name}; refusing to unpickle it")


def _ints(blob: bytes, code: str) -> array:
    values = array(code)
    if values.itemsize != {"i": 4, "q": 8}[code]:
        raise ReconstructionError(f"unsupported platform: array('{code}') has {values.itemsize} bytes")
    values.frombytes(blob)
    if sys.byteorder == "big":                           # stored little-endian
        values.byteswap()
    return values


class Dictionary:
    """Identifier -> reconstruction instruction of one model.

    Columnar and sorted by identifier: ``ids`` holds the 16-byte identifiers, and entry i has kind ``kind[i]``
    (E/L/D/F), view ``view[i]`` (b = body.txt, a = aux.txt), original timestamp ``time[i]`` and two integers:
    E: span [a, b) of the view; L: the program ``programs[a:b]`` = JSON [passage, parts]; D/F: lookup string a.
    It contains no PMCID, no event position and no grouping by article.

    The package file ``data/<name>.pkl.gz`` is unpickled only if its SHA-256 is ``sha256``, and kept only if its
    header names the dictionary format, the local grammar and the release ``release_id``."""

    def __init__(self, name: str, sha256: str, release_id: str):
        from importlib.resources import files
        path = files(__package__) / "data" / f"{name}.pkl.gz"
        if not path.is_file():
            raise ReconstructionError(f"{path} not found: reinstall the package (pip install .)")
        data = path.read_bytes()
        if _sha256(data) != sha256:
            if data.startswith(LFS_POINTER_PREFIX):
                raise ReconstructionError(f"{path} is a Git LFS pointer, not the dictionary: fetch the file with "
                                          "git-lfs (git lfs install; git lfs pull) and reinstall the package")
            raise ReconstructionError(f"{path}: SHA-256 {_sha256(data)} is not the expected {sha256}; "
                                      "the file was not loaded")
        obj = _NoGlobals(gzip.GzipFile(fileobj=io.BytesIO(data))).load()
        del data
        if not isinstance(obj, dict) or obj.get("format") != DICTIONARY_FORMAT or obj.get("name") != name \
                or obj.get("candidate_id") != release_id or obj.get("grammar") != GRAMMAR_ID:
            raise ReconstructionError(f"{path} is not the {name} dictionary of this release")
        self.name, n = name, obj["n_entries"]
        self.ids, self.kind, self.view = obj.pop("ids"), obj.pop("kind"), obj.pop("view")
        self.time, self.a, self.b = _ints(obj.pop("time"), "q"), _ints(obj.pop("a"), "i"), _ints(obj.pop("b"), "i")
        self.bucket, self.programs, self.strings = _ints(obj.pop("bucket"), "i"), obj.pop("programs"), obj.pop("strings")
        self.header = obj
        if not (len(self.ids) == 16 * n and len(self.kind) == len(self.view) == len(self.time) == len(self.a)
                == len(self.b) == n and len(self.bucket) == 65537 and self.bucket[65536] == n
                and len(self.strings) == obj["n_strings"]):
            raise ReconstructionError(f"{path}: inconsistent dictionary columns")

    def find(self, ident: str) -> int:
        """Entry number of an identifier "h:<32 hex>" (binary search within its 2-byte bucket)."""
        key = bytes.fromhex(ident[2:])
        p = key[0] << 8 | key[1]
        lo, end = self.bucket[p], self.bucket[p + 1]
        hi, ids = end, self.ids
        while lo < hi:
            mid = (lo + hi) >> 1
            if ids[16 * mid:16 * mid + 16] < key:
                lo = mid + 1
            else:
                hi = mid
        if lo < end and ids[16 * lo:16 * lo + 16] == key:
            return lo
        raise ReconstructionError(f"identifier {ident} is not in the {self.name} dictionary")

    def entry(self, ident: str) -> Dict[str, Any]:
        """The instruction of an identifier in the release notation, e.g. {"t": -720, "k": "E", "v": "b", "s": [..]}."""
        i = self.find(ident)
        k, t, a, b = self.kind[i], self.time[i], self.a[i], self.b[i]
        if k == "E":
            return {"t": t, "k": "E", "v": self.view[i], "s": [a, b]}
        if k == "L":
            unit, parts = json.loads(self.programs[a:b])
            return {"t": t, "k": "L", "v": self.view[i], "u": unit, "p": parts}
        return {"t": t, "k": "D", "d": a} if k == "D" else {"k": "F", "d": a}


# ===================================================================================================== decoder
# Tier E/L semantics of the validated iteration-4 decoder (decoder_v4.py, schema pmoa-tts-source-spans/2.0),
# copied without behavioural change: same offsets, token-boundary checks, grammar inventories and limits.

GRAMMAR_ID = "pmoa-v4-local-grammar/1.0"
CASE_OPS = frozenset({"l", "u", "c", "d"})
_ASCII_UPPER = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_ASCII_LOWER = "abcdefghijklmnopqrstuvwxyz"
_TO_LOWER = str.maketrans(_ASCII_UPPER, _ASCII_LOWER)
_TO_UPPER = str.maketrans(_ASCII_LOWER, _ASCII_UPPER)
_SUP = dict(zip("0123456789+-−=()ni", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁻⁼⁽⁾ⁿⁱ"))
_SUB = dict(zip("0123456789+-−=()", "₀₁₂₃₄₅₆₇₈₉₊₋₋₌₍₎"))
SCRIPT_TYPES = ("sup", "sub", "caret")
ABBR_SEPARATORS = frozenset(" -‐‑‒–/")
GRAMMAR: Dict[str, Any] = {
    "connectors": frozenset("a an the of to in on at for with by from as and".split()),
    "punct": frozenset(" ,.:;()[]'\"-/"),
    "morph_rules": frozenset("""
        s> >s es> >es ies>y y>ies es>is is>es
        ed> >ed d> >d ing> >ing ed>ing ing>ed e>ing ing>e ied>y y>ied
        rred>r r>rred tted>t t>tted pped>p p>pped rring>r r>rring tting>t t>tting pping>p p>pping
        ed>ion ion>ed ed>ation ation>ed e>ation ation>e >ion ion> e>ion ion>e ing>ion ion>ing
        tion>ed ed>tion ions>ed ed>ions ed>cation cation>ed ded>sion sion>ded ution>ved ved>ution
        ed>ment ment>ed d>ment ment>d >ment ment> ing>ement ement>ing ed>al al>ed e>al al>e
        ssion>tted tted>ssion ssion>t t>ssion ssion>tting tting>ssion
        ed>ence ence>ed ed>ance ance>ed nt>nce nce>nt ered>ration ration>ered er>ration ration>er
        bed>ption ption>bed be>ption ption>be ed>ure ure>ed ed>y y>ed >y y>
        is>ed ed>is e>is is>e tic>is is>tic ic>ia ia>ic ic>a a>ic tic>sis sis>tic is>ic ic>is
        ical>ery ery>ical ical>y y>ical ic>y y>ic ical>istry istry>ical ity>e e>ity
        um>al al>um al>a a>al ial>y y>ial en>inal inal>en le>ular ular>le as>atic atic>as
        our>or or>our ful> ization>ized ized>ization isation>ised ised>isation
    """.split()),
    "minor_words": frozenset("of and the for in on to with a an by at or".split()),
    "max_regions": 3, "max_transforms": 1, "max_scripts": 2, "max_connector_words": 2, "max_punct_chars": 4,
    "max_grounded_parts": 8, "max_passage_chars": 600, "region_gap_chars": 3, "min_stem": 3,
}


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def apply_case(text: str, op: str) -> str:
    """ASCII-only, length-preserving case operation (independent of Unicode tables)."""
    if op == "l":
        return text.translate(_TO_LOWER)
    if op == "u":
        return text.translate(_TO_UPPER)
    if op == "c":
        return text[:1].translate(_TO_UPPER) + text[1:]
    if op == "d":
        return text[:1].translate(_TO_LOWER) + text[1:]
    raise DecodeError(f"unknown case operation {op!r}")


def char_class(ch: str) -> int:
    """0 other, 1 letter, 2 decimal digit (superscript digits are not decimal digits)."""
    if ch.isalpha():
        return 1
    if ch.isdecimal():
        return 2
    return 0


def inside_token(text: str, pos: int) -> bool:
    """True if position ``pos`` cuts a letter run, a digit run, or a decimal number (1|.5, 1.|5, 1|,000)."""
    n = len(text)
    if pos <= 0 or pos >= n:
        return False
    a, b = char_class(text[pos - 1]), char_class(text[pos])
    if a and a == b:
        return True
    if a == 2 and text[pos] in ".," and pos + 1 < n and text[pos + 1].isdecimal():
        return True
    if b == 2 and text[pos - 1] in ".," and pos >= 2 and text[pos - 2].isdecimal():
        return True
    return False


def apply_morph_rule(word: str, rule: str, min_stem: int) -> str:
    if ">" not in rule:
        raise DecodeError(f"malformed suffix rule {rule!r}")
    old, new = rule.split(">", 1)
    if old and not word.endswith(old):
        raise DecodeError(f"suffix rule {rule!r} does not apply to the source word")
    stem = word[:len(word) - len(old)] if old else word
    if sum(1 for ch in stem if ch.isalpha()) < min_stem:
        raise DecodeError(f"suffix rule {rule!r} leaves a stem shorter than {min_stem} letters")
    return stem + new


def abbreviation(text: str, keep_minor: bool, minor_words) -> str:
    """Initial letters (upper-cased, ASCII) of the words of ``text`` in order; digit runs are kept whole."""
    out: List[str] = []
    k, n = 0, len(text)
    while k < n:
        ch = text[k]
        cls = char_class(ch)
        if cls == 0:
            if ch not in ABBR_SEPARATORS:
                raise DecodeError(f"initialism expansion contains {ch!r}; only words separated by spaces, "
                                  "hyphens or slashes are allowed")
            k += 1
            continue
        j = k
        while j < n and char_class(text[j]) == cls:
            j += 1
        word = text[k:j]
        if cls == 2:
            out.append(word)
        elif keep_minor or word.lower() not in minor_words:
            if word[0] not in _ASCII_UPPER and word[0] not in _ASCII_LOWER:
                raise DecodeError(f"initialism word {word!r} does not start with an ASCII letter")
            out.append(word[0].translate(_TO_UPPER))
        k = j
    result = "".join(out)
    if len(result) < 2:
        raise DecodeError("an initialism must have at least two characters")
    return result


def apply_script(piece: str, kind: str) -> str:
    if kind == "caret":
        return "^" + piece
    table = _SUP if kind == "sup" else _SUB if kind == "sub" else None
    if table is None:
        raise DecodeError(f"unknown script type {kind!r}")
    try:
        return "".join(table[ch] for ch in piece)
    except KeyError as exc:
        raise DecodeError(f"character {exc.args[0]!r} has no {kind}script form") from exc


def check_literal(literal: str, grammar: Dict[str, Any]) -> Tuple[int, int]:
    """Validate an inserted literal; return (connector words, punctuation characters)."""
    words = punct = 0
    k, n = 0, len(literal)
    while k < n:
        ch = literal[k]
        if ch.isspace():
            if ch != " ":
                raise DecodeError(f"literal whitespace {ch!r} is not allowed")
            k += 1
            continue
        if ch.isalpha():
            j = k
            while j < n and literal[j].isalpha():
                j += 1
            word = literal[k:j]
            if not (word.islower() or (word[0].isupper() and word[1:].islower())) or \
                    word.lower() not in grammar["connectors"]:
                raise DecodeError(f"literal word {word!r} is not an approved connector")
            words += 1
            k = j
            continue
        if ch.isdigit() or ch.isnumeric():
            raise DecodeError("digits may not be inserted as literals")
        if ch not in grammar["punct"]:
            raise DecodeError(f"literal character {ch!r} is not approved punctuation")
        punct += 1
        k += 1
    return words, punct


def _span(value: Any, where: str, limit: int, unit: Optional[Tuple[int, int]] = None) -> Tuple[int, int, Optional[str]]:
    if not isinstance(value, (list, tuple)) or len(value) not in (2, 3) or not all(_is_int(x) for x in value[:2]):
        raise DecodeError(f"{where}: expected [start, end] or [start, end, op], got {value!r}")
    start, end = value[0], value[1]
    if not 0 <= start < end <= limit:
        raise DecodeError(f"{where}: interval [{start}, {end}) outside text of length {limit}")
    if unit is not None and not (unit[0] <= start and end <= unit[1]):
        raise DecodeError(f"{where}: interval [{start}, {end}) outside the declared local passage {list(unit)}")
    op = None
    if len(value) == 3:
        op = value[2]
        if not isinstance(op, str) or op not in CASE_OPS:
            raise DecodeError(f"{where}: unknown case operation {op!r}")
    return start, end, op


def count_regions(ranges: Sequence[Tuple[int, int]], text: str, gap: int) -> int:
    """Distinct source regions: ranges merge when separated only by <= gap non-alphanumeric characters."""
    regions = 0
    cur_end = None
    for start, end in sorted(ranges):
        if cur_end is not None and (start <= cur_end or (start - cur_end <= gap and
                                                          not any(ch.isalnum() for ch in text[cur_end:start]))):
            cur_end = max(cur_end, end)
            continue
        regions += 1
        cur_end = end
    return regions


def decode_exact(text: str, span: Any, where: str = "exact") -> str:
    start, end, op = _span(span, where, len(text))
    if op is not None:
        raise DecodeError(f"{where}: exact extraction cannot carry an operation")
    if inside_token(text, start) or inside_token(text, end):
        raise DecodeError(f"{where}: exact span [{start}, {end}) cuts a word or number")
    return text[start:end]


def decode_local(text: str, unit: Any, parts: Any, where: str = "local") -> str:
    """Rebuild a tier-L event; raises DecodeError if any part violates grammar pmoa-v4-local-grammar/1.0."""
    grammar = GRAMMAR
    n = len(text)
    us, ue, uop = _span(unit, f"{where} passage", n)
    if uop is not None:
        raise DecodeError(f"{where}: passage cannot carry an operation")
    if ue - us > grammar["max_passage_chars"]:
        raise DecodeError(f"{where}: passage longer than {grammar['max_passage_chars']} characters")
    if not isinstance(parts, list) or not parts:
        raise DecodeError(f"{where}: parts must be a non-empty list")
    pieces: List[str] = []
    grounded: List[Tuple[int, int, str]] = []     # (start, end, kind) in program order
    transforms = scripts = words = punct = 0
    for k, part in enumerate(parts):
        w = f"{where} part {k}"
        if isinstance(part, str):
            if not part:
                raise DecodeError(f"{w}: empty literal")
            a, b = check_literal(part, grammar)
            words += a
            punct += b
            pieces.append(part)
            continue
        if isinstance(part, list):
            s, e, op = _span(part, w, n, (us, ue))
            piece = text[s:e]
            if not any(ch.isalnum() for ch in piece):
                raise DecodeError(f"{w}: a slice must contain a letter or digit (punctuation is inserted as literal)")
            pieces.append(apply_case(piece, op) if op else piece)
            grounded.append((s, e, "slice"))
            continue
        if not isinstance(part, dict):
            raise DecodeError(f"{w}: unknown part {part!r}")
        if "m" in part:
            if set(part) != {"m", "r"} or not isinstance(part["r"], str) or part["r"] not in grammar["morph_rules"]:
                raise DecodeError(f"{w}: suffix rule must be one of the grammar's rules, got {part!r}")
            s, e, op = _span(part["m"], w, n, (us, ue))
            word = text[s:e]
            if not word.isalpha() or (s > 0 and text[s - 1].isalpha()) or (e < n and text[e].isalpha()):
                raise DecodeError(f"{w}: a suffix rule applies to one complete source word")
            pieces.append(apply_morph_rule(apply_case(word, op) if op else word, part["r"], grammar["min_stem"]))
            grounded.append((s, e, "morph"))
            transforms += 1
            continue
        if "ab" in part:
            if not set(part) <= {"ab", "all"} or part.get("all", 1) != 1:
                raise DecodeError(f"{w}: malformed initialism {part!r}")
            s, e, op = _span(part["ab"], w, n, (us, ue))
            if op is not None:
                raise DecodeError(f"{w}: an initialism cannot carry a case operation")
            if inside_token(text, s) or inside_token(text, e) or char_class(text[s]) == 0 or char_class(text[e - 1]) == 0:
                raise DecodeError(f"{w}: an initialism expansion must start and end with complete words")
            pieces.append(abbreviation(text[s:e], "all" in part, grammar["minor_words"]))
            grounded.append((s, e, "abbr"))
            transforms += 1
            continue
        if "sc" in part:
            if set(part) != {"sc", "t"} or part["t"] not in SCRIPT_TYPES:
                raise DecodeError(f"{w}: malformed script part {part!r}")
            s, e, op = _span(part["sc"], w, n, (us, ue))
            if op is not None:
                raise DecodeError(f"{w}: a script part cannot carry a case operation")
            piece = text[s:e]
            if part["t"] == "caret" and not all(ch.isdecimal() or ch in "+-−" for ch in piece):
                raise DecodeError(f"{w}: caret notation applies to digits and signs only")
            pieces.append(apply_script(piece, part["t"]))
            grounded.append((s, e, "script"))
            scripts += 1
            continue
        raise DecodeError(f"{w}: unknown part type {sorted(part)}")
    if not grounded:
        raise DecodeError(f"{where}: event has no source part (literal-only events are not permitted)")
    # token boundaries: grounded parts never cut a word or number, except at the edge of a script part
    for k, (s, e, kind) in enumerate(grounded):
        prev_kind = grounded[k - 1][2] if k > 0 else None
        next_kind = grounded[k + 1][2] if k + 1 < len(grounded) else None
        if inside_token(text, s) and kind != "script" and not (prev_kind == "script" and grounded[k - 1][1] == s):
            raise DecodeError(f"{where}: part starting at {s} cuts a word or number")
        if inside_token(text, e) and kind != "script" and not (next_kind == "script" and grounded[k + 1][0] == e):
            raise DecodeError(f"{where}: part ending at {e} cuts a word or number")
    limits = (("max_transforms", transforms), ("max_scripts", scripts), ("max_connector_words", words),
              ("max_punct_chars", punct), ("max_grounded_parts", len(grounded)),
              ("max_regions", count_regions([(s, e) for s, e, _ in grounded], text, grammar["region_gap_chars"])))
    for key, value in limits:
        if value > grammar[key]:
            raise DecodeError(f"{where}: {key.replace('max_', '')} = {value} exceeds the grammar limit {grammar[key]}")
    result = "".join(pieces)
    if not any(ch.isalnum() for ch in result):
        raise DecodeError(f"{where}: reconstructed event has no letter or digit")
    return result


def _field(value: Any, d: Dictionary, where: str) -> Optional[str]:
    if value is None:
        return None
    if not isinstance(value, str) or not ID_RE.fullmatch(value):
        raise ReconstructionError(f"{where}: expected an identifier h:<32 hex>, got {value!r}")
    i = d.find(value)
    if d.kind[i] != "F":
        raise ReconstructionError(f"{where}: {value} is an event identifier, not a field value")
    return d.strings[d.a[i]]


def decode_row(row: Dict[str, Any], pins: Dict[str, Dict[str, Any]], d: Dictionary,
               read_text: Callable[[str, Dict[str, Any]], str]) -> Dict[str, Any]:
    """The readable row of a CC BY-NC-ND article from its hash-indexed row. ``pins`` holds the article's source pins
    ({"body": pin, "aux": pin}); ``read_text(pmcid, pin)`` returns the verified source text of a pin."""
    pmcid, series = row["case_report_id"], row["textual_timeseries"]
    if not isinstance(series, list):
        raise ReconstructionError(f"{pmcid}: textual_timeseries is not a list")
    entries, views = [], set()
    for k, item in enumerate(series):
        ev = item.get("event") if isinstance(item, dict) else None
        if item is None or item.get("time") is not None or not isinstance(ev, str) or not ID_RE.fullmatch(ev):
            raise ReconstructionError(f"{pmcid} event {k}: expected an identifier with time = null, got {item!r} "
                                      "(is this the hash-indexed revision of the dataset?)")
        i = d.find(ev)
        if d.kind[i] not in "ELD":
            raise ReconstructionError(f"{pmcid} event {k}: {ev} is a field value, not an event")
        if d.kind[i] != "D":
            views.add(d.view[i])
        entries.append(i)
    texts = {}
    for code, view in (("b", "body"), ("a", "aux")):
        if code in views:
            if view not in pins:
                raise ReconstructionError(f"{pmcid}: an event uses {view} text but the source table has no pin")
            texts[code] = read_text(pmcid, pins[view])
    out = []
    for k, i in enumerate(entries):
        kind, a, b = d.kind[i], d.a[i], d.b[i]
        try:
            if kind == "E":
                text = decode_exact(texts[d.view[i]], [a, b])
            elif kind == "L":
                unit, parts = json.loads(d.programs[a:b])
                text = decode_local(texts[d.view[i]], unit, parts)
            else:
                text = d.strings[a]
        except DecodeError as exc:
            raise ReconstructionError(f"{pmcid} event {k}: {exc}") from exc
        out.append({"event": text, "time": d.time[i]})
    demo, diag = row["demographics"], row["diagnoses"]
    if demo is not None:
        if not isinstance(demo, dict) or set(demo) != set(DEMOGRAPHIC_FIELDS):
            raise ReconstructionError(f"{pmcid}: malformed demographics")
        demo = {k: _field(demo[k], d, f"{pmcid} demographics.{k}") for k in DEMOGRAPHIC_FIELDS}
    if diag is not None:
        diag = [_field(v, d, f"{pmcid} diagnoses[{j}]") for j, v in enumerate(diag)]
    return {"pmc_id": row["pmc_id"], "case_report_id": pmcid, "textual_timeseries": out,
            "demographics": demo, "diagnoses": diag}

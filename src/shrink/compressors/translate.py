"""Translate mode: prose in any language becomes English, with a local model.

Most tokenizers are trained mostly on English, so the same sentence costs more
tokens in other languages (Ukrainian about 1.5-2.4x in ``o200k_base``). This
mode translates prose with NLLB-200 (CTranslate2, CPU, int8).

**Experimental.** Machine translation can change what a text says, including
turning an instruction around. The checks below catch lost pieces, not wrong
words:

* code blocks, inline code, URLs, e-mail addresses, paths and code-like
  identifiers are swapped for markers before translation and put back after;
* a unit (heading, list item, paragraph) is translated only if its language is
  detected (fastText ``lid.176``) as something other than English, one sentence
  at a time, keeping its lines;
* a unit is kept only if every sentence came back with its markers and digits,
  is neither much shorter than the original nor a repeating loop, still has a
  negation where the original had one, and the result has fewer tokens.

Otherwise the original text stays. Code, JSON files and service blocks such as
``<system-reminder>`` are never touched. The output ends with a note that it was
machine-translated.
The model is fetched once with ``shrink --download translate``; nothing goes
over the network while translating.
"""

from __future__ import annotations

import os
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from shrink import messages
from shrink.compressors.base import Step
from shrink.compressors.text import fenced_segments
from shrink.document import Document

HELP = """\
Experimental: prose in any language becomes English (NLLB-200, local, CPU).
Applies to text and logs; code, JSON files and <system-reminder>-like blocks are
left alone. The level does not matter. Machine translation can change the
meaning, including negations: check anything that must be exact.

Headings, list items and paragraphs are translated sentence by sentence, and only
if their language is not English. Code blocks, inline code, URLs, e-mails, paths
and identifiers are protected. A unit is translated only if every sentence came
back complete (markers, numbers, length, negations) and it costs fewer tokens;
otherwise the original stays. A note after the output says it was translated.

Needs `pip install -e ".[translate]"` in the shrink folder and, once, `shrink --download
translate` (about 630 MB). The NLLB weights are licensed CC-BY-NC-4.0
(non-commercial)."""

# fastText language code -> NLLB-200 (FLORES-200) code
NLLB_CODES = {
    "af": "afr_Latn", "am": "amh_Ethi", "ar": "arb_Arab", "az": "azj_Latn",
    "be": "bel_Cyrl", "bg": "bul_Cyrl", "bn": "ben_Beng", "bs": "bos_Latn",
    "ca": "cat_Latn", "cs": "ces_Latn", "cy": "cym_Latn", "da": "dan_Latn",
    "de": "deu_Latn", "el": "ell_Grek", "eo": "epo_Latn", "es": "spa_Latn",
    "et": "est_Latn", "eu": "eus_Latn", "fa": "pes_Arab", "fi": "fin_Latn",
    "fr": "fra_Latn", "ga": "gle_Latn", "gl": "glg_Latn", "gu": "guj_Gujr",
    "he": "heb_Hebr", "hi": "hin_Deva", "hr": "hrv_Latn", "hu": "hun_Latn",
    "hy": "hye_Armn", "id": "ind_Latn", "is": "isl_Latn", "it": "ita_Latn",
    "ja": "jpn_Jpan", "ka": "kat_Geor", "kk": "kaz_Cyrl", "km": "khm_Khmr",
    "ko": "kor_Hang", "ky": "kir_Cyrl", "lt": "lit_Latn", "lv": "lvs_Latn",
    "mk": "mkd_Cyrl", "ml": "mal_Mlym", "mn": "khk_Cyrl", "mr": "mar_Deva",
    "ms": "zsm_Latn", "my": "mya_Mymr", "ne": "npi_Deva", "nl": "nld_Latn",
    "nn": "nno_Latn", "no": "nob_Latn", "pa": "pan_Guru", "pl": "pol_Latn",
    "pt": "por_Latn", "ro": "ron_Latn", "ru": "rus_Cyrl", "si": "sin_Sinh",
    "sk": "slk_Latn", "sl": "slv_Latn", "sq": "als_Latn", "sr": "srp_Cyrl",
    "sv": "swe_Latn", "sw": "swh_Latn", "ta": "tam_Taml", "te": "tel_Telu",
    "tg": "tgk_Cyrl", "th": "tha_Thai", "tl": "tgl_Latn", "tr": "tur_Latn",
    "uk": "ukr_Cyrl", "ur": "urd_Arab", "uz": "uzn_Latn", "vi": "vie_Latn",
    "zh": "zho_Hans",
}  # fmt: skip
TARGET = "eng_Latn"
MIN_LETTERS = 3
LATIN_MIN_CONFIDENCE = 0.7  # Latin-script text is often English mixed with names
MAX_PIECE_CHARS = 400  # NLLB was trained on sentences; long ones are split
MAX_INPUT_TOKENS = 1000  # CTranslate2 silently drops input past 1024 tokens
MAX_OUTPUT_TOKENS = 512
MIN_LENGTH_RATIO = 0.4  # a shorter translation has lost something
MIN_RATIO_CHARS = 30  # too short a source to judge by length
WRAPPED_CHARS = 50  # a shorter line was not broken by a line-width limit

#: Written after the output when anything was translated.
NOTE = "\n[Parts of the text above were machine-translated into English and may be inaccurate.]\n"

# Markers the model copies verbatim (measured: "⟦0⟧" came back as "⁇ 0 ⁇",
# "__0__", "<0>", "[0]" survived 5/5); "__0__" never occurs in ordinary prose.
_MARK = "__{}__"
_MARK_RE = re.compile(r"__(\d+)__")
# Characters missing from the NLLB vocabulary come back as the unknown token;
# their ASCII forms survive (measured on the model's sentencepiece vocabulary).
_MODEL_SAFE = str.maketrans({
    chr(0x2014): "-", chr(0x2013): "-", chr(0x2012): "-", chr(0x2212): "-",
    chr(0xAB): '"', chr(0xBB): '"', chr(0x201C): '"', chr(0x201D): '"', chr(0x201E): '"',
    chr(0x2018): "'", chr(0x2019): "'", chr(0x02BC): "'", chr(0xA0): " ",
})  # fmt: skip
_UNKNOWN = chr(0x2047)
_PROTECT = re.compile(
    r"`[^`\n]+`"  # inline code
    r"|\]\([^)\s]*\)"  # markdown link target
    r"|<[^<>\s][^<>]*>"  # html tag or <placeholder>
    r"|https?://\S+|www\.\S+"  # urls
    r"|[\w.+-]+@[\w-]+\.[\w.-]+"  # e-mail
    r"|(?:[A-Za-z]:)?[\w.-]*[/\\][\w./\\-]+"  # paths
    r"|--?[A-Za-z][\w-]*"  # command-line flags
    r"|\{[^{}\s]*\}|%[sdif]"  # format placeholders
    r"|\b\w*[_.]\w+\b"  # snake_case, dotted.names, file.ext
    r"|\b[a-z]+[A-Z]\w*\b|\b[A-Z]\w*[A-Z]\w*\b"  # camelCase, CamelCase, ACRONYMS
    r"|\b\w+\(\)"  # calls
)
_PREFIX = re.compile(r"^(\s{0,3}(?:#{1,6}\s+|>\s?)*(?:[-*+]\s+(?:\[[ xX]\]\s+)?|\d+[.)]\s+)?)")
_SENTENCE = re.compile(r"(?<=[.!?…])\s+|(?<=[\u3002\uff01\uff1f])")
_CLAUSE = re.compile(r"(?<=[;,:])\s+|(?<=[\uff1b\uff0c\u3001\uff1a])")
# Elements an agent adds around the user's text (<system-reminder>, <user_instructions>,
# <INSTRUCTIONS>): instructions that must reach the model as written. Ordinary HTML
# tags have neither "-" nor "_" and are not all capitals.
# A closed element anywhere; an unclosed one only when its tag stands on a line of
# its own (``<FILE_PATH>`` in a sentence is a placeholder).
_TAG = r"(?:[a-z]+(?:[-_][a-z]+)+|[A-Z][A-Z_]{3,})"
_SERVICE = re.compile(
    rf"<(?P<tag>{_TAG})(?:\s[^<>]*)?>.*?</(?P=tag)>"
    rf"|^[ \t]*<{_TAG}(?:\s[^<>]*)?>[ \t]*$.*\Z",
    re.S | re.M,
)
_LOOP = re.compile(r"\b(\w+(?:[^\w\n]+\w+){0,3}?)(?:[^\w\n]+\1\b){3,}", re.I)
_ENGLISH_NEGATION = re.compile(
    r"\b(?:no|not|never|none|nothing|nobody|nowhere|neither|nor|without|cannot|avoid\w*|"
    r"refrain|forbidden|prohibited|banned|unable|unavailable|unknown|unnecessary|unused|"
    r"unless|disabled?|impossible|fail(?:s|ed)? to|failure)\b"
    r"|n't\b|n\u2019t\b|-free\b|\b(?!wireless)\w{3,}less\b",
    re.I,
)
# Negation words by NLLB language (not the "without" ones, whose translations
# are often "offline", "-free" and the like): if the source has one and the English has none,
# the sentence was turned around or cut. Languages not listed are not checked.
_NEGATION = {
    "ukr": r"\b(?:не|ні|ніколи|нічого|нічому|нічим|ніхто|нікого|нікому|ніким|ніяк\w*|жоден|"
    r"жодн\w+|немає|нема|заборонен\w*|забороняєт\w*)\b",
    "rus": r"\b(?:не|нет|ни|никогда|ничего|ничему|ничем|никто|никого|никому|никем|никак\w*|"
    r"нельзя|запрещ\w+)\b",
    "bel": r"\b(?:не|ні|ніколі|няма)\b",
    "bul": r"\b(?:не|няма|никога|нищо)\b",
    "pol": r"\b(?:nie|nigdy|nic|nikt|żaden|żadn\w+)\b",
    "deu": r"\b(?:nicht|kein\w*|nie|niemals|nichts|niemand)\b",
    "fra": r"\b(?:ne|pas|jamais|rien|aucun\w*)\b|\bn['\u2019]",
    "spa": r"\b(?:no|nunca|jamás|nada|nadie|ningún|ningun[ao])\b",
    "ita": r"\b(?:non|mai|niente|nulla|nessun\w*)\b",
    "por": r"\b(?:não|nunca|jamais|nada|ninguém|nenhum\w*)\b",
    "nld": r"\b(?:niet|geen|nooit|niets|niemand)\b",
    "swe": r"\b(?:inte|ej|aldrig|ingen|inget)\b",
    "nob": r"\b(?:ikke|aldri|ingen|ingenting)\b",
    "nno": r"\b(?:ikkje|aldri|ingen)\b",
    "dan": r"\b(?:ikke|aldrig|ingen|intet)\b",
    "jpn": r"ない|ません|ぬこと|禁止",
    "zho": r"[不没沒勿無无]|禁止|别",
    "kor": r"않|못 |지 마|금지",
    "arb": r"\b(?:لا|لم|لن|ليس)\b",
    "heb": r"\b(?:לא|אל|אין)\b",
    "hin": r"नहीं|मत |बिना",
}
_NEGATIONS = {code: re.compile(pattern, re.I) for code, pattern in _NEGATION.items()}
_DIGITS = re.compile(r"\d")
_LETTER = re.compile(r"[^\W\d_]")


class Backend(Protocol):
    def detect(self, text: str) -> tuple[str, float]:
        """Language code (fastText) and confidence."""

    def translate(self, texts: list[str], sources: list[str]) -> list[str]:
        """Translate ``texts`` (NLLB source codes in ``sources``) to English."""


class TranslatorUnavailableError(RuntimeError):
    pass


class NllbBackend:
    """NLLB-200 through CTranslate2, fastText ``lid.176`` for language detection."""

    def __init__(self, folder: Path) -> None:
        try:
            import ctranslate2
            import fasttext
            import sentencepiece
        except ImportError as exc:
            raise TranslatorUnavailableError(
                'translation needs: pip install -e ".[translate]" in the shrink folder'
            ) from exc
        from shrink.models import NLLB_DIR, translate_ready

        if not translate_ready():
            raise TranslatorUnavailableError(
                "the translation model is not downloaded: shrink --download translate"
            )
        model = folder / NLLB_DIR
        self._translator = ctranslate2.Translator(
            str(model),
            device="cpu",
            compute_type="int8",
            intra_threads=min(os.cpu_count() or 1, 8),
        )
        self._sp = sentencepiece.SentencePieceProcessor(
            model_file=str(model / "sentencepiece.bpe.model")
        )
        self._lid = fasttext.load_model(str(folder / "lid.176.ftz"))

    def detect(self, text: str) -> tuple[str, float]:
        labels, scores = self._lid.predict(text.replace("\n", " "), k=1)
        return str(labels[0]).removeprefix("__label__"), float(scores[0])

    def translate(self, texts: list[str], sources: list[str]) -> list[str]:
        if not texts:
            return []
        batch = [
            [source, *self._sp.encode(text.translate(_MODEL_SAFE), out_type=str), "</s>"]
            for text, source in zip(texts, sources, strict=True)
        ]
        results = self._translator.translate_batch(
            batch,
            target_prefix=[[TARGET]] * len(batch),
            beam_size=1,  # greedy: deterministic, fastest
            max_decoding_length=MAX_OUTPUT_TOKENS,
            max_batch_size=32,
        )
        out = []
        for tokens, result in zip(batch, results, strict=True):
            hypothesis = result.hypotheses[0]
            cut = len(tokens) > MAX_INPUT_TOKENS or len(hypothesis) >= MAX_OUTPUT_TOKENS
            decoded = self._sp.decode(hypothesis[1:])
            # "⁇" is the model's unknown token: something was lost, so give up on that piece.
            out.append("" if cut or _UNKNOWN in decoded else decoded)
        return out


def load_backend() -> Backend:
    from shrink.models import translate_dir

    return NllbBackend(translate_dir())


# ------------------------------------------------------------------ the mode


@dataclass
class _Piece:
    """One sentence as it goes to the model; ``marks`` are the spans taken out of
    its line, by marker number."""

    body: str
    marks: list[str]


@dataclass
class _Unit:
    """A heading, list item or paragraph. ``rows`` are its lines (soft-wrapped ones
    joined), each an indent and the sentences on it."""

    lines: list[str]
    prefix: str
    rows: list[tuple[str, list[_Piece]]]

    @property
    def body(self) -> str:
        return " ".join(piece.body for _, pieces in self.rows for piece in pieces)


class TranslateCompressor:
    name = "translate"
    summary = "prose in any language becomes English (local NLLB model, experimental)"
    help = HELP

    def __init__(
        self,
        backend: Backend | None = None,
        *,
        only: frozenset[str] | None = None,
        count: Callable[[str], int] | None = None,
        warn: Callable[[str], None] = messages.warn,
    ) -> None:
        self._backend = backend
        self._only = only
        self._count = count
        self._warn = warn
        self._unavailable = False
        self.translated = False  # whether any document came out translated

    def compress(self, doc: Document, level: int) -> Document:
        if not _applies(doc):
            return doc
        backend = self._get_backend()
        if backend is None:
            return doc
        text = translate_text(doc.text, backend, self._tokens, only=self._only)
        if text == doc.text:
            return doc
        self.translated = True
        return doc.with_text(text)

    def trace(self, doc: Document, level: int) -> list[Step]:
        return [Step(self.name, self.compress(doc, level))]

    def note(self) -> Document | None:
        """The notice to write after the output, if anything was translated."""
        return Document(NOTE, path="(translation note)") if self.translated else None

    def _get_backend(self) -> Backend | None:
        if self._backend is None and not self._unavailable:
            try:
                self._backend = load_backend()
            except TranslatorUnavailableError as exc:
                self._unavailable = True
                self._warn(f"translate: {exc}; text left as it is")
        return self._backend

    def _tokens(self, text: str) -> int:
        if self._count is None:
            from shrink.observability.stats import make_counter

            counter = make_counter()
            if counter.approximate:
                self._warn(
                    "translate: no exact tokenizer (shrink --download tokenizer), so "
                    "'costs fewer tokens' is judged by characters / 4"
                )
            self._count = counter.count
        return self._count(text)


def _applies(doc: Document) -> bool:
    """Prose and logs only: source code in any language and diffs stay as written."""
    from shrink.compressors.auto import choose_mode
    from shrink.compressors.text import is_code_path, is_verbatim

    if is_code_path(doc.path) or is_verbatim(doc):
        return False
    return choose_mode(doc) in ("text", "log")


def translate_text(
    text: str,
    backend: Backend,
    count: Callable[[str], int],
    *,
    only: frozenset[str] | None = None,
) -> str:
    if not text.strip():
        return text
    pure_crlf = "\r\n" in text and "\n" not in text.replace("\r\n", "")
    joined = text.replace("\r\n", "\n")
    out: list[str] = []
    position = 0
    # Tags inside a fenced block are code, not elements around the text.
    for block in _SERVICE.finditer(_without_code(joined)):
        out.append(_translate_part(joined[position : block.start()], backend, count, only))
        out.append(joined[block.start() : block.end()])
        position = block.end()
    out.append(_translate_part(joined[position:], backend, count, only))
    result = "".join(out)
    if result == joined:
        return text  # with its own mix of line endings
    return result.replace("\n", "\r\n") if pure_crlf else result


def _without_code(text: str) -> str:
    """``text`` with the fenced blocks blanked out, every position unchanged."""
    out: list[str] = []
    for is_code, segment in fenced_segments(text.split("\n")):
        out += [" " * len(line) for line in segment] if is_code else segment
    return "\n".join(out)


def _translate_part(
    text: str, backend: Backend, count: Callable[[str], int], only: frozenset[str] | None
) -> str:
    if not text.strip():
        return text
    body = text.rstrip(" \t")  # the space before an element that follows stays
    tail, text = text[len(body) :], body
    out_parts: list[list[str] | _Unit] = []
    for is_code, segment in fenced_segments(text.split("\n")):
        if is_code:
            out_parts.append(segment)
        else:
            out_parts.extend(_units(segment))
    units = [part for part in out_parts if isinstance(part, _Unit)]
    _translate_units(units, backend, count, only)
    result: list[str] = []
    for part in out_parts:
        result.extend(part.lines if isinstance(part, _Unit) else part)
    return "\n".join(result) + tail


def _units(lines: list[str]) -> list[list[str] | _Unit]:
    """Group prose lines into headings, list items and paragraphs."""
    out: list[list[str] | _Unit] = []
    current: list[str] = []

    def flush() -> None:
        if current:
            out.append(_make_unit(current.copy()))
            current.clear()

    for line in lines:
        if not line.strip() or _is_literal(line):
            flush()
            out.append([line])
            continue
        prefix = _PREFIX.match(line)
        starts_item = prefix is not None and prefix.group(1).strip() != ""
        if starts_item or line.lstrip().startswith("#"):
            flush()
        current.append(line)
        if line.lstrip().startswith("#"):
            flush()  # a heading is always a unit of its own
    flush()
    return out


def _is_literal(line: str) -> bool:
    """Lines that are not running prose: tables, indented code, html, rules."""
    stripped = line.strip()
    return (
        line.startswith(("    ", "\t"))
        or stripped.startswith(("|", "<"))
        or set(stripped) <= set("-=*_ ")
    )


def _make_unit(lines: list[str]) -> _Unit:
    match = _PREFIX.match(lines[0])
    prefix = match.group(1) if match else ""
    rows: list[tuple[str, str]] = [("", lines[0][len(prefix) :].strip())]
    for line in lines[1:]:
        stripped = line.strip()
        if _continues(rows[-1][1], stripped):
            rows[-1] = (rows[-1][0], f"{rows[-1][1]} {stripped}")
        else:
            rows.append((line[: len(line) - len(line.lstrip())], stripped))
    return _Unit(lines, prefix, [(indent, _pieces(row)) for indent, row in rows])


def _continues(previous: str, line: str) -> bool:
    """A sentence wrapped onto the next line, as opposed to a line of its own
    (an address, a field per line, a list without bullets)."""
    if not previous or not line[:1].islower() or previous.endswith((".", "!", "?", "…", ":", ";")):
        return False
    return len(previous) >= WRAPPED_CHARS or previous.endswith(",")


def _pieces(row: str) -> list[_Piece]:
    """The sentences of a line, with its protected spans swapped for markers."""
    marks: list[str] = []

    def protect(found: re.Match[str]) -> str:
        marks.append(found.group(0))
        return _MARK.format(len(marks) - 1)

    return [_Piece(sentence, marks) for sentence in _split_long(_PROTECT.sub(protect, row))]


def _translate_units(
    units: list[_Unit],
    backend: Backend,
    count: Callable[[str], int],
    only: frozenset[str] | None,
) -> None:
    pieces: list[str] = []
    sources: list[str] = []
    owners: list[tuple[_Unit, str]] = []
    for unit in units:
        source = _source_language(unit.body, backend, only)
        if source is None:
            continue
        owners.append((unit, source))
        for _, row in unit.rows:
            wanted = [piece.body for piece in row if _needs_translation(piece, source)]
            pieces.extend(wanted)
            sources.extend([source] * len(wanted))
    translated = iter(backend.translate(pieces, sources))
    for unit, source in owners:
        lines: list[str] = []
        failed = False
        for indent, row in unit.rows:
            done: list[str] = []
            for piece in row:
                if not _needs_translation(piece, source):
                    done.append(_fill(piece.body, piece))
                    continue
                english = _restore(next(translated).strip(), piece, source)
                failed = failed or english is None
                done.append(english or "")
            lines.append(indent + " ".join(done))
        if failed:  # one bad sentence keeps the whole unit: never a partial text
            continue
        candidate = unit.prefix + "\n".join(lines)
        if count(candidate) < count("\n".join(unit.lines)):
            unit.lines = candidate.split("\n")


def _needs_translation(piece: _Piece, source: str) -> bool:
    letters = _LETTER.findall(_MARK_RE.sub(" ", piece.body))
    if len(letters) < 2:
        return False
    # an English line inside a Ukrainian paragraph is already what we want
    return source.endswith("_Latn") or not all(ch.isascii() for ch in letters)


def _source_language(body: str, backend: Backend, only: frozenset[str] | None) -> str | None:
    plain = _MARK_RE.sub(" ", body)
    letters = _LETTER.findall(plain)
    if len(letters) < MIN_LETTERS:
        return None
    language, confidence = backend.detect(plain)
    if language == "en" or language not in NLLB_CODES:
        return None
    if only is not None and language not in only:
        return None
    latin = sum(1 for ch in letters if ch.isascii())
    if latin * 2 > len(letters) and confidence < LATIN_MIN_CONFIDENCE:
        return None
    return NLLB_CODES[language]


def _split_long(body: str) -> list[str]:
    """Sentences; one longer than ``MAX_PIECE_CHARS`` is cut at clauses, then words."""
    sentences: list[str] = []
    for part in _SENTENCE.split(body):
        if sentences and part[:1].islower():  # an abbreviation, not the end
            sentences[-1] = f"{sentences[-1]} {part}"
        elif part:
            sentences.append(part)
    pieces: list[str] = []
    for sentence in sentences:
        clauses = _pack(_CLAUSE.split(sentence)) if len(sentence) > MAX_PIECE_CHARS else [sentence]
        for clause in clauses:
            long = len(clause) > MAX_PIECE_CHARS
            pieces.extend(_pack(clause.split(" ")) if long else [clause])
    return pieces


def _pack(parts: list[str]) -> list[str]:
    """Join ``parts`` with spaces into pieces of at most ``MAX_PIECE_CHARS``."""
    pieces: list[str] = []
    current = ""
    for part in parts:
        if current and len(current) + len(part) + 1 > MAX_PIECE_CHARS:
            pieces.append(current)
            current = part
        else:
            current = f"{current} {part}".strip()
    if current:
        pieces.append(current)
    return pieces


def _fill(body: str, piece: _Piece) -> str:
    return _MARK_RE.sub(lambda m: piece.marks[int(m.group(1))], body)


def _restore(english: str, piece: _Piece, source: str) -> str | None:
    """Put the protected spans back; None if the translation cannot be trusted."""
    if sorted(_MARK_RE.findall(english)) != sorted(_MARK_RE.findall(piece.body)):
        return None
    restored = _fill(english, piece)
    original = _fill(piece.body, piece)
    if Counter(_DIGITS.findall(restored)) != Counter(_DIGITS.findall(original)):
        return None
    plain, said = _MARK_RE.sub("", piece.body), _MARK_RE.sub("", english)
    if len(plain) >= MIN_RATIO_CHARS and len(said) < MIN_LENGTH_RATIO * len(plain):
        return None
    if _LOOP.search(said) and not _LOOP.search(plain):
        return None
    negation = _NEGATIONS.get(source[:3])
    if negation is not None and negation.search(plain) and not _ENGLISH_NEGATION.search(said):
        return None
    return restored.strip() or None

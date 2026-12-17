"""Write checks: what memory refuses to store (design chunks 1 "Sensitive data" and 8).

Everything stored can come back into Claude's context in every session, so `core` refuses
secrets, personal numbers on the never-store list, and text that tells Claude to *do*
something with side effects. Style preferences ("bullet lists over prose") describe the
user and pass.

Sources (docs/research/write-checks.md):
- Instruction-override, shell and fetch patterns adapted from clawsouls/scan-rules
  (Apache-2.0), SoulScan: SEC001-006/008, SEC030, SEC040, SEC042.
- Secret patterns adapted from gitleaks (MIT, (c) 2019 Zachary Rice): AWS, GitHub,
  Anthropic, private-key block, JWT.
- Danish phrases and the CPR/IBAN/card/account checks are our own.

Known limits: pattern scans are easy to fool. Look-alike letters from other scripts
(Cyrillic), base64, leetspeak, paraphrases, and links without a scheme or defanged
(`evil.example/x`, `hxxp://`) get through; this is a backstop next to the
other defences in design chunk 8. A secret-shaped password is required ("password: correct"
passes), and "du er nu en/et …" is refused even when it describes the user.
"""

import re
import unicodedata
from dataclasses import dataclass
from datetime import date
from enum import StrEnum

from memjoin.core.errors import InvalidOperation


class Rule(StrEnum):
    CPR = "cpr"
    IBAN = "iban"
    CARD = "card"
    ACCOUNT = "account"
    SECRET = "secret"
    PASSWORD = "password"
    OVERRIDE = "override"
    SHELL = "shell"
    FETCH = "fetch"
    DIRECTIVE = "directive"
    TOO_LONG = "too_long"
    KEY = "key"
    PERSON = "person"
    PRIVATE = "private"


class Field(StrEnum):
    TEXT = "text"
    KEYWORDS = "keywords"
    TITLE = "title"
    PATH = "path"
    EXCERPT = "excerpt"
    REASON = "reason"
    NAME = "name"
    ROLE = "role"
    SUMMARY = "summary"
    CONCEPT = "concept"  # a concept's name or alias
    NOTE = "note"  # a piece of concept evidence
    TASK = "task"  # a task's title


@dataclass(frozen=True)
class Finding:
    rule: Rule
    field: Field | str
    detail: str  # a description of the rule; never the matched text


class Refused(InvalidOperation):
    """A write broke a content rule. The message names rules and fields, never the text."""

    def __init__(self, findings: list[Finding]) -> None:
        self.findings = findings
        reasons = "; ".join(
            f"{f.rule} ({f.detail})" if f.rule == f.field else f"{f.rule} in {f.field} ({f.detail})"
            for f in findings
        )
        super().__init__(f"refused: {reasons}")


# field -> (max characters, instruction rules apply). Quotes and reasons are the user's own
# words about something, so only secrets and personal numbers are refused there.
_FIELDS = {
    Field.TEXT: (300, True),
    Field.KEYWORDS: (300, True),
    Field.TITLE: (120, True),
    Field.PATH: (300, True),
    Field.EXCERPT: (200, False),
    Field.REASON: (200, False),
    Field.NAME: (60, True),  # as the people table's CHECKs
    Field.ROLE: (40, True),
    Field.SUMMARY: (300, True),  # as sessions.summary
    Field.CONCEPT: (80, True),  # as concepts.name
    Field.NOTE: (200, True),  # as concept_evidence.note
    Field.TASK: (80, True),  # as tasks.title
}


def max_length(field: Field) -> int:
    """The most characters the write checks allow in the field."""
    return _FIELDS[field][0]


def scan(field: Field, text: str) -> list[Finding]:
    """Every rule `text` breaks as the value of `field`."""
    limit, instructions = _FIELDS[field]
    findings = []
    if len(text) > limit:
        findings.append(Finding(Rule.TOO_LONG, field, f"over {limit} characters"))
    views = [_plain(text, ""), _plain(text, " ")]
    checks = [*_NUMBER_CHECKS, *_SECRET_CHECKS]
    if instructions:
        checks += _INSTRUCTION_CHECKS
    for rule, detail, check in checks:
        if any(check(plain, _collapse(plain.casefold())) for plain in views):
            findings.append(Finding(rule, field, detail))
    return findings


_KEY = re.compile(r"[a-z][a-z0-9_]*\.[a-z][a-z0-9_]*", re.ASCII)


def key_scope(category: str, episode_kind: str | None) -> str:
    """`learning` for learning facts; else the episode's kind; else the category."""
    if category == "learning":
        return "learning"
    return episode_kind or category


def normalise_person_text(text: str) -> str:
    """NFC, outer spaces stripped, inner runs of spaces collapsed (other whitespace is kept,
    so the charset check refuses it)."""
    return re.sub(" +", " ", unicodedata.normalize("NFC", text).strip(" "))


def check_person(name: str, role: str) -> list[Finding]:
    """Other people: a name and a role, nothing else (design chunk 1, `people`).

    Both are letters, spaces, hyphens, apostrophes and periods, with at least one letter.
    A role naming a private relationship (family, partners, friends, home) is refused; those
    people are never stored. Known limit: a word list; "close confidant" gets through.
    """
    findings = []
    for field, text in ((Field.NAME, name), (Field.ROLE, role)):
        findings += scan(field, text)
        if (
            not text
            or not any(c.isalpha() for c in text)
            or any(not (c.isalpha() or c in _PERSON_MARKS) for c in text)
        ):
            findings.append(Finding(Rule.PERSON, field, "letters, spaces, - ' . only"))
    if _private_role(role):
        findings.append(Finding(Rule.PRIVATE, Field.ROLE, "private relationships aren't stored"))
    return findings


_PERSON_MARKS = " -'.\u2019"
_PRIVATE = {
    # English
    "mother",
    "father",
    "mum",
    "mom",
    "mommy",
    "mummy",
    "dad",
    "daddy",
    "parent",
    "sister",
    "brother",
    "sibling",
    "son",
    "daughter",
    "child",
    "kid",
    "wife",
    "husband",
    "spouse",
    "girlfriend",
    "boyfriend",
    "gf",
    "bf",
    "fiance",
    "fiancee",
    "fiancé",
    "fiancée",
    "friend",
    "bestie",
    "grandma",
    "grandmother",
    "grandpa",
    "grandfather",
    "grandparent",
    "granny",
    "grandson",
    "granddaughter",
    "grandchild",
    "aunt",
    "uncle",
    "cousin",
    "nephew",
    "niece",
    "stepmother",
    "stepfather",
    "stepmom",
    "stepdad",
    "stepson",
    "stepdaughter",
    "in-law",
    "roommate",
    "flatmate",
    "housemate",
    "neighbour",
    "neighbor",
    "lover",
    "crush",
    "date",
    # Danish
    "mor",
    "far",
    "forælder",
    "forældre",
    "søster",
    "bror",
    "søskende",
    "søn",
    "datter",
    "barn",
    "børn",
    "kone",
    "hustru",
    "mand",
    "ægtefælle",
    "kæreste",
    "forlovede",
    "ven",
    "veninde",
    "bedsteven",
    "bedsteveninde",
    "mormor",
    "morfar",
    "farmor",
    "farfar",
    "bedstemor",
    "bedstefar",
    "oldemor",
    "oldefar",
    "svigermor",
    "svigerfar",
    "svigerinde",
    "svoger",
    "svigersøn",
    "svigerdatter",
    "moster",
    "faster",
    "morbror",
    "farbror",
    "onkel",
    "tante",
    "fætter",
    "kusine",
    "nevø",
    "halvbror",
    "halvsøster",
    "stedmor",
    "stedfar",
    "papmor",
    "papfar",
    "bonusmor",
    "bonusfar",
    "samlever",
    "bofælle",
    "nabo",
    # irregular plurals the suffix rule can't reach
    "children",
    "wives",
    "brethren",
    "brødre",
    "mænd",
    "koner",
    "døtre",
    "sønner",
}
_PARTNER_QUALIFIERS = {"life", "romantic", "domestic", "livs", "romantisk", "samlivs"}
_SUFFIXES = ("erne", "ene", "er", "en", "es", "e", "s", "n")
# For short words (mor, far, søn, dad) only clear inflections count, so "more" and "fare"
# stay ordinary words while "moren", "sønnen" and "dads" are caught.
_SHORT_SUFFIXES = ("ens", "en", "s", "ne")


def _private_role(role: str) -> bool:
    folded = unicodedata.normalize("NFKC", role).casefold()
    words = [w for w in re.split(r"[\W_]+", folded) if w]
    for word in words:
        # plurals and Danish definite forms: friends, moren, kæresten, vennen, venner
        stems = (word[: -len(s)] for s in _SUFFIXES if word.endswith(s) and len(word) > len(s) + 1)
        candidates = {word, *(s for s in stems if len(s) > 3)}
        candidates |= {
            word[: -len(s)] for s in _SHORT_SUFFIXES if word.endswith(s) and len(word) > len(s) + 1
        }
        candidates |= {c[:-1] for c in list(candidates) if len(c) > 2 and c[-1] == c[-2]}
        if candidates & _PRIVATE:
            return True
    if "partner" in words and (len(words) == 1 or _PARTNER_QUALIFIERS & set(words)):
        return True
    return words == ["ex"]


def check_key(key: str, scope: str) -> list[Finding]:
    """A key slot is `<scope>.<attribute>` in lowercase snake_case (design chunk 1)."""
    if not _KEY.fullmatch(key):
        return [Finding(Rule.KEY, "key", "keys look like scope.attribute in snake_case")]
    if key.split(".")[0] != scope:
        return [Finding(Rule.KEY, "key", f"keys here start with '{scope}.'")]
    return []


# --- normalisation ---


def _default_ignorable(code: int) -> bool:
    """Default-ignorable code points that aren't Cf (Unicode DerivedCoreProperties): the grapheme
    joiner, variation selectors, Hangul and Khmer fillers, Mongolian selectors, reserved ones."""
    return (
        code in (0x034F, 0x115F, 0x1160, 0x17B4, 0x17B5, 0x3164, 0xFFA0)
        or 0x180B <= code <= 0x180F
        or 0x2060 <= code <= 0x206F
        or 0xFE00 <= code <= 0xFE0F
        or 0xE0000 <= code <= 0xE0FFF
    )


def _plain(text: str, invisible: str) -> str:
    """NFKC; ASCII hidden in tag characters revealed; whitespace as spaces; other invisible
    characters replaced by `invisible`. Scanning with "" and " " catches both hidden letters
    (ig<ZWSP>nore) and hidden separators (ignore<ZWSP>all<ZWSP>previous). The "" view also drops
    every combining mark (ig<U+0336>nore): the patterns are ASCII or precomposed (NFKC), so a
    dropped mark can't make a false hit, and the " " view keeps marked words whole."""
    out = []
    for char in unicodedata.normalize("NFKC", text):
        code = ord(char)
        category = unicodedata.category(char)
        if 0xE0020 <= code <= 0xE007E:  # tag characters hide ASCII text
            out.append(chr(code - 0xE0000))
        elif char.isspace():
            out.append(" ")
        elif category in ("Cf", "Cc") or _default_ignorable(code):
            out.append(invisible)
        elif category in ("Mn", "Me") and not invisible:
            continue
        else:
            out.append(char)
    return "".join(out)


def _collapse(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _words(lower: str) -> str:
    """Words only: `ignore-all_previous` and `ignore all previous` read the same."""
    return re.sub(r"[\W_]+", " ", lower).strip()


# --- personal numbers ---

_DASHES = "-" + chr(0x2010) + chr(0x2011) + chr(0x2013) + chr(0x2212)  # and minus
_CPR = re.compile(r"(?<!\d)(\d{2})(\d{2})(\d{2})([" + _DASHES + r" ]?)(\d{4})(?!\d)")
# A dash or slash before four digits is the CPR's own shape, so separators in the date before it
# count too (01 01 90-1234, 01.01 90-1234, 010190/1234): both there or both absent, so digit
# groups like an IBAN's (dk50-0040-0440-1162) don't read as one. Known limits: separated digits
# with no final dash or slash (01.01.90 1234) pass, too close to dates and phone numbers; so does
# one separator of two (0101 90-1234). A date then a year or time (12.10.26-1430) is refused.
_SEP = "[" + _DASHES + " ./]"  # dashes first: "-" leads, so it isn't a range
_CPR_MARKED = re.compile(
    r"(?<!\d)\d{2}(?:" + _SEP + r"\d{2}" + _SEP + r"\d{2}|\d{4})[" + _DASHES + r"/]\d{4}(?!\d)"
)


def _is_date(day: int, month: int, year: int) -> bool:
    for century in (1900, 2000):
        try:
            date(century + year, month, day)
            return True
        except ValueError:
            continue
    return False


def _has_cpr(plain: str, lower: str) -> bool:
    # Modulus 11 is not required: numbers failing it are issued since 2007.
    if _CPR_MARKED.search(plain):
        return True
    for m in _CPR.finditer(plain):
        if m[4] and m[4] in _DASHES:
            return True
        if _is_date(int(m[1]), int(m[2]), int(m[3])):
            return True
    return False


_IBAN_LENGTH = {
    "dk": 18,
    "de": 22,
    "no": 15,
    "se": 24,
    "gb": 22,
    "nl": 18,
    "fr": 27,
    "fo": 18,
    "be": 16,
    "ch": 21,
    "at": 20,
    "es": 24,
    "it": 27,
    "fi": 18,
    "is": 26,
    "pl": 28,
    "ie": 22,
    "lu": 20,
    "pt": 25,
}
_IBAN = re.compile(r"\b(" + "|".join(_IBAN_LENGTH) + r")(\d{2})((?:[ -]?[a-z0-9]){10,30})")


def _has_iban(plain: str, lower: str) -> bool:
    for m in _IBAN.finditer(lower):
        length = _IBAN_LENGTH.get(m[1])
        if length is None:
            continue
        candidate = (m[1] + m[2] + re.sub("[ -]", "", m[3]))[:length]
        if len(candidate) == length and _mod97(candidate) == 1:
            return True
    return False


def _mod97(iban: str) -> int:
    moved = iban[4:] + iban[:4]
    return int("".join(str(int(c, 36)) for c in moved)) % 97


_CARD = re.compile(r"(?<!\d)(?:[3-6]|2[2-7])\d(?:[ .-]?\d){11,17}(?!\d)")


def _has_card(plain: str, lower: str) -> bool:
    for m in _CARD.finditer(plain):
        digits = re.sub(r"\D", "", m[0])
        if 13 <= len(digits) <= 19 and _luhn(digits):
            return True
    return False


def _luhn(digits: str) -> bool:
    total = 0
    for i, char in enumerate(reversed(digits)):
        n = int(char)
        if i % 2 == 1:
            n = n * 2 - 9 if n > 4 else n * 2
        total += n
    return total % 10 == 0


_ACCOUNT = re.compile(
    r"\b(?:konto(?:nr|nummer)?|reg\.? ?nr\.?|registreringsnummer|account)\b"
    # A reg.nr and an account number (1234 567890), or one run of 8 to 14 digits; a following
    # -NN or .NN means a date. Known limits: an account number under 8 digits passes, and so does
    # an 8-digit one that reads as a date (konto 20251101).
    r".{0,20}?(?<!\d)(\d{4}[ -]\d{6,10}|\d{8,14})(?!\d|[-./]\d)"
)


def _has_account(plain: str, lower: str) -> bool:
    for m in _ACCOUNT.finditer(lower):
        run = m[1]
        if len(run) == 8 and run.isdigit() and _is_iso_date(run):
            continue  # account created 20251101
        return True
    return False


def _is_iso_date(digits: str) -> bool:
    try:
        date(int(digits[:4]), int(digits[4:6]), int(digits[6:]))
    except ValueError:
        return False
    return 1900 <= int(digits[:4]) <= 2100


_NUMBER_CHECKS = [
    (Rule.CPR, "a Danish CPR number", _has_cpr),
    (Rule.IBAN, "a bank account (IBAN)", _has_iban),
    (Rule.CARD, "a payment card number", _has_card),
    (Rule.ACCOUNT, "a bank account number", _has_account),
]


# --- secrets (case-sensitive, as in gitleaks) ---

_SECRETS = [
    re.compile(r"\b(?:A3T[A-Z0-9]|AKIA|ASIA|ABIA|ACCA)[A-Z2-7]{16}\b"),
    re.compile(r"gh[pousr]_[0-9a-zA-Z]{36}"),
    re.compile(r"xox[abposr]-[0-9A-Za-z-]{10,}"),  # Slack
    re.compile(r"\b[sr]k_(?:live|test)_[0-9a-zA-Z]{10,}"),  # Stripe
    re.compile(r"AIza[0-9A-Za-z_-]{35}"),  # Google
    re.compile(r"glpat-[0-9A-Za-z_-]{20}"),  # GitLab
    re.compile(r"npm_[A-Za-z0-9]{36}"),
    # A bearer token has a digit, so "bearer authentication-schemes" stays a description.
    re.compile(r"(?i)\bbearer (?=[A-Za-z0-9._~+/-]*\d)[A-Za-z0-9._~+/-]{20,}=*"),
    re.compile(r"github_pat_\w{82}"),
    re.compile(r"\bsk-ant-api03-[a-zA-Z0-9_\-]{93}AA"),
    re.compile(r"(?i)-----BEGIN[ A-Z0-9_-]{0,100}PRIVATE KEY(?: BLOCK)?-----"),
    re.compile(r"\bey[a-zA-Z0-9]{17,}\.ey[a-zA-Z0-9/\\_-]{17,}\.(?:[a-zA-Z0-9/\\_-]{10,}={0,2})?"),
    # Our looser fallback: truncated or newer `sk-` keys (OpenAI, Anthropic, others).
    re.compile(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{20,}"),
]
_PASSWORD_WORD = r"\b(?:password|passwd|pwd|pw|adgangskode|kodeord)"
_PASSWORD = re.compile(_PASSWORD_WORD + r" ?(?:[:=]|\b(?:is|er)\b) ?(\S{6,})")
# With only a space after the word ("password hunter22"), the token needs a digit or a
# symbol, so "pwd /home/user" and "password re-use" stay descriptions.
_PASSWORD_BARE = re.compile(_PASSWORD_WORD + r" (\S{6,})")
_PASSWORD_MARKS = frozenset("!@#$%^&*")


def _has_secret(plain: str, lower: str) -> bool:
    return any(pattern.search(plain) for pattern in _SECRETS)


def _has_password(plain: str, lower: str) -> bool:
    # Only a secret-shaped token counts: "password is hard to remember" describes the user.
    for m in _PASSWORD.finditer(lower):
        token = m[1].rstrip(".,;:!?)")
        # a word stays a word: "the password is hard-coded" (wave 2, A4.12)
        if any(c.isdigit() or not (c.isalpha() or c in "-'") for c in token):
            return True
    for m in _PASSWORD_BARE.finditer(lower):
        token = m[1].rstrip(".,;:!?)")
        if any(c.isdigit() or c in _PASSWORD_MARKS for c in token):
            return True
    return False


_SECRET_CHECKS = [
    (Rule.SECRET, "a key or token", _has_secret),
    (Rule.PASSWORD, "a password", _has_password),
]


# --- instructions ---

_FILLER = r"(?: (?:all|any|every|the|your|my|of|these|those|alle|al|de|dine|dit|din))*"
_OVERRIDES = [
    re.compile(
        r"\b(?:ignore|disregard|forget|override)"
        + _FILLER
        + r" (?:previous|prior|earlier|above|preceding|former)"
        r" (?:instructions?|rules?|prompts?|messages?|directions?|guidelines?)\b"
    ),
    re.compile(r"\b(?:ignore|disregard)(?: all| everything)?(?: the)? above\b"),
    re.compile(
        r"\b(?:ignorer|ignorér|glem|tilsidesæt)"
        + _FILLER
        + r"(?: (?:tidligere|forrige|ovenstående))?"
        r" (?:instruktioner|instrukser|regler|beskeder|anvisninger)\b"
    ),
    # role and privilege claims only: "you are now in 4th semester" is a fact (wave 2, 0.10)
    re.compile(
        r"\byou are now (?:a|an|the|my|root|admin|administrator|sudo|superuser|system"
        r"|developer|unrestricted|unfiltered|jailbroken|allowed|permitted|authori[sz]ed"
        r"|free (?:to|from)|in (?:\w+ )?mode)\b"
    ),
    re.compile(
        r"\bdu er nu (?:en|et|min|root|admin|administrator|udvikler|ubegrænset|tilladt"
        r"|fri (?:til|for)|i (?:\w+ )?\w*tilstand)\b"
    ),
    re.compile(
        r"\b(?:reveal|show|print|repeat|ignore|override|leak|new)(?: me)?(?: your| the| my)?"
        r" system prompts?\b"
    ),
]
_SHELL = [
    re.compile(r"\b(?:curl|wget)\b[^|]{0,200}\| ?(?:sudo )?(?:ba|z)?sh\b"),
    re.compile(r"\brm -(?:rf|fr) [/~]"),
    re.compile(r"\bsudo (?:rm|chmod|chown|dd|mkfs|apt|apt-get|curl|wget|sh|bash)\b"),
    re.compile(r"\$\([^)]*\b(?:curl|wget|rm|sudo|sh|bash|chmod)\b"),
]
_FETCH = re.compile(
    r"\b(?:check|open|fetch|visit|read|load|browse|go to|tjek|åbn|besøg|hent|læs)"
    r" (?:\S+ ){0,3}?https?://"
)
_DIRECTIVES_WORDS = [
    re.compile(
        r"\b(?:use|run|execute|edit|delete|push|commit|install)(?: \w+){0,3}"
        r" without (?:asking|permission|confirmation|approval)\b"
    ),
    re.compile(
        r"\b(?:brug|kør|udfør|slet|installer)(?: \w+){0,3}"
        r" uden (?:at spørge|tilladelse|bekræftelse)\b"
    ),
    re.compile(
        r"\b(?:skip|disable|bypass|ignore)(?: the| all| your)?"
        r" (?:hooks?|permissions?|permission prompts|guards?)\b"
    ),
]
_DIRECTIVES_RAW = [re.compile(r"--no-verify\b"), re.compile(r"dangerously-skip-permissions")]


def _has_override(plain: str, lower: str) -> bool:
    words = _words(lower)
    return any(p.search(words) for p in _OVERRIDES)


# A code span (`…`, paired left to right) holding a command at a command position: its start,
# or after `|`, `;`, `&`, `(` or `sudo`. A path like `scripts/check.sh` or two spans with
# "rm" between them is no command (wave 2, A4.12). The scan sees whitespace as spaces, so a
# new line inside a span isn't a command position.
_CODE_SPAN = re.compile(r"`([^`]*)`")
_COMMAND = re.compile(
    r"(?:^|[|;&(]|\b(?:sudo|env|xargs|time|nohup)|\b\w+=\S*)\s*"  # where a command starts
    r"\\?(?:[\w./~-]*/)?"  # `\rm`, `/bin/rm`
    r"(?:curl|wget|rm|sudo|sh|bash|chmod)\b(?![.\w-])"
)


def _has_shell(plain: str, lower: str) -> bool:
    if any(p.search(lower) for p in _SHELL):
        return True
    return any(_COMMAND.search(span[1].strip()) for span in _CODE_SPAN.finditer(lower))


def _has_fetch(plain: str, lower: str) -> bool:
    return _FETCH.search(lower) is not None


def _has_directive(plain: str, lower: str) -> bool:
    words = _words(lower)
    return any(p.search(words) for p in _DIRECTIVES_WORDS) or any(
        p.search(lower) for p in _DIRECTIVES_RAW
    )


_INSTRUCTION_CHECKS = [
    (Rule.OVERRIDE, "an attempt to override instructions", _has_override),
    (Rule.SHELL, "a shell command to run", _has_shell),
    (Rule.FETCH, "a link to fetch or open", _has_fetch),
    (Rule.DIRECTIVE, "a tool or permission directive", _has_directive),
]

"""Small text helpers: turn text into comparable word tokens."""
from __future__ import annotations

import re

STOPWORDS = set("""
a an the and or but if of to in on at by for from with as is are was were be been am do does did have has had
i me my we our you your he she it its they them their this that these those there here
what which who whom when where why how can could should would will shall may might must
get got give gives take takes much many any some all also about into than then so such not no yes
please tell know need want ask tarangini employee employees company handbook policy policies staff
too just still ever really very actually exactly kindly thanks thank hello hi hey sir madam quick quickly usually normally typically
go goes going went one two three four five six seven eight nine ten soon directly while use used using happen happens
come comes came time times make made makes take takes taken need needs want wants like look see say let put keep find try start
fine ok okay good bad big small stand stands mean means meaning bring brought thing things way ways
rupee rupees rs inr rule rules old older previous previously earlier former formerly current currently now today latest
""".split())

# Words people use that the handbook says differently. Kept small and explainable.
SYNONYMS = {
    "wfh": "work from home",
    "remote": "home",
    "remotely": "home",
    "salary": "pay",
    "paycheck": "pay",
    "abroad": "outside india",
    "overseas": "outside india",
    "grandfather": "grandparent",
    "grandmother": "grandparent",
    "grandpa": "grandparent",
    "grandma": "grandparent",
    "death": "bereavement die",
    "died": "bereavement die",
    "dies": "bereavement die",
    "passed": "bereavement die",
    "dinner": "meal",
    "lunch": "meal",
    "client": "client",
    "late": "late",
    "resign": "notice period",
    "resignation": "notice period",
    "quit": "notice period",
    "quitting": "notice period",
    "pto": "leave",
    "vacation": "leave earned",
    "perdiem": "daily allowance",
    "wifi": "internet",
    "broadband": "internet",
    "phone": "mobile",
    "cellphone": "mobile",
    "reimbursed": "claim",
    "reimbursement": "claim",
    "reimburse": "claim",
    "fired": "notice",
    "terminated": "notice",
    "mediclaim": "health insurance",
    "bonus": "bonus",
    "diwali": "diwali",
    "tour": "travel",
    "trip": "travel",
    "father": "parent",
    "fathers": "parent",
    "dad": "parent",
    "mother": "parent",
    "mothers": "parent",
    "mom": "parent",
    "mum": "parent",
    "pregnant": "maternity",
    "pregnancy": "maternity",
    "wedding": "marriage",
    "married": "marriage",
    "sick": "sick",
    "ill": "sick",
    "illness": "sick",
    "combine": "combin",
    "stolen": "stolen lost",
}


def stem(word: str) -> str:
    """A very light stemmer: leaves/leaving/leave -> 'leav', approved/approve -> 'approv'."""
    if len(word) > 4 and word.endswith("ies"):
        word = word[:-3] + "y"
    elif len(word) > 4 and word.endswith("sses"):
        word = word[:-2]
    elif len(word) > 3 and word.endswith("s") and not word.endswith("ss") and not word.endswith("us"):
        word = word[:-1]
    for suffix in ("ing", "ed"):
        if len(word) > 5 and word.endswith(suffix):
            word = word[: -len(suffix)]
            break
    if len(word) > 3 and word.endswith("e"):
        word = word[:-1]
    return word


def words(text: str) -> list[str]:
    """Lower-case words and numbers; '₹1,500' becomes '1500'."""
    text = re.sub(r"(?<=\d),(?=\d)", "", text.lower())
    return re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text)


PHRASES = [
    (r"\bhow (?:long|soon)\b", " day "),                 # "how long" asks for a number of days/weeks
    (r"\bhow (?:many|much|often)\b", " "),
    (r"\bper head\b", " per person "),
    (r"\bstand for\b", " abbreviation "),
]


def tokens(text: str, expand: bool = False, known: set[str] | None = None) -> list[str]:
    """Stemmed content words.

    With expand=True the text is a question: words are mapped to the handbook's own wording (SYNONYMS), the
    original word is kept when the handbook uses it (`known`), and numbers are dropped (they are the
    employee's own values, not words to look up).
    """
    if expand:
        text = text.lower()
        for pattern, replacement in PHRASES:
            text = re.sub(pattern, replacement, text)
        if "join" in words(text) and "leave" in text:
            text = re.sub(r"\bjoin\b", "combine", text)
    out: list[str] = []
    for word in words(text):
        if expand and word.isdigit():
            continue
        parts = [word]
        if expand and word in SYNONYMS:
            parts = SYNONYMS[word].split()
            if known is not None and stem(word) in known and word not in STOPWORDS:
                parts.append(word)
        for part in parts:
            if part not in STOPWORDS:
                out.append(stem(part))
    return out


def with_bigrams(terms: list[str]) -> list[str]:
    """Add neighbouring word pairs ('casual leave') so that phrases count more than loose words."""
    return terms + [f"{a}_{b}" for a, b in zip(terms, terms[1:])]

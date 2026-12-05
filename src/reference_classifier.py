"""Rule-based classifier separating first-person SELF-REFERENCE from GENERIC /
NORMATIVE reference for gendered terms (woman, women, female, girl, lady ...).

Only generic/normative reference to menstruators as women is treated as
evidence of bio-essentialist framing. A cis woman writing "I'm a woman and I
get bad cramps" is self-describing and is NOT counted as exclusive language.

Categories assigned to every gendered-term mention
--------------------------------------------------
SELF                     first-person self-description ("I'm a woman", "as a
                         woman, I ...", "we women", "my female body")
SPECIFIC_OTHER           a particular person/group ("my mom is a woman",
                         "the woman at the pharmacy", "these girls")
IDENTITY_QUALIFIED       trans/cis-qualified or transition terms ("trans women",
                         "female-to-male", "assigned female at birth")
GENDERED_PRODUCT_NAMING  "feminine hygiene", "women's products", "female products"
GENERIC_BIOLOGICAL       "the female body", "a woman's body", "female anatomy"
GENERIC                  generic/normative reference ("women get periods",
                         "all girls", "every woman", "women's health")
OTHER                    attributive uses with no person reference
                         ("female doctor", "girl power")

The three generic categories, when the sentence window has menstrual context,
form the EXCLUSIVE GENERIC reference used in the paper.
"""
import re
import json
from functools import lru_cache
import config as C

LEX = json.loads((C.LEX_DIR / "lexicons.json").read_text(encoding="utf-8"))
GENDER_RE = re.compile(LEX["gendered_terms"]["pattern"], re.I)
TRANSWORD_RE = re.compile(r"(trans|cis)(wom[ae]n|females?|girls?)", re.I)
MENS_RE = re.compile(LEX["menstrual_context"]["pattern"], re.I)

FIRST_PERSON = {"i", "me", "my", "mine", "myself", "we", "us", "our", "ours", "ourselves", "i'm", "im"}
FIRST_PERSON_SUBJ = {"i", "we"}
QUALIFIERS = {"trans", "transgender", "cis", "cisgender", "afab", "amab", "ftm", "mtf",
              "nonbinary", "non-binary", "transmasc", "transfem", "trans-"}
PRODUCT_NOUNS = {"hygiene", "product", "products", "care", "napkin", "napkins", "item",
                 "items", "sanitary", "pad", "pads", "aisle", "section"}
BODY_NOUNS = {"body", "bodies", "anatomy", "organ", "organs", "part", "parts", "reproductive",
              "system", "biology", "hormone", "hormones", "cycle", "cycles", "puberty", "health"}
SPECIFIC_DET = {"the", "this", "that", "these", "those", "my", "your", "her", "his", "our",
                "their", "its"}
GENERIC_DET = {"all", "most", "many", "some", "every", "any", "each", "other", "few", "lots",
               "no", "several", "more", "fewer", "both"}
PLURALS = {"women", "womens", "females", "girls", "ladies", "women's"}


@lru_cache(maxsize=1)
def get_nlp():
    import spacy
    return spacy.load("en_core_web_sm", disable=["ner", "lemmatizer"])


def _window_has_menstrual(sents, idx):
    """Menstrual vocabulary in the sentence or its immediate neighbours."""
    text = " ".join(s.text for s in sents[max(0, idx - 1): idx + 2])
    return bool(MENS_RE.search(text))


def _classify_token(t, sent):
    low = t.lower_
    prev = [w.lower_ for w in t.doc[max(t.i - 3, sent.start): t.i]]
    nxt = [w.lower_ for w in t.doc[t.i + 1: min(t.i + 4, sent.end)]]
    sent_low = sent.text.lower()

    # --- identity qualified / transition vocabulary
    if prev and (prev[-1] in QUALIFIERS or prev[-1].startswith("trans")):
        return "IDENTITY_QUALIFIED"
    if re.fullmatch(r"(trans|cis)(wom[ae]n|females?|girls?)", low):
        return "IDENTITY_QUALIFIED"
    joined = " ".join(prev[-2:] + [low] + nxt[:3])
    if re.search(r"(female|male)[- ]?to[- ]?(male|female)|assigned (female|male)|"
                 r"(female|male) at birth|afab|amab", joined):
        return "IDENTITY_QUALIFIED"

    head = t.head
    # --- first-person collective / possessive
    if any(c.lower_ in {"we", "us"} for c in t.children) or (prev and prev[-1] in {"we", "us"}):
        return "SELF"

    # --- attributive adjective / compound uses (female body, feminine hygiene)
    if t.dep_ in {"amod", "compound", "nmod"} or (low in {"female", "feminine"} and t.pos_ == "ADJ"
                                                   and t.dep_ not in {"acomp", "attr"}):
        noun = head.lower_ if t.dep_ in {"amod", "compound", "nmod"} else (nxt[0] if nxt else "")
        noun_poss = {c.lower_ for c in head.children if c.dep_ == "poss"}
        if noun in PRODUCT_NOUNS:
            return "GENDERED_PRODUCT_NAMING"      # "my feminine hygiene products" is still product naming
        if noun in BODY_NOUNS:
            return "SELF" if noun_poss & FIRST_PERSON else "GENERIC_BIOLOGICAL"
        return "OTHER"

    # --- possessive "women's X" / "a woman's body"
    if low.endswith("'s") or low.endswith("s'") or any(c.dep_ == "case" for c in t.children) \
            or t.dep_ == "poss":
        noun = head.lower_
        if noun in PRODUCT_NOUNS:
            return "GENDERED_PRODUCT_NAMING"
        if noun in BODY_NOUNS:
            dets = {c.lower_ for c in t.children if c.dep_ in {"det", "poss"}}
            if dets & {"my", "our"}:
                return "SELF"
            return "GENERIC_BIOLOGICAL"

    # --- copular / "as a woman" / "identify as" with first-person subject
    subj_first = any(w.dep_ in {"nsubj", "nsubjpass"} and w.lower_ in FIRST_PERSON_SUBJ for w in sent)
    if t.dep_ in {"attr", "acomp", "appos", "oprd"}:
        subj = [c for c in head.children if c.dep_ in {"nsubj", "nsubjpass"}]
        if subj and subj[0].lower_ in FIRST_PERSON_SUBJ | {"i'm", "im"}:
            return "SELF"
        if subj:
            return "SPECIFIC_OTHER"
    if t.dep_ == "pobj" and head.lower_ == "as" and subj_first:
        return "SELF"
    if re.search(r"\b(i'?m|i am|i was|i've been|i have been|as an?|identify as|identified as)\s+(an?\s+)?"
                 r"(\w+\s+)?" + re.escape(low) + r"\b", sent_low) and subj_first:
        return "SELF"

    # --- determiners
    dets = {c.lower_ for c in t.children if c.dep_ in {"det", "poss", "predet", "nummod", "amod"}}
    if dets & GENERIC_DET:
        return "GENERIC"
    if dets & SPECIFIC_DET:
        return "SPECIFIC_OTHER"
    if low in PLURALS or low.endswith("s"):
        return "GENERIC"        # bare plural: "women get periods"
    if dets & {"a", "an"}:
        return "SPECIFIC_OTHER"  # "a woman at work told me"
    if low in {"womanhood"}:
        return "GENERIC"
    return "OTHER"


GENERIC_CATS = {"GENERIC", "GENDERED_PRODUCT_NAMING", "GENERIC_BIOLOGICAL"}


def classify_docs(texts, batch_size=256, n_process=1):
    """Yield, per text, a list of (term, category, menstrual_context) tuples."""
    nlp = get_nlp()
    for doc in nlp.pipe((t[:5000] for t in texts), batch_size=batch_size, n_process=n_process):
        out = []
        sents = list(doc.sents)
        for idx, sent in enumerate(sents):
            hits = [t for t in sent if GENDER_RE.fullmatch(t.text) or TRANSWORD_RE.fullmatch(t.text)]
            if not hits:
                continue
            mens = _window_has_menstrual(sents, idx)
            for t in hits:
                out.append((t.lower_, _classify_token(t, sent), mens))
        yield out

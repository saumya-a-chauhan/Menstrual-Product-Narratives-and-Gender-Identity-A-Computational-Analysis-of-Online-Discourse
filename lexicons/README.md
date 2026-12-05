# Lexicons (v2)

All patterns are in [`lexicons.json`](lexicons.json). This is the only place the patterns are defined, and every script reads them from there.

## How the inclusive lexicon was derived

The lexicon was built in three steps.

1. **Literature seed (source code `L`).** We started from gender-neutral phrasings documented in prior work:
   - "menstruators", "people who menstruate", "people with periods", "people with a uterus", "menstruating people", "AFAB people", "uterus-havers"
   - Sources: Frank 2020, *Sociological Inquiry*; Lane et al. 2022, *Culture, Health & Sexuality*; Rydström 2020; Kosher, Houghton & Winkler 2023, *Social Science & Medicine*; Babbar et al. 2023, *Lancet Regional Health – Southeast Asia*.
2. **Data-driven expansion (source code `E`).** [`../src/s02a_lexicon_expansion.py`](../src/s02a_lexicon_expansion.py) does this step:
   - It collects every candidate phrase in the corpus that matches broad templates. Examples: `<x> who/that/with … menstruate/period/uterus`, `<x>-havers`, `menstruating <x>`, `AFAB <x>`.
   - It embeds each candidate with all-MiniLM-L6-v2 and ranks it by cosine similarity to the centroid of the seed phrases.
   - The top 300 candidates are in [`candidates_embedding_nn.csv`](candidates_embedding_nn.csv).
3. **Manual screening.** Each candidate is marked include or exclude, and the reason is recorded in the `screening_decision` column.
   - **Excluded as gendered:** "women who menstruate", "menstruating women".
   - **Excluded as first-person:** "as someone who menstruates". A `(?<!as )` guard keeps these out of the patterns.
   - **Excluded as not a person reference:** "menstruating for…".
   - The current decisions were proposed by the script. **Two authors must confirm them** before submission.

**Final v2 size:** 6 inclusive pattern families, which cover the 77 retained corpus phrasings. There are also 2 product-naming lists (gendered and neutral) and 16 gendered-term tokens that go to the context classifier.

## Exclusive language: self-reference is separated from generic reference

In v1, any match of `woman|women|female|lady` counted as exclusive language. That wrongly coded ordinary self-description as erasure, for example "I'm a woman and I get bad cramps".

In v2, each gendered token is passed to [`../src/reference_classifier.py`](../src/reference_classifier.py). It uses rules over the spaCy dependency parse of the sentence and gives the token one of these categories:

| Category | Counts as exclusive? | Example |
|---|---|---|
| SELF | no (reported separately) | "I'm a woman", "as a girl I…", "we women" |
| SPECIFIC_OTHER | no | "my mom", "the woman at the pharmacy" |
| IDENTITY_QUALIFIED | no | "trans women", "cis women", "female-to-male", "assigned female at birth" |
| OTHER | no | "female doctor", "girl power", vocative "girl" |
| GENERIC | yes, if there is menstrual context | "women get periods", "all girls…" |
| GENDERED_PRODUCT_NAMING | yes, if there is menstrual context | "feminine hygiene products", "women's products" |
| GENERIC_BIOLOGICAL | yes, if there is menstrual context | "the female body", "female reproductive system" |

**Menstrual context** means the sentence, or the sentence immediately before or after it, matches `menstrual_context`.

The classifier's accuracy is estimated against two independent human coders. See [`../annotation/codebook.md`](../annotation/codebook.md) and `src/s06_validation.py`.

## Changes from v1

v1 is kept under the `v1_original` key in `lexicons.json` so that the first-submission results can be reproduced.

- **Bug fix:** the v1 "identity stigma / dysphoria" pattern contained `ads`, `pink` and `floral` with no word boundaries. `ads` matched inside "p**ads**", so 9,658 of the 12,010 comments labelled "dysphoria-related" contained no dysphoria or bathroom term. v2 uses `\bdysphori(a|c)\b`.
- Word boundaries were added to the product patterns, which stops matches such as "pad" inside "iPad" and "liner" inside "eyeliner".

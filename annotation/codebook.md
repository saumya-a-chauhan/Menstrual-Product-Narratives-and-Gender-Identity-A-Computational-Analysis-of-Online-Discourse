# Annotation codebook

Version 2.0. It covers (A) lexicon validation and (B) topic-label validation.

## General procedure

1. Two coders (**A** and **B**) work independently on the full sheet. They do not discuss items until both are done.
2. The sheets are *blinded*. Coders do not see the subreddit, the community world, the sampling stratum or any lexicon or classifier output. Items appear in random order.
3. Code from the comment text alone. Do not open the thread on Reddit.
4. Every label is binary: `1` means present and `0` means absent. Use `notes` for uncertainty.
5. When both coders finish, compute agreement with `python src/s06_validation.py score`. This gives Cohen's κ for each label.
6. **Disagreement resolution.** The two coders meet and discuss each disagreement, with the codebook as reference. They record a consensus label in `annotation/coded/validation_adjudicated.csv`. If they cannot agree, a third author (the senior author) decides and gives a written rationale in the `notes` column. All precision, recall and F1 values are computed against the adjudicated labels.
7. **Pilot.** Before the main round, both coders code 30 practice items. These items are drawn from outside the sample with `random_state=7`. The coders discuss the practice items, and wording changes to this codebook are logged at the bottom of this file. The main round starts only after the pilot.

---

## A. Lexicon validation labels (one row per comment)

### `inclusive_generic`
Code **1** if the comment refers, in general terms, to the people who menstruate **without gendering them as women or girls**. Examples:

- "menstruators", "people who menstruate", "anyone who gets periods"
- "people with a uterus", "uterus-havers", "AFAB folks", "menstruating people"

Code **0** in these cases:
- The comment only names a specific person ("my partner gets periods").
- The phrase is quoted in order to mock or reject it ("I hate when they say 'menstruators'"). Code 0 and write `quoted-rejection` in notes.

### `exclusive_generic`
Code **1** if the comment refers, in general or normative terms, to the people who menstruate **as women, girls, females or ladies**, so that menstruation is presented as a female or womanhood experience. Examples:

- "women get periods every month", "all girls go through this", "every woman knows the pain"
- "feminine hygiene products", "women's products aisle"
- "the female body is designed to bleed"

Code **0** in these cases:
- **First-person self-description**, such as "I'm a woman and I get bad cramps", "as a girl I was never taught this" or "we women...". Code these under `self_reference`.
- **Specific people**, such as "my mom", "the woman at the pharmacy" or "my sisters".
- **Trans/cis-qualified identity terms**, such as "trans women", "cis women", "female-to-male" or "assigned female at birth".
- **Gendered words with no link to menstruation**, such as "women in STEM" or "girl power".

### `self_reference`
Code **1** if the writer describes **themself** (or a group that includes the writer, e.g. "we women") as a woman, girl, female or lady, now or in the past. Examples: "I'm female", "as a woman", "I used to identify as a girl", "my female body".

A comment can carry several labels at once. For example, "As a woman, I think all women deserve free pads" is `self_reference = 1` and `exclusive_generic = 1`.

---

## B. Topic-label validation (`topic_label_coding_sheet.csv`)

The sheet gives the top 10 topics per corpus, with 50 randomly drawn documents for each topic.

1. **First**, read the top-15 c-TF-IDF terms and the 50 documents. Write a short label of 2–5 words in `proposed_label_A` (or `_B`). Do not look at the label used in the paper.
2. **Then**, mark each document `on_topic_A` = 1 if it is about the theme you labelled and 0 if not.
3. Agreement is reported for each topic as Cohen's κ on `on_topic` (A vs B) and as the share of on-topic documents (topic purity). The two independent free-text labels are reported side by side in Supplementary Table S3.

---

### Change log
- v2.0: initial version for the revision.

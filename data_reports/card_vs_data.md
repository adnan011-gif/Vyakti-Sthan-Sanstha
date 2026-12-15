# Dataset Card vs. Real Data Verification (`ai4bharat/naamapadam`, config `hi`)

Generated reproducibly by `src/inspect_data.py`.

## 1. Mismatches Between Dataset Card / Loading Script and Real Data

1. **Test split row count mismatch**:
   - Dataset card (`README.md` Data Splits table) states `hi` test = **437** rows.
   - Actual `hi_test.json` has **867** rows (+430 rows; matches the 867 figure in the assessment brief).
   - Train (**985,787**) and validation (**13,460**) match the card counts.
2. **Tag ID -> Name mapping mismatch in card `Data Instances` example vs. `naamapadam.py` & real data**:
   - Card `Data Instances` shows integer IDs `[0, 3, 0, 1, 0, 0, 0, 0, 3, 0, 5, 6, 6, 0, 0, 0, 0]` where `शिकांगों` (Chicago, LOC) and `वाशिंगटन` (Washington, LOC) are tagged `3`, and `रूसी व्यापार संघ` (ORG) is tagged `5, 6, 6`.
   - In `naamapadam.py` (`ClassLabel`), the actual mapping is `{'0': 'O', '1': 'B-PER', '2': 'I-PER', '3': 'B-ORG', '4': 'I-ORG', '5': 'B-LOC', '6': 'I-LOC'}`: **`3`/`4` are `B-ORG`/`I-ORG` and `5`/`6` are `B-LOC`/`I-LOC`** (swapped relative to the card example).
   - Moreover, the raw JSON files in `data/hi_IndicNER_v1.0.zip` do **not** store integers at all; `ner` contains string BIO tags (`['str']`), which `ClassLabel` converts to IDs on load.
3. **Field names mismatch**:
   - Card `Data Fields` & `Data Instances` document `words` and `ner` (the raw JSON keys inside `hi_IndicNER_v1.0.zip`).
   - Loading via `datasets` (`naamapadam.py`) exposes `tokens` and `ner_tags` instead.
4. **Usage snippet on the card fails as written**:
   - Card shows `load_dataset('ai4bharat/naamapadam')` without a config name, whereas `naamapadam.py` defines 11 language configs (`hi` must be passed explicitly).
   - Furthermore, `datasets>=4.0` raises `RuntimeError: Dataset scripts are no longer supported, but found naamapadam.py`, and `revision='refs/convert/parquet'` only exposes `'default'` rather than `'hi'`. Our loader reads `data/hi_IndicNER_v1.0.zip` directly via `huggingface_hub` using the exact `naamapadam.py` schema.
5. **Licence mismatch between card and loading script**:
   - Card metadata and Licensing section declare **CC0-1.0** (`cc0-1.0`).
   - `naamapadam.py` sets `_LICENSE = "Creative Commons Attribution-NonCommercial 4.0 International Public License"` (CC BY-NC 4.0).
6. **Tokenisation style vs. card example**:
   - Card `Data Instances` displays clean whole-word tokens like `'वाशिंगटन'`.
   - Real data contains broken Devanagari syllable/matra splits across adjacent tokens (e.g. leading combining marks/matras in a separate token) and attached punctuation (details below).

## 2. Schema and Tag Mapping

- **Dataset features (`datasets` schema)**: `{'tokens': List(Value('string')), 'ner_tags': List(ClassLabel(names=['O', 'B-PER', 'I-PER', 'B-ORG', 'I-ORG', 'B-LOC', 'I-LOC']))}`
- **Tag ID -> Name mapping (`ClassLabel`)**: `{'0': 'O', '1': 'B-PER', '2': 'I-PER', '3': 'B-ORG', '4': 'I-ORG', '5': 'B-LOC', '6': 'I-LOC'}`
- **Raw JSON keys (`hi_train.json`, `hi_val.json`, `hi_test.json`)**: `['ner', 'words']`

## 3. Split-Level Summary

| Split | Actual Rows | Card Rows | Len Mismatches | Empty Rows | All-O Rows (%) | B-PER | B-ORG | B-LOC | Total Entities (B-*) | Orphan I-* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 985,787 | 985,787 | 0 | 0 | 94,350 (9.57%) | 767,003 | 686,388 | 731,183 | 2,184,574 | 5,513 |
| validation | 13,460 | 13,460 | 0 | 0 | 1,287 (9.56%) | 10,549 | 9,735 | 10,209 | 30,493 | 74 |
| test | 867 | 437 | 0 | 3 | 124 (14.30%) | 788 | 521 | 613 | 1,922 | 7 |

## 4. Token-Length Distribution (Tokens per Sentence)

| Split | Min | P25 | Median | Mean | P75 | P95 | P99 | Max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 1 | 12.0 | 20.0 | 22.35 | 30.0 | 48.0 | 67.0 | 100 |
| validation | 1 | 12.0 | 20.0 | 22.61 | 30.0 | 48.0 | 68.0 | 100 |
| test | 0 | 13.5 | 21.0 | 22.94 | 30.0 | 49.0 | 66.0 | 93 |

## 5. Token Surface & Script Oddities

| Metric | Train | Validation | Test |
|---|---:|---:|---:|
| Total tokens | 22,029,408 | 304,282 | 19,893 |
| Empty string tokens (`''`) | 0 (0.000%) | 0 (0.000%) | 0 (0.000%) |
| Tokens with leading/trailing whitespace | 0 (0.000%) | 0 (0.000%) | 2 (0.010%) |
| Tokens with internal whitespace | 0 (0.000%) | 0 (0.000%) | 0 (0.000%) |
| Standalone punctuation tokens | 2,407,893 (10.930%) | 33,044 (10.860%) | 1,808 (9.089%) |
| Tokens with attached punctuation | 57,701 (0.262%) | 737 (0.242%) | 15 (0.075%) |
| Tokens starting with Devanagari combining mark/matra | 685 (0.003%) | 8 (0.003%) | 0 (0.000%) |
| Tokens containing Latin letters (`A-Za-z`) | 76,115 (0.346%) | 1,003 (0.330%) | 59 (0.297%) |
| Tokens containing ASCII digits (`0-9`) | 392,751 (1.783%) | 5,212 (1.713%) | 329 (1.654%) |
| Tokens containing Devanagari digits (`०-९`) | 10,523 (0.048%) | 121 (0.040%) | 9 (0.045%) |
| Tokens containing zero-width/BOM chars | 214 (0.001%) | 1 (0.000%) | 0 (0.000%) |

## 6. Observed Token / Entity Examples

### Train Examples
- **ws_inside**: None observed
- **attached_punct**: ['55/56', '1,241', '2.0', '52.40', '3,961']
- **leading_combining**: ["'ोहम्मद' in 'ोहम्मद अब्दुरहमान'", "'ागरा' in 'ागरा -'", "'िजसके' in 'और िजसके बाद'", "'ेगत' in 'ेगत चैंपियन'", "'्रूमर' in '्रूमर ,'"]
- **latin**: ['gstp', 'nacingmail', 'com', 'ˌnæbətiːə', 'Neogen']
- **zero_width**: ["'پارت\\u200e'", "'قريش\\u200e\\u200e'", "'\\u200eबातें'", "'قلات\\u200e'", "'\\u200eउन्हें'"]
- **spaced_entity**: ['महावीर | िंसह | फौगाट (PER)', 'अमंिरदर | ंिसह (PER)', 'राजनाथ | िंसह (PER)', 'यांग | ंिचग | टुन (PER)', 'अशरफ | ़गनी | अहमदज़ई (PER)']

### Test Examples
- **ws_inside**: None observed
- **attached_punct**: ['2,093.50', '2,000', '1,382', '35,036', '#ERROR!']
- **leading_combining**: None observed
- **latin**: ['मोहम्मदVI', 'Siwani', 'PP', 'ISIS', 'Dinka']
- **zero_width**: None observed
- **spaced_entity**: None observed

# Step 4 Locked Data-Preparation Decisions

These rules are locked before Step 4 dataset construction, based strictly on `train`/`validation` evidence from Step 2 ([noise_and_overlap.md](file:///Users/mohammadadnankhan/Desktop/Vyakti-Sthan-Sanstha/data_reports/noise_and_overlap.md)). Test statistics were never used to design any rule; `test` is used solely to prevent leakage by removing overlapping sentences from `train` and `validation`.

## 1. Policy
- **Drop whole rows, never repair.** No heuristic relabeling, span trimming, or tag conversion is applied to build the filtered training set.
- **Test split is untouched.** All **867** `test` rows remain in exact original order (including the 3 empty rows at indices `[156, 272, 331]`).
- **Sequential logging.** Every rule's exact removed row count is logged in the order applied.
- **Before vs. after diagnostics.** Compare entity-type mix (`PER`, `ORG`, `LOC`, all-`O` share) and sentence-length distribution (min, p25, median, mean, p75, p95, p99, max) before and after filtering.
- **Conflicting-label duplicates.** Report how many duplicate groups in `train` (same exact tokens, and same normalised text) carry conflicting entity label sequences/sets.

## 2. Hygiene Rules (Applied to BOTH Filtered Set and Unfiltered Ablation Set)
1. **Remove `test` overlaps**: Drop any `train` row whose exact tokens or normalised text (`NFC`, `P*` punctuation $\to$ space, whitespace collapsed) matches any `test` row (**46** rows in raw `train`).
2. **Remove `validation` overlaps**: Drop any `train` row whose exact tokens or normalised text matches any `validation` row (**1,833** rows in raw `train`).
3. **Deduplicate exact duplicates**: Keep the first occurrence per exact token sequence `tuple(tokens)` (removes **22,613** exact duplicate rows in raw `train`, adjusted for order after steps 1–2).

## 3. Noise Rules (Applied to Filtered Set ONLY)
Applied in sequence on the hygiene-cleaned `train` pool (whole row dropped whenever triggered):
1. **Orphan `I-` tags**: Drop rows containing any orphan `I-<TYPE>` tag (do **not** convert to `B-<TYPE>` in the filtered set).
2. **Over-extended spans**: Drop rows containing any entity span of $\ge 8$ tokens.
3. **Punctuation-only or punctuation-edge entities**: Drop rows containing any entity span that is solely punctuation/symbols or begins/ends with a standalone punctuation/symbol token.
4. **Function-word entities**: Drop rows containing any single-token entity in `HI_FUNCTION_WORDS` (unambiguous Hindi closed-class pronouns, postpositions, conjunctions, and auxiliaries; excludes `आप` which can denote `आम आदमी पार्टी`).
5. **Numeric-only entities**: Drop rows containing any entity span made solely of digits and numeric separators (`0-9`, `०-९`, `.`, `,`, `:`, `/`, `-`).
6. **Adjacent same-type `B-X B-X` splits**: Drop rows containing consecutive `B-X` tags of the same entity type.
7. **Broken Devanagari matra / zero-width near entity**: Drop rows with a leading-combining Devanagari matra/halant inside or adjacent to an entity boundary, or zero-width/BOM characters inside an entity.
8. **Probe type-confusion**: Drop rows where high-confidence probe proper nouns (`भारत`, `दिल्ली`, `पाकिस्तान`, `मोदी`, `कांग्रेस`, `भाजपा`) receive an unambiguous cross-category entity type conflict.

## 4. Validation Set Cleaning
1. **Remove `test` overlaps**: Remove all **359** `validation` rows whose exact tokens or normalised text matches any `test` row (must happen before checkpoint selection).
2. **Deduplicate**: Remove exact within-`validation` duplicates (preserving clean validation order).

## 5. Subsampling & Ablation Design (Step 4)
- Draw equal-sized training subsets (`N` rows, fixed `SEED=42`) from:
  - **Filtered pool** (Hygiene + Noise rules), and
  - **Unfiltered ablation pool** (Hygiene rules only — same `N`, changing only the noise-filtering decision).
- Convert BIO tags to the target JSON format `{"entities": [{"text": ..., "type": ...}]}` using the canonical entity extractor (`src/data_utils.py`).

# Step 4: Data Preparation, Filtering Log & Budget Report

Built reproducibly by `src/prepare_data.py` following [step4_decisions.md](step4_decisions.md).

## 1. Sequential Rule Log (`train` & `validation`)

| Stage / Rule | Group | Rows Before | Rows Removed | Rows After | % Removed (of stage input) |
|---|---|---:|---:|---:|---:|
| `H1_remove_test_overlap` | HYGIENE | 985,787 | 46 | 985,741 | 0.005% |
| `H2_remove_validation_overlap` | HYGIENE | 985,741 | 1,788 | 983,953 | 0.181% |
| `H3_dedupe_exact_duplicates` | HYGIENE | 983,953 | 22,445 | 961,508 | 2.281% |
| `N1_orphan_i` | NOISE | 961,508 | 3,721 | 957,787 | 0.387% |
| `N2_over_extended_ge8` | NOISE | 957,787 | 15,309 | 942,478 | 1.598% |
| `N3_punct_only_or_edge` | NOISE | 942,478 | 5,493 | 936,985 | 0.583% |
| `N4_function_word_entity` | NOISE | 936,985 | 3,731 | 933,254 | 0.398% |
| `N5_numeric_only_entity` | NOISE | 933,254 | 194 | 933,060 | 0.021% |
| `N6_adjacent_same_b` | NOISE | 933,060 | 14,646 | 918,414 | 1.570% |
| `N7_broken_devanagari_or_zw` | NOISE | 918,414 | 280 | 918,134 | 0.030% |
| `N8_probe_type_confusion` | NOISE | 918,134 | 1,562 | 916,572 | 0.170% |

- **Validation cleaning**: `13,460` raw $\to$ `-359` test overlaps $\to$ `-5` exact duplicates $\to$ **`13,096`** clean validation rows.
- **Test set**: **`867`** rows preserved in exact original order (never filtered or dropped).

## 2. Conflicting-Label Duplicate Groups in Raw `train`

- Exact-token duplicate groups (`count >= 2`): **20,128**
  - Groups with conflicting BIO tag sequences: **0**
  - Groups with conflicting extracted entity JSONs: **0** (spanning 0 rows)
- Normalised-text duplicate groups (`count >= 2`): **51,972**
  - Groups with conflicting extracted entity JSONs: **2,940** (spanning 6,413 rows)

### Sample Conflicting-Label Duplicate Groups

- **Group 1** (2x): `वाणिज्य और उद्योग मंत्री श्री पीयूष गोयल ने कहा कि यह एक वास्तविक एकल खिड़की प्रणाली होगी और इसके तहत सभी संबंधित राज्य सरकारों और केंद्रीय मंत्रालयों को बोर्ड में लिया जा रहा है ।`
  - `{"entities": [{"text": "पीयूष गोयल", "type": "PER"}, {"text": "केंद्रीय मंत्रालयों", "type": "ORG"}]}`
  - `{"entities": [{"text": "श्री पीयूष गोयल", "type": "PER"}, {"text": "केंद्रीय मंत्रालयों", "type": "ORG"}]}`
- **Group 2** (2x): `इसके बाद गुस्साए कांग्रेस के विधायक प्रताप दुधत ने भाजपा के विधायक जगदीश पंचाल पर माइक्रोफोन की छड़ से हमला कर दिया ।`
  - `{"entities": [{"text": "कांग्रेस", "type": "ORG"}, {"text": "प्रताप दुधत", "type": "PER"}, {"text": "भाजपा के विधायक जगदीश पंचाल", "type": "PER"}]}`
  - `{"entities": [{"text": "कांग्रेस", "type": "ORG"}, {"text": "प्रताप दुधत", "type": "PER"}, {"text": "भाजपा", "type": "ORG"}, {"text": "जगदीश पंचाल", "type": "PER"}]}`
- **Group 3** (2x): `इस अवसर पर एक विशाल जनसमूह को संबोधित करते हुए प्रधानमंत्री ने 19वें कुशोक बाकुला रिनपोचे के महान योगदान का स्मरण किया ।`
  - `{"entities": []}`
  - `{"entities": [{"text": "कुशोक बाकुला रिनपोचे", "type": "PER"}]}`

## 3. Before vs. After Distribution Comparison

| Dataset Stage | Rows | All-O Rows (%) | Total Entities | Entities/Row | PER (%) | ORG (%) | LOC (%) | Len Min/Med/Mean/P95/Max |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Raw train | 985,787 | 94,350 (9.57%) | 2,190,087 | 2.222 | 35.08% | 31.51% | 33.40% | 1 / 20 / 22.35 / 48 / 100 |
| Hygiene-only pool (ablation source) | 961,508 | 93,340 (9.71%) | 2,131,146 | 2.216 | 35.18% | 31.51% | 33.31% | 1 / 20 / 22.30 / 47 / 100 |
| Filtered pool (Hygiene + Noise) | 916,572 | 93,340 (10.18%) | 1,917,147 | 2.092 | 34.35% | 31.43% | 34.22% | 1 / 19 / 21.77 / 46 / 100 |
| Filtered train subset (N=20,000) | 20,000 | 2,025 (10.12%) | 42,057 | 2.103 | 34.37% | 31.31% | 34.32% | 1 / 19 / 21.85 / 46 / 100 |
| Unfiltered ablation subset (N=20,000) | 20,000 | 1,940 (9.70%) | 43,719 | 2.186 | 34.91% | 31.76% | 33.34% | 2 / 20 / 22.22 / 48 / 100 |

## 4. Training Size & T4 GPU Time-Budget Estimate

- **Chosen training size (`N`)**: **`20,000`** rows (1 epoch; paired with `20,000`-row unfiltered ablation set from the hygiene-cleaned pool).
- **Tokenizer**: `Qwen/Qwen2.5-1.5B-Instruct`
- **Sentence tokens (Qwen)**: mean `98.11`, median `87.0`, p95 `211.0`, p99 `294.01`, max `505`
- **Formatted SFT example tokens (system + sentence + chat template + target JSON)**: mean `266.56`, median `248.0`, p95 `433.0`, p99 `587.0`, max `1189`
- **Sequence length cap (`MAX_SEQ_LEN`)**: **`768`** tokens (`34` / 20,000 = `0.170%` exceed cap).
- **Effective tokens per training run**: `5,328,267` tokens.
- **Estimated free-tier T4 (16 GB) GPU time (pre-pilot assumption)** (at conservative 2,000–3,000 tok/s): `0.49–0.74 hours` per run (`1.48–2.22 hours` total across 3 planned runs).
- **Calibrated T4 (16 GB) GPU time from 50-step `fp16` LoRA pilot** ([pilot_benchmark.json](../results/pilot_benchmark.json)): measured **`768.76` non-pad tok/s** (including validation passes every 25 steps), **`8,864.05` MB** peak GPU memory, finite losses (`0.1492` $\to$ `0.0964` train, `0.1078` $\to$ `0.0999` eval), projecting **`1.925 hours` per 20,000-row run** (`3.85 hours` total across the 2 deadline-plan runs: `main_filtered_s42` and `ablation_unfiltered_s42`; second seed dropped due to the 19 Dec 2026 deadline, using paired bootstrap CIs for variance).

# Error Analysis on Test Split (`main_filtered_s42`)

> **Attribution & Verification Note**: The categorisation and one-line reasons in [results/error_analysis_labels.csv](../results/error_analysis_labels.csv) and this report were done by the coding agent (Antigravity / Claude) from reading the 60 sampled examples and have **not** been independently verified by a second human annotator.

Evaluated all **867** test sentences (`TP = 1,349`, `FP = 729`, `FN = 580`, `F1 = 0.6733`): **352** exact row matches and **515** mistake rows dumped to [errors.csv](../results/errors.csv).

> **Sample vs. Full-Set Scope**: **Section 1** reports manual row-level counts computed directly by `src/error_analysis.py` from the **60-row random sample** (`SEED=42`) in [error_analysis_labels.csv](../results/error_analysis_labels.csv). **Sections 2–5** report automatic rule-based counts over **all 515 mistake rows / 867 test rows**.

## 1. 60-Row Manual Sample Breakdown (Computed from `results/error_analysis_labels.csv`)

| Category (60-Row Sample, 1 Label/Row) | Rows | Share | Likely Fix |
|---|---:|---:|---|
| `spurious_entity` | 27 | 45.0% | Include clean negative (all-O) training sentences and filter/penalize generic nouns, festivals, role titles, and scheme names. |
| `boundary_error` | 21 | 35.0% | Clean and standardize ORG/LOC modifier and PER honorific span boundaries in training data, plus add parentheses-splitting examples like 'भाजपा ( ब )'. |
| `missed_entity` | 5 | 8.3% | Drop or relabel false-negative all-O training rows caused by weak alignment and oversample dense multi-entity sentences. |
| `gold_label_questionable` | 4 | 6.7% | Audit Naamapadam silver-to-gold boundaries/types (e.g., verb participles merged into names or city datelines tagged ORG) or report cleaned-test sensitivity. |
| `wrong_type` | 2 | 3.3% | Add targeted ORG vs LOC disambiguation examples (campuses, religious buildings, and regional offices) and re-balance type weights. |
| `invalid_json` | 1 | 1.7% | Raise max_new_tokens from 256 to 512 (or apply JSON-closing constrained decoding) for long multi-entity lists. |
| **Total sampled mistake rows** | **60** | **100.0%** | |

### Examples and Fixes by Sample Category

#### `spurious_entity` — Spurious entity (present in sentence, absent in gold) (27 / 60 sampled rows)
- **Likely fix**: Include clean negative (all-O) training sentences and filter/penalize generic nouns, festivals, role titles, and scheme names.
- **Example (`test[50]`)**: `मिथकों की कहानियों के अनुसार , ब्रह्मा ने एक विशाल यज्ञ के बाद कुरुक्षेत्र की भूमि से ब्रह्माण्ड का निर्माण किया ।` | **Gold**: `[{"text": "ब्रह्मा", "type": "PER"}, {"text": "कुरुक्षेत्र", "type": "LOC"}]` | **Pred**: `{"entities": [{"text": "ब्रह्मा", "type": "PER"}, {"text": "कुरुक्षेत्र", "type": "LOC"}, {"text": "ब्रह्माण्ड", "type": "LOC"}]}` — *Over-predicted cosmological common noun "ब्रह्माण्ड" as LOC alongside gold "ब्रह्मा" and "कुरुक्षेत्र".*
- **Example (`test[87]`)**: `भगवान शिव का सबसे प्रिय महीना सावन होता है ।` | **Gold**: `[{"text": "शिव", "type": "PER"}]` | **Pred**: `{"entities": [{"text": "शिव", "type": "PER"}, {"text": "सावन", "type": "PER"}]}` — *Tagged Hindu calendar month "सावन" as PER in a sentence about "शिव".*

#### `boundary_error` — Boundary error (partial overlap, honorific/modifier drift, split or merged span) (21 / 60 sampled rows)
- **Likely fix**: Clean and standardize ORG/LOC modifier and PER honorific span boundaries in training data, plus add parentheses-splitting examples like 'भाजपा ( ब )'.
- **Example (`test[47]`)**: `उन्होंने बताया कि मोदी अपने दौरे के दौरान जम्मू में एम्स , आईआईएम , आईआईटी , जम्मू - अखनूर रोड , शाहपुरकंडी रोड , सुंदरबनी कॉलेज और आईआईएमसी की नींव रखेंगे ।` | **Gold**: `[{"text": "मोदी", "type": "PER"}, {"text": "जम्मू", "type": "LOC"}, {"text": "एम्स", "type": "ORG"}, {"text": "आईआईएम", "type": "ORG"}, {"text": "आईआईटी", "type": "ORG"}, {"text": "जम्मू", "type": "LOC"}, {"text": "अखनूर", "type": "LOC"}, {"text": "शाहपुरकंडी", "type": "LOC"}, {"text": "सुंदरबनी", "type": "LOC"}, {"text": "आईआईएमसी", "type": "ORG"}]` | **Pred**: `{"entities": [{"text": "मोदी", "type": "PER"}, {"text": "जम्मू", "type": "LOC"}, {"text": "एम्स", "type": "ORG"}, {"text": "आईआईएम", "type": "ORG"}, {"text": "आईआईटी", "type": "ORG"}, {"text": "जम्मू - अखनूर रोड", "type": "LOC"}, {"text": "शाहपुरकंडी रोड", "type": "LOC"}, {"text": "सुंदरबनी कॉलेज", "type": "ORG"}, {"text": "आईआईएमसी", "type": "ORG"}]}` — *Expanded road/college spans ("जम्मू - अखनूर रोड", "शाहपुरकंडी रोड", "सुंदरबनी कॉलेज") where gold marked bare town names.*
- **Example (`test[53]`)**: `गांधी के साथ उनकी बहन और पूर्वी उत्तर प्रदेश की पार्टी प्रभारी प्रियंका वाड्रा गांधी मौजूद थीं .` | **Gold**: `[{"text": "गांधी", "type": "PER"}, {"text": "उत्तर प्रदेश", "type": "LOC"}, {"text": "प्रियंका वाड्रा गांधी", "type": "PER"}]` | **Pred**: `{"entities": [{"text": "गांधी", "type": "PER"}, {"text": "प्रदेश", "type": "LOC"}, {"text": "प्रियंका वाड्रा गांधी", "type": "PER"}]}` — *Truncated gold "उत्तर प्रदेश" (LOC) to "प्रदेश", dropping the leading token "उत्तर".*

#### `missed_entity` — Missed entity (false negative in valid JSON) (5 / 60 sampled rows)
- **Likely fix**: Drop or relabel false-negative all-O training rows caused by weak alignment and oversample dense multi-entity sentences.
- **Example (`test[10]`)**: `चार राज्यों ( पुड्डुचेरी , तमिलनाडु , गुजरात और आंध्र प्रदेश ) तथा नौ जिलों ( पुड्डुचेरी , श्रीकाकुलम , चंडीगढ़ , हिसार , कराईकल , लातूर , नेल्लोर , दक्षिण गोवा , वड़ोदरा ) को राष्ट्रीय स्वच्छ विद्यालय पुरस्कार से अधिक संख्या में पुरस्कृत स्कूलों के लिए मान्यता प्रमाण पत्र दिए जाएंगे ।` | **Gold**: `[{"text": "पुड्डुचेरी", "type": "LOC"}, {"text": "तमिलनाडु", "type": "LOC"}, {"text": "गुजरात", "type": "LOC"}, {"text": "आंध्र प्रदेश", "type": "LOC"}, {"text": "पुड्डुचेरी", "type": "LOC"}, {"text": "श्रीकाकुलम", "type": "LOC"}, {"text": "चंडीगढ़", "type": "LOC"}, {"text": "हिसार", "type": "LOC"}, {"text": "कराईकल", "type": "LOC"}, {"text": "लातूर", "type": "LOC"}, {"text": "नेल्लोर", "type": "LOC"}, {"text": "दक्षिण गोवा", "type": "LOC"}, {"text": "वड़ोदरा", "type": "LOC"}, {"text": "राष्ट्रीय स्वच्छ विद्यालय", "type": "ORG"}]` | **Pred**: `{"entities": [{"text": "पुड्डुचेरी", "type": "LOC"}, {"text": "तमिलनाडु", "type": "LOC"}, {"text": "गुजरात", "type": "LOC"}, {"text": "आंध्र प्रदेश", "type": "LOC"}, {"text": "पुड्डुचेरी", "type": "LOC"}, {"text": "श्रीकाकुलम", "type": "LOC"}, {"text": "चंडीगढ़", "type": "LOC"}, {"text": "हिसार", "type": "LOC"}, {"text": "कराईकल", "type": "LOC"}, {"text": "लातूर", "type": "LOC"}, {"text": "नेल्लोर", "type": "LOC"}, {"text": "दक्षिण गोवा", "type": "LOC"}, {"text": "वड़ोदरा", "type": "LOC"}]}` — *Extracted all 13 LOC names cleanly but missed the 14th entity "राष्ट्रीय स्वच्छ विद्यालय" (ORG).*
- **Example (`test[194]`)**: `न्यूज़ एजेंसी एएनआई के मुताबिक़ , येचुरी ने कहा कि संघ की विचारधारा एक राष्ट्र , एक भाषा और एक संस्कृति की है , जिसे स्वीकार नहीं किया जा सकता ।` | **Gold**: `[{"text": "एएनआई", "type": "ORG"}, {"text": "येचुरी", "type": "PER"}, {"text": "संघ", "type": "ORG"}]` | **Pred**: `{"entities": [{"text": "एएनआई", "type": "ORG"}, {"text": "येचुरी", "type": "PER"}]}` — *Missed "संघ" (ORG) while correctly extracting "एएनआई" and "येचुरी".*

#### `gold_label_questionable` — Questionable gold label (noisy upstream annotation) (4 / 60 sampled rows)
- **Likely fix**: Audit Naamapadam silver-to-gold boundaries/types (e.g., verb participles merged into names or city datelines tagged ORG) or report cleaned-test sensitivity.
- **Example (`test[376]`)**: `अम्बाला शहर , 7 मई ( हप्र )` | **Gold**: `[{"text": "अम्बाला", "type": "ORG"}]` | **Pred**: `{"entities": [{"text": "अम्बाला", "type": "LOC"}, {"text": "हप्र", "type": "LOC"}]}` — *Gold labeled city dateline "अम्बाला" as ORG instead of LOC (model predicted LOC plus spurious "हप्र").*
- **Example (`test[634]`)**: `सरयूतट पर लेजर शो के जरिए उभरे राम के प्रसंग` | **Gold**: `[{"text": "उभरे राम", "type": "PER"}]` | **Pred**: `{"entities": [{"text": "सरयूतट", "type": "LOC"}, {"text": "लेजर शो", "type": "PER"}, {"text": "उभरे राम", "type": "PER"}]}` — *Gold span "उभरे राम" (PER) merges verb participle "उभरे" into the name and omits "सरयूतट" (LOC).*

#### `wrong_type` — Wrong entity type (exact span text, wrong PER/ORG/LOC label) (2 / 60 sampled rows)
- **Likely fix**: Add targeted ORG vs LOC disambiguation examples (campuses, religious buildings, and regional offices) and re-balance type weights.
- **Example (`test[321]`)**: `तेलंगानाः असदुद्दीन ओवैसी और चार अन्य को 2005 मुतंगी मस्जिद विध्वंस मामले में कोर्ट ने किया बरी ।` | **Gold**: `[{"text": "तेलंगानाः", "type": "LOC"}, {"text": "असदुद्दीन ओवैसी", "type": "PER"}, {"text": "मुतंगी मस्जिद", "type": "ORG"}]` | **Pred**: `{"entities": [{"text": "तेलंगानाः", "type": "LOC"}, {"text": "असदुद्दीन ओवैसी", "type": "PER"}, {"text": "मुतंगी मस्जिद", "type": "LOC"}]}` — *Tagged mosque "मुतंगी मस्जिद" as LOC instead of gold ORG (religious site LOC vs ORG ambiguity).*
- **Example (`test[545]`)**: `इसी आलोक में राष्ट्रीय स्वयंसेवक संघ द्वारा रविवार को मधेपुरा में भी शस्त्र पूजन एवं पथ संचालन का आयोजन किया गया , जिसका समापन वेद व्यास कॉलेज मधेपुरा में हुआ .` | **Gold**: `[{"text": "राष्ट्रीय स्वयंसेवक संघ", "type": "ORG"}, {"text": "मधेपुरा", "type": "LOC"}, {"text": "वेद व्यास कॉलेज मधेपुरा", "type": "LOC"}]` | **Pred**: `{"entities": [{"text": "राष्ट्रीय स्वयंसेवक संघ", "type": "ORG"}, {"text": "मधेपुरा", "type": "LOC"}, {"text": "वेद व्यास कॉलेज मधेपुरा", "type": "ORG"}]}` — *Tagged "वेद व्यास कॉलेज मधेपुरा" as ORG instead of gold LOC (campus ORG vs LOC ambiguity).*

#### `invalid_json` — Invalid JSON (output truncated at max_new_tokens=256) (1 / 60 sampled rows)
- **Likely fix**: Raise max_new_tokens from 256 to 512 (or apply JSON-closing constrained decoding) for long multi-entity lists.
- **Example (`test[41]`)**: `वेबिनार के दौरान 12 भारतीय रक्षा कंपनियों - अशोक लीलैंड , बीईएमएल , भारत इलेक्ट्रोनिक्स लिमिटेड , हिन्दुस्तान एयरोनोटिक्स लिमिटेड , एल एंड टी डिफेंस , महिन्द्रा डिफेंस सिस्टम लिमिटेड , एमकेयू लिमिटेड , ओएफबी , एसएसएस स्प्रिंग्स , टॉक प्रो रेडियोज़ , टाटा एडवांस सिस्टम लिमिटेड और यमन टेक्नोलॉजिज़ प्राइवेट लिमिटेड द्वारा तैयार उत्पादों को बृहद मंचों पर दर्शाया गया , जिन्हें भारत की ओर से उपलब्ध कराया जा सकता है` | **Gold**: `[{"text": "भारतीय रक्षा कंपनियों", "type": "ORG"}, {"text": "अशोक लीलैंड", "type": "ORG"}, {"text": "बीईएमएल", "type": "ORG"}, {"text": "भारत इलेक्ट्रोनिक्स लिमिटेड", "type": "ORG"}, {"text": "हिन्दुस्तान एयरोनोटिक्स लिमिटेड", "type": "ORG"}, {"text": "एल एंड टी डिफेंस", "type": "ORG"}, {"text": "महिन्द्रा डिफेंस सिस्टम लिमिटेड", "type": "ORG"}, {"text": "एमकेयू लिमिटेड", "type": "ORG"}, {"text": "ओएफबी", "type": "ORG"}, {"text": "एसएसएस स्प्रिंग्स", "type": "ORG"}, {"text": "टॉक प्रो रेडियोज़", "type": "ORG"}, {"text": "टाटा एडवांस सिस्टम लिमिटेड", "type": "ORG"}, {"text": "यमन टेक्नोलॉजिज़ प्राइवेट लिमिटेड", "type": "ORG"}, {"text": "भारत", "type": "LOC"}]` | **Pred**: `{"entities": [{"text": "अशोक लीलैंड", "type": "ORG"}, {"text": "भारत इलेक्ट्रोनिक्स लिमिटेड", "type": "ORG"}, {"text": "हिन्दुस्तान एयरोनोटिक्स लिमिटेड", "type": "ORG"}, {"text": "एल एंड टी डिफेंस", "type": "ORG"}, {"text": "महिन्द्रा डिफेंस सिस्टम लिमिटेड", "type": "ORG"}, {"text": "एमकेयू लिमिटेड", "type": "ORG"}, {"text": "ओएफबी", "type": "ORG"}, {"text": "एसएसएस स्प्रिंग्स", "type": "ORG"}, {"text": "टॉक प्रो रेडि�` — *Valid JSON list of defense companies truncated mid-string at max_new_tokens=256, losing 14 gold entities.*
- **Example 2 (full-set `test[226]`)**: `पर्थ स्कॉर्चर्स टीम : मिचेल मार्श ( कप्तान ) , जेसन रॉय , कैमरून बैनक्रॉफ्ट , एश्टन एगर , लियाम लिविंगस्टोन , कैमरून ग्रीन , आरोन हार्डी , जोश इंग्लिस , फवाद अहमद , कैमरन गैनन , जेसन बेहरेनडोर्फ , मैट केली , जोएल पेरिस , कर्टिस पैटरसन , एंड्रयू टाई , सैम व्हिटमैन , झाए रिचर्डसन , एश्टन टर्नर ।` | **Gold count**: `19` | **Pred tail**: `PER"}, {"text": "कैमरन गैनन", "type": "PER"}, {"text": "जेसन बेहरेनडोर्फ", "type` — *Hit `max_new_tokens=256` mid-JSON on a 19-entity cricket roster.*

## 2. Full-Set Reconciled Entity-Level Error Counts (All `515` Mistake Rows / `867` Test Rows)

- **Scorer raw totals**: `TP = 1,349`, `FP = 729`, `FN = 580` (`FP + FN = 1,309`).
- **1-to-1 error accounting**: Every paired mistake (`entity_type_confusion`, `boundary_mismatch`, `boundary_and_type_mismatch` paired with a remaining gold entity) consumes **1 FP + 1 FN** and is counted **once** (`306` paired errors). Unpaired FPs = `423`; unpaired FNs = `274`.
- **Exact reconciliation**: `FP: 306 + 423 = 729` | `FN: 306 + 274 = 580` | **Total reconciled entity-level errors**: `1,003`.

| Entity-Level Error Category (Full Test Set) | Count | Share | Suggested Fix |
|---|---:|---:|---|
| `extra_entity_in_sentence` | 376 | 37.5% | Include clean negative (all-O) examples in training so the model avoids tagging common nouns, festivals, titles, and generic schemes. |
| `boundary_mismatch` | 243 | 24.2% | Standardize title/honorific (e.g., श्री, स्वामी, मेजर) and trailing modifier/postposition span conventions across training targets. |
| `missed_entity_fn_valid_json` | 165 | 16.5% | Filter false-negative all-O training rows and expand coverage of nested acronyms, rare proper nouns, and repeated sentence mentions. |
| `missed_entity_fn_truncated_json` | 109 | 10.9% | Increase max_new_tokens from 256 to 512 on dense multi-entity lists so JSON generation completes cleanly. |
| `boundary_and_type_mismatch` | 61 | 6.1% | Jointly enforce span-boundary conventions and entity-type disambiguation on multi-word organisation/location phrases. |
| `entity_type_confusion` | 48 | 4.8% | Add disambiguation examples distinguishing ORG vs LOC (institutions, mosques, city datelines) and tighten type-noise filtering. |
| `true_hallucination_not_in_sentence` | 1 | 0.1% | Verify generated spans against input sentence substrings or constrain decoding to sentence tokens to eliminate vowel/spelling drift. |
| **Total reconciled entity-level errors** | **1003** | **100.0%** | |

### Observed Negative / Edge Checks Across the Full Set
- **True hallucination (text not in sentence)**: **`1`** event (`test[256]`: sentence `'ऍरिस ( बौना ग्रह )'` -> predicted `'एरिस'`, Devanagari chandra-e normalization).
- **Duplicate over-generation beyond sentence multiplicity**: **`0`** events (repeating spans already in the sentence matches multi-mention inputs rather than repetition loops).
- **Same-type spacing/whitespace-only mismatch**: **`0`** events.
- **Over-long unmatched predictions (`>= 5` tokens)**: **`18`** spans (e.g., `test[8]` `'चीनी शॉर्ट - वीडियो मेकिंग ऐप टिकटॉक'` vs gold `'टिकटॉक'`).

## 3. Invalid-JSON Classification (`9` Rows Out of `867`)

- `max_new_tokens_truncation`: **`9`** rows (`0` repetition loops, `0` non-truncation syntax errors). Every failure is valid JSON up to the `256`-token generation cap on long multi-entity lists (`test[41, 92, 226, 327, 552, 590, 698, 742, 755]`), losing **109** gold entities.
- **Real examples**: `test[41]` (14 gold defense companies, truncated at `'...टॉक प्रो रेडि'`) and `test[552]` (19 gold athletes, truncated mid-object).
- **Likely fix**: Increase `--max-new-tokens` from `256` to `512` (recovers at most those `109` gold entities across the `9` rows).

## 4. Automatic Type Confusion Matrix & Span-Length Distribution (Full Set)

### Type Confusion Matrix (`Gold -> Pred`)

| Confusion Pair (`Gold -> Pred`) | Exact-Span Match | Boundary Overlap + Wrong Type | Total |
|---|---:|---:|---:|
| `ORG -> LOC` | 10 | 29 | 39 |
| `ORG -> PER` | 9 | 13 | 22 |
| `LOC -> PER` | 17 | 3 | 20 |
| `LOC -> ORG` | 4 | 12 | 16 |
| `PER -> LOC` | 7 | 2 | 9 |
| `PER -> ORG` | 1 | 2 | 3 |

### Entity Span Token-Length Distribution (Whitespace Tokens)

| Tokens per Entity | Gold Entities | Predicted Entities (Valid JSON) |
|---:|---:|---:|
| 1 | 899 | 1195 |
| 2 | 744 | 626 |
| 3 | 195 | 179 |
| 4 | 63 | 49 |
| 5 | 19 | 20 |
| 6 | 4 | 4 |
| 7 | 3 | 3 |
| 8 | 2 | 2 |
| **Total** | **1929** | **2078** |

## 5. Deep Dive: Why `ORG` Is the Weakest Entity Type (`F1 = 0.5911`)

`ORG` lags `PER` (`0.7029`) and `LOC` (`0.7081`) by over `11` F1 points (`Precision = 0.5563`, `Recall = 0.6305`, `TP = 331`, `FP = 264`, `FN = 194`). Automatic counts across all test rows show three concrete patterns:

1. **Heavy over-prediction of generic multi-word nouns as `ORG` (observed)**: Predicted `ORG` accounts for **172 / 376 (45.7%)** of all `extra_entity_in_sentence` false positives—far more than `LOC` (`103`) or `PER` (`101`). In sampled rows, the model routinely tags schemes, administrative units, product kits, and common noun phrases (e.g., `'टास्क फोर्स'` in `test[168]`, `'जिला प्रशासन'` in `test[250]`, `'वॉट्सएप ग्रुप'` in `test[335]`, `'दिव्या जीवन किट'` in `test[601]`, `'आशा प्रशिक्षण'` in `test[666]`).
2. **`ORG` vs. `LOC` institutional/location ambiguity (observed)**: `ORG <-> LOC` accounts for `14` exact-span confusions (`ORG->LOC=10`, `LOC->ORG=4`) and `41` boundary+type overlaps (`ORG->LOC=29`, `LOC->ORG=12`). Examples include `'मुतंगी मस्जिद'` (`test[321]`), `'वेद व्यास कॉलेज मधेपुरा'` (`test[545]`), `'सुंदरबनी कॉलेज'` (`test[47]`), and `'दिल्ली विधानसभा'` (`test[211]`).
3. **`ORG` acronyms, missed entities, and boundary splits (observed)**: Gold `ORG` suffers `68` missed entities in valid JSON (higher than `LOC=59` and `PER=38`, even though `ORG` has fewer gold entities than `PER` or `LOC`!) plus `59` boundary mismatches on gold `ORG` (e.g., splitting `'भारतीय जनता पार्टी ( भाजपा )'` in `test[536]`, `'जद ( यू )'` in `test[313]`, or missing `'संघ'` in `test[194]` and `'राजग'` in `test[313]`).
- **Hypotheses (not directly proven from test predictions alone)**: First, Naamapadam's weak alignment likely assigns inconsistent `ORG` vs `LOC` labels to buildings, colleges, and city-headed offices (`LOC->ORG` or `ORG->LOC` depending on postposition like `'में'`), giving the 1.5B LoRA adapter mixed supervision. Second, descriptive Hindi noun phrases (`... मंत्रालय`, `... समिति`, `... मिशन`, `... योजना`) resemble valid `ORG` heads syntactically, driving the `172` extra `ORG` FPs when positive-only bias is learned.

## 6. Full 60-Row Sample Table (from `results/error_analysis_labels.csv`, `SEED=42`)

| # | `row_id` | Assigned Category | One-Line Reason |
|---:|---:|---|---|
| 1 | `test[10]` | `missed_entity` | Extracted all 13 LOC names cleanly but missed the 14th entity "राष्ट्रीय स्वच्छ विद्यालय" (ORG). |
| 2 | `test[41]` | `invalid_json` | Valid JSON list of defense companies truncated mid-string at max_new_tokens=256, losing 14 gold entities. |
| 3 | `test[47]` | `boundary_error` | Expanded road/college spans ("जम्मू - अखनूर रोड", "शाहपुरकंडी रोड", "सुंदरबनी कॉलेज") where gold marked bare town names. |
| 4 | `test[50]` | `spurious_entity` | Over-predicted cosmological common noun "ब्रह्माण्ड" as LOC alongside gold "ब्रह्मा" and "कुरुक्षेत्र". |
| 5 | `test[53]` | `boundary_error` | Truncated gold "उत्तर प्रदेश" (LOC) to "प्रदेश", dropping the leading token "उत्तर". |
| 6 | `test[87]` | `spurious_entity` | Tagged Hindu calendar month "सावन" as PER in a sentence about "शिव". |
| 7 | `test[91]` | `spurious_entity` | Tagged sentence-initial common noun "बाल" (hair) as PER alongside "फ्रेडरिक वूड जोन्स". |
| 8 | `test[152]` | `spurious_entity` | Tagged generic childcare center noun "आंगनवाड़ी" as LOC alongside gold "राष्ट्रीय खेल विश्वविद्यालय". |
| 9 | `test[154]` | `boundary_error` | Merged location "देवरिया" into person span "देवरिया श्रीपति मिश्रा" (PER) and tagged title "एसपी" as ORG. |
| 10 | `test[167]` | `spurious_entity` | Tagged newspaper dateline bureau abbreviation "निस" as LOC alongside "तरावड़ी". |
| 11 | `test[168]` | `spurious_entity` | Extracted all 10 gold ORGs accurately plus generic phrase "टास्क फोर्स" as an extra ORG. |
| 12 | `test[184]` | `boundary_error` | Included preceding adjective "पड़ोसी" inside "पड़ोसी विजयनगरम" (LOC) instead of "विजयनगरम". |
| 13 | `test[193]` | `spurious_entity` | Over-predicted sports terms "इनडोर" (PER) and "विश्व सीरीज" (ORG) when gold is empty. |
| 14 | `test[194]` | `missed_entity` | Missed "संघ" (ORG) while correctly extracting "एएनआई" and "येचुरी". |
| 15 | `test[202]` | `spurious_entity` | Tagged film-title word "गोरी" as PER in a short title with empty gold. |
| 16 | `test[208]` | `boundary_error` | Included relationship noun "हज़्बंड" inside "हज़्बंड राज कुंद्रा" (PER). |
| 17 | `test[211]` | `boundary_error` | Split "दिल्ली विधानसभा" (ORG) into "दिल्ली" (LOC) and tagged common noun "करोड़पति" as PER. |
| 18 | `test[229]` | `boundary_error` | Dropped surname "दातार" from "श्रीकांत दातार" (PER), outputting only "श्रीकांत". |
| 19 | `test[250]` | `spurious_entity` | Tagged generic phrases "स्थानीय" and "जिला प्रशासन" as ORG in an empty-gold sentence. |
| 20 | `test[277]` | `boundary_error` | Shortened gold "संयुक्त राज्य अमेरिका" (LOC) to "अमेरिका" while matching the other three LOCs. |
| 21 | `test[307]` | `missed_entity` | Missed "गवर्निंग काउंसिल" (ORG) and tagged "बॉडी" from "जनरल बॉडी" as PER. |
| 22 | `test[313]` | `boundary_error` | Split "जद ( यू )" (ORG) into "जद" and "यू" and missed coalition acronym "राजग" (ORG). |
| 23 | `test[319]` | `spurious_entity` | Tagged parenthetical dateline bureau code "निस" as LOC alongside "अंबाला". |
| 24 | `test[321]` | `wrong_type` | Tagged mosque "मुतंगी मस्जिद" as LOC instead of gold ORG (religious site LOC vs ORG ambiguity). |
| 25 | `test[335]` | `spurious_entity` | Tagged generic phrase "वॉट्सएप ग्रुप" as ORG alongside "मूसा" and "टेलिग्राम". |
| 26 | `test[376]` | `gold_label_questionable` | Gold labeled city dateline "अम्बाला" as ORG instead of LOC (model predicted LOC plus spurious "हप्र"). |
| 27 | `test[386]` | `boundary_error` | Dropped first token "मम्मा" from "मम्मा बैंग्टा" (PER), outputting only "बैंग्टा". |
| 28 | `test[410]` | `spurious_entity` | Tagged religious adjective "हिंदू" twice as LOC (matching sentence occurrences) in an empty-gold sentence. |
| 29 | `test[426]` | `boundary_error` | Included prefix "श्री" and dropped trailing "जी" ("श्री मदन लाल खुराना" vs gold "मदन लाल खुराना जी"). |
| 30 | `test[435]` | `spurious_entity` | Tagged film title parts "मणिकर्णिकाः" and "द क्वीन ऑफ झांसी" as LOC when gold is empty. |
| 31 | `test[440]` | `boundary_error` | Dropped given name "नियाल ओ '" from "नियाल ओ ' ब्रायन" (PER), outputting only "ब्रायन". |
| 32 | `test[442]` | `boundary_error` | Merged surname "ब्रायन" with country "आयरलैंड" into "ब्रायन आयरलैंड" (PER), missing LOC "आयरलैंड". |
| 33 | `test[446]` | `boundary_error` | Included military rank "सूबेदार मेजर" inside "सूबेदार मेजर ब्रह्मू" (PER) instead of "ब्रह्मू". |
| 34 | `test[452]` | `spurious_entity` | Tagged role title "कन्वेनर" as ORG alongside "नेशनल आरटीआई फोरम". |
| 35 | `test[458]` | `spurious_entity` | Over-predicted academic terms "कॉलेज कला", "विज्ञान", "बीए बीएससी बीकॉम", and "बीबीओयू" as ORG when gold is empty. |
| 36 | `test[473]` | `spurious_entity` | Tagged "धड़ हॉलीवुड" (LOC) including common noun "धड़" when gold omitted "हॉलीवुड". |
| 37 | `test[504]` | `boundary_error` | Truncated "बायर्न म्यूनिख" (ORG) to "बायर्न" and missed country "ब्राजील" (LOC). |
| 38 | `test[508]` | `spurious_entity` | Tagged common adjective "बंद" (closed) as LOC in a sports headline. |
| 39 | `test[511]` | `boundary_error` | Extracted only middle head noun "प्राधिकारी" (ORG) of gold "परीक्षा नियामक प्राधिकारी कार्यालय". |
| 40 | `test[517]` | `spurious_entity` | Tagged poetic nouns "जज़बा" and "ए" as PER in a couplet with empty gold. |
| 41 | `test[522]` | `spurious_entity` | Tagged campaign phrase "भारत मिशन" as ORG when gold omitted "स्वच्छ भारत मिशन". |
| 42 | `test[536]` | `boundary_error` | Split gold "भारतीय जनता पार्टी ( भाजपा )" (ORG) into separate spans "भारतीय जनता पार्टी" and "भाजपा". |
| 43 | `test[545]` | `wrong_type` | Tagged "वेद व्यास कॉलेज मधेपुरा" as ORG instead of gold LOC (campus ORG vs LOC ambiguity). |
| 44 | `test[601]` | `spurious_entity` | Tagged product name "दिव्या जीवन किट" as ORG alongside "दिल्ली" and "टेलीवन कंज्यूमर प्राइवेट लिमिटेड". |
| 45 | `test[610]` | `boundary_error` | Included honorific "स्वामी" inside "स्वामी अग्निवेश" (PER) whereas gold annotated "अग्निवेश". |
| 46 | `test[614]` | `boundary_error` | Extended "आसियान" (ORG) to "आसियान संघ" and missed one of three occurrences of "ईरान" (LOC). |
| 47 | `test[627]` | `spurious_entity` | Tagged film title "पद्मावती" as PER alongside "संजय लीला भंसाली" and "दीपिका पादुकोण". |
| 48 | `test[634]` | `gold_label_questionable` | Gold span "उभरे राम" (PER) merges verb participle "उभरे" into the name and omits "सरयूतट" (LOC). |
| 49 | `test[638]` | `missed_entity` | Missed country "पुर्तगाल" (LOC) while extracting "क्रिस्टियानो रोनाल्डो" (PER). |
| 50 | `test[642]` | `boundary_error` | Split gold "धोलेड़ा क्रेशर जोन" (LOC) into two spans "धोलेड़ा" and "क्रेशर जोन". |
| 51 | `test[650]` | `spurious_entity` | Tagged film name "पीताम्बर" and "बॉलीवुड" as LOC alongside "वि किशन" (PER). |
| 52 | `test[666]` | `spurious_entity` | Tagged training scheme "आशा प्रशिक्षण" as ORG alongside the 3 gold entities. |
| 53 | `test[668]` | `spurious_entity` | Tagged four Hindu festivals ("धनतेरस", "दिवाली", "गोवर्द्धन पूजा", "भैयादूज") as PER when gold is empty. |
| 54 | `test[670]` | `spurious_entity` | Tagged Vastu compass directions "ईशान कोण" and "नैऋत्य कोण" as PER when gold is empty. |
| 55 | `test[730]` | `spurious_entity` | Tagged "पार्थी" and common noun "जूस" (juice) as PER alongside "आकाश सिंह चंदेल". |
| 56 | `test[733]` | `missed_entity` | Missed "विजिलेंस" (ORG) and tagged leading dateline location "कुल्लू" as PER. |
| 57 | `test[779]` | `gold_label_questionable` | Gold annotated bare generic "रोड" (LOC) and truncated "अकबर मैरिज हाल" to "अकबर मैरिज". |
| 58 | `test[785]` | `gold_label_questionable` | Gold tagged village "सरैंया नान्हू" as PER and omitted person "देवी" ("लेखपाल देवी"). |
| 59 | `test[792]` | `spurious_entity` | Tagged literary nouns "प्रणय" and "श्रृंगार" as PER (gold and pred both contain fused span "नागार्जुन निराला"). |
| 60 | `test[796]` | `boundary_error` | Split "रिंकू सियार" (PER) into "रिंकू" (PER) and tagged adjective "बेशर्म" as an extra PER. |
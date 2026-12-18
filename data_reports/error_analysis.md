# Error Analysis on Test Split (`main_filtered_s42`)

> **Attribution & Verification Note**: Error categorisation in this report and the per-example labels/reasons in [results/error_analysis_labels.csv](../results/error_analysis_labels.csv) were produced by the AI coding agent (Antigravity) after inspecting the 60 sampled test examples and have **not** been independently verified by a human annotator.

Analyzed **867** test sentences (**515** mistake rows dumped to [errors.csv](../results/errors.csv); **352** exact row matches).

## 1. Reconciled Entity-Level Error Counts

- **Scorer raw totals**: `TP = 1,349`, `FP = 729`, `FN = 580` (`FP + FN = 1,309`).
- **1-to-1 error accounting**: Every paired mistake (`entity_type_confusion`, `boundary_mismatch`, `boundary_and_type_mismatch` with a remaining gold entity) pairs **1 FP + 1 FN** and is counted **once** (`306` paired errors). Remaining unpaired FPs = `423`; remaining unpaired FNs = `274`.
- **Exact reconciliation checks**: `FP: 306 + 423 = 729` | `FN: 306 + 274 = 580` | **Total entity-level errors**: `1,003` (`729 + 580 - 306`).

| Entity-Level Error Category | Count | Share | Suggested Fix |
|---|---:|---:|---|
| `extra_entity_in_sentence` | 376 | 37.5% | Include clean negative (all-O) examples and penalize generic nouns/titles/festivals tagged as entities. |
| `boundary_mismatch` | 243 | 24.2% | Standardize title/honourific (e.g., श्री, डा, मुख्यमंत्री) and trailing modifier/postposition span conventions in training targets. |
| `missed_entity_fn_valid_json` | 165 | 16.5% | Filter or relabel false-negative all-O training rows (where alignment dropped proper nouns) and expand rare/transliterated entity coverage. |
| `missed_entity_fn_truncated_json` | 109 | 10.9% | Increase max_new_tokens from 256 to 512 on long multi-entity sentences (all 9 invalid-JSON rows hit the 256-token cap mid-JSON; 0 repetition loops). |
| `boundary_and_type_mismatch` | 61 | 6.1% | Jointly enforce span-boundary conventions and entity-type disambiguation on multi-word organisation/location phrases. |
| `entity_type_confusion` | 48 | 4.8% | Oversample or re-weight disambiguation examples (e.g., ORG vs LOC for institutions/ministries, PER vs ORG/LOC for festivals/languages) and tighten type-noise filtering. |
| `true_hallucination_not_in_sentence` | 1 | 0.1% | Verify generated spans against input sentence substrings (or constrain decoding to sentence tokens) to eliminate ungrounded spans. |
| **Total reconciled entity-level errors** | **1003** | **100.0%** | |

## 2. Invalid-JSON Breakdown (`9` Rows)

- `max_new_tokens_truncation`: **9** rows (0 repetition loops, 0 non-truncation syntax errors).

## 3. Sampled Mistakes (60 Random Rows, Seed 42)

### 1. `test[10]` — Categories: `missed_entity_fn_valid_json` (FP=0, FN=1)
- **Sentence**: `चार राज्यों ( पुड्डुचेरी , तमिलनाडु , गुजरात और आंध्र प्रदेश ) तथा नौ जिलों ( पुड्डुचेरी , श्रीकाकुलम , चंडीगढ़ , हिसार , कराईकल , लातूर , नेल्लोर , दक्षिण गोवा , वड़ोदरा ) को राष्ट्रीय स्वच्छ विद्यालय पुरस्कार से अधिक संख्या में पुरस्कृत स्कूलों के लिए मान्यता प्रमाण पत्र दिए जाएंगे ।`
- **Gold**: `[{"text": "पुड्डुचेरी", "type": "LOC"}, {"text": "तमिलनाडु", "type": "LOC"}, {"text": "गुजरात", "type": "LOC"}, {"text": "आंध्र प्रदेश", "type": "LOC"}, {"text": "पुड्डुचेरी", "type": "LOC"}, {"text": "श्रीकाकुलम", "type": "LOC"}, {"text": "चंडीगढ़", "type": "LOC"}, {"text": "हिसार", "type": "LOC"}, {"text": "कराईकल", "type": "LOC"}, {"text": "लातूर", "type": "LOC"}, {"text": "नेल्लोर", "type": "LOC"}, {"text": "दक्षिण गोवा", "type": "LOC"}, {"text": "वड़ोदरा", "type": "LOC"}, {"text": "राष्ट्रीय स्वच्छ विद्यालय", "type": "ORG"}]`
- **Pred**: `{"entities": [{"text": "पुड्डुचेरी", "type": "LOC"}, {"text": "तमिलनाडु", "type": "LOC"}, {"text": "गुजरात", "type": "LOC"}, {"text": "आंध्र प्रदेश", "type": "LOC"}, {"text": "पुड्डुचेरी", "type": "LOC"}, {"text": "श्रीकाकुलम", "type": "LOC"}, {"text": "चंडीगढ़", "type": "LOC"}, {"text": "हिसार", "type": "LOC"}, {"text": "कराईकल", "type": "LOC"}, {"text": "लातूर", "type": "LOC"}, {"text": "नेल्लोर", "type": "LOC"}, {"text": "दक्षिण गोवा", "type": "LOC"}, {"text": "वड़ोदरा", "type": "LOC"}]}`

### 2. `test[41]` — Categories: `missed_entity_fn_truncated_json` (FP=0, FN=14)
- **Sentence**: `वेबिनार के दौरान 12 भारतीय रक्षा कंपनियों - अशोक लीलैंड , बीईएमएल , भारत इलेक्ट्रोनिक्स लिमिटेड , हिन्दुस्तान एयरोनोटिक्स लिमिटेड , एल एंड टी डिफेंस , महिन्द्रा डिफेंस सिस्टम लिमिटेड , एमकेयू लिमिटेड , ओएफबी , एसएसएस स्प्रिंग्स , टॉक प्रो रेडियोज़ , टाटा एडवांस सिस्टम लिमिटेड और यमन टेक्नोलॉजिज़ प्राइवेट लिमिटेड द्वारा तैयार उत्पादों को बृहद मंचों पर दर्शाया गया , जिन्हें भारत की ओर से उपलब्ध कराया जा सकता है`
- **Gold**: `[{"text": "भारतीय रक्षा कंपनियों", "type": "ORG"}, {"text": "अशोक लीलैंड", "type": "ORG"}, {"text": "बीईएमएल", "type": "ORG"}, {"text": "भारत इलेक्ट्रोनिक्स लिमिटेड", "type": "ORG"}, {"text": "हिन्दुस्तान एयरोनोटिक्स लिमिटेड", "type": "ORG"}, {"text": "एल एंड टी डिफेंस", "type": "ORG"}, {"text": "महिन्द्रा डिफेंस सिस्टम लिमिटेड", "type": "ORG"}, {"text": "एमकेयू लिमिटेड", "type": "ORG"}, {"text": "ओएफबी", "type": "ORG"}, {"text": "एसएसएस स्प्रिंग्स", "type": "ORG"}, {"text": "टॉक प्रो रेडियोज़", "type": "ORG"}, {"text": "टाटा एडवांस सिस्टम लिमिटेड", "type": "ORG"}, {"text": "यमन टेक्नोलॉजिज़ प्राइवेट लिमिटेड", "type": "ORG"}, {"text": "भारत", "type": "LOC"}]`
- **Pred**: `{"entities": [{"text": "अशोक लीलैंड", "type": "ORG"}, {"text": "भारत इलेक्ट्रोनिक्स लिमिटेड", "type": "ORG"}, {"text": "हिन्दुस्तान एयरोनोटिक्स लिमिटेड", "type": "ORG"}, {"text": "एल एंड टी डिफेंस", "type": "ORG"}, {"text": "महिन्द्रा डिफेंस सिस्टम लिमिटेड", "type": "ORG"}, {"text": "एमकेयू लिमिटेड", "type": "ORG"}, {"text": "ओएफबी", "type": "ORG"}, {"text": "एसएसएस स्प्रिंग्स", "type": "ORG"}, {"text": "टॉक प्रो रेडि�`

### 3. `test[47]` — Categories: `boundary_and_type_mismatch, boundary_mismatch, missed_entity_fn_valid_json` (FP=3, FN=4)
- **Sentence**: `उन्होंने बताया कि मोदी अपने दौरे के दौरान जम्मू में एम्स , आईआईएम , आईआईटी , जम्मू - अखनूर रोड , शाहपुरकंडी रोड , सुंदरबनी कॉलेज और आईआईएमसी की नींव रखेंगे ।`
- **Gold**: `[{"text": "मोदी", "type": "PER"}, {"text": "जम्मू", "type": "LOC"}, {"text": "एम्स", "type": "ORG"}, {"text": "आईआईएम", "type": "ORG"}, {"text": "आईआईटी", "type": "ORG"}, {"text": "जम्मू", "type": "LOC"}, {"text": "अखनूर", "type": "LOC"}, {"text": "शाहपुरकंडी", "type": "LOC"}, {"text": "सुंदरबनी", "type": "LOC"}, {"text": "आईआईएमसी", "type": "ORG"}]`
- **Pred**: `{"entities": [{"text": "मोदी", "type": "PER"}, {"text": "जम्मू", "type": "LOC"}, {"text": "एम्स", "type": "ORG"}, {"text": "आईआईएम", "type": "ORG"}, {"text": "आईआईटी", "type": "ORG"}, {"text": "जम्मू - अखनूर रोड", "type": "LOC"}, {"text": "शाहपुरकंडी रोड", "type": "LOC"}, {"text": "सुंदरबनी कॉलेज", "type": "ORG"}, {"text": "आईआईएमसी", "type": "ORG"}]}`

### 4. `test[50]` — Categories: `extra_entity_in_sentence` (FP=1, FN=0)
- **Sentence**: `मिथकों की कहानियों के अनुसार , ब्रह्मा ने एक विशाल यज्ञ के बाद कुरुक्षेत्र की भूमि से ब्रह्माण्ड का निर्माण किया ।`
- **Gold**: `[{"text": "ब्रह्मा", "type": "PER"}, {"text": "कुरुक्षेत्र", "type": "LOC"}]`
- **Pred**: `{"entities": [{"text": "ब्रह्मा", "type": "PER"}, {"text": "कुरुक्षेत्र", "type": "LOC"}, {"text": "ब्रह्माण्ड", "type": "LOC"}]}`

### 5. `test[53]` — Categories: `boundary_mismatch` (FP=1, FN=1)
- **Sentence**: `गांधी के साथ उनकी बहन और पूर्वी उत्तर प्रदेश की पार्टी प्रभारी प्रियंका वाड्रा गांधी मौजूद थीं .`
- **Gold**: `[{"text": "गांधी", "type": "PER"}, {"text": "उत्तर प्रदेश", "type": "LOC"}, {"text": "प्रियंका वाड्रा गांधी", "type": "PER"}]`
- **Pred**: `{"entities": [{"text": "गांधी", "type": "PER"}, {"text": "प्रदेश", "type": "LOC"}, {"text": "प्रियंका वाड्रा गांधी", "type": "PER"}]}`

### 6. `test[87]` — Categories: `extra_entity_in_sentence` (FP=1, FN=0)
- **Sentence**: `भगवान शिव का सबसे प्रिय महीना सावन होता है ।`
- **Gold**: `[{"text": "शिव", "type": "PER"}]`
- **Pred**: `{"entities": [{"text": "शिव", "type": "PER"}, {"text": "सावन", "type": "PER"}]}`

### 7. `test[91]` — Categories: `extra_entity_in_sentence` (FP=1, FN=0)
- **Sentence**: `बाल का विश्लेषण मानव एवं तुलनात्मक शारीरिक रचना के एक विशेषज्ञ प्रोफ़ेसर फ्रेडरिक वूड जोन्स ने की .`
- **Gold**: `[{"text": "फ्रेडरिक वूड जोन्स", "type": "PER"}]`
- **Pred**: `{"entities": [{"text": "बाल", "type": "PER"}, {"text": "फ्रेडरिक वूड जोन्स", "type": "PER"}]}`

### 8. `test[152]` — Categories: `extra_entity_in_sentence` (FP=1, FN=0)
- **Sentence**: `एक आधिकारिक बयान में बताया गया कि कार्यक्रम का शुभारंभ करने के बाद वह राष्ट्रीय खेल विश्वविद्यालय , एक हजार आंगनवाड़ी केंद्रों और शिक्षकों , डॉक्टरों और नर्सों के लिए 19 आवासीय परिसरों की आधारशिला रखेंगे ।`
- **Gold**: `[{"text": "राष्ट्रीय खेल विश्वविद्यालय", "type": "ORG"}]`
- **Pred**: `{"entities": [{"text": "राष्ट्रीय खेल विश्वविद्यालय", "type": "ORG"}, {"text": "आंगनवाड़ी", "type": "LOC"}]}`

### 9. `test[154]` — Categories: `boundary_mismatch, extra_entity_in_sentence, missed_entity_fn_valid_json` (FP=2, FN=2)
- **Sentence**: `एसपी देवरिया श्रीपति मिश्रा ने कहा , उनके खिलाफ प्राथमिकी दर्ज की गई है और उन्हें निलंबित कर दिया गया है ।`
- **Gold**: `[{"text": "देवरिया", "type": "LOC"}, {"text": "श्रीपति मिश्रा", "type": "PER"}]`
- **Pred**: `{"entities": [{"text": "एसपी", "type": "ORG"}, {"text": "देवरिया श्रीपति मिश्रा", "type": "PER"}]}`

### 10. `test[167]` — Categories: `extra_entity_in_sentence` (FP=1, FN=0)
- **Sentence**: `तरावड़ी , 17 अगस्त ( निस )`
- **Gold**: `[{"text": "तरावड़ी", "type": "LOC"}]`
- **Pred**: `{"entities": [{"text": "तरावड़ी", "type": "LOC"}, {"text": "निस", "type": "LOC"}]}`

### 11. `test[168]` — Categories: `extra_entity_in_sentence` (FP=1, FN=0)
- **Sentence**: `सीआईआई , फिक्की , एसोचैम , पीएचडीसीसीआई , एआईएफपीए , आईसीसी , एफआईएनईआर और डीआईसीसीआई जैसे प्रमुख उद्योग संघों के साथ आज हुई एक वीडियो कॉन्फ्रेंस में केंद्रीय मंत्री ने कहा कि टास्क फोर्स में खाद्य प्रसंस्करण मंत्रालय के सभी वरिष्ठ अधिकारी और इन्वेस्ट इंडिया के सदस्य शामिल हैं ।`
- **Gold**: `[{"text": "सीआईआई", "type": "ORG"}, {"text": "फिक्की", "type": "ORG"}, {"text": "एसोचैम", "type": "ORG"}, {"text": "पीएचडीसीसीआई", "type": "ORG"}, {"text": "एआईएफपीए", "type": "ORG"}, {"text": "आईसीसी", "type": "ORG"}, {"text": "एफआईएनईआर", "type": "ORG"}, {"text": "डीआईसीसीआई", "type": "ORG"}, {"text": "खाद्य प्रसंस्करण मंत्रालय", "type": "ORG"}, {"text": "इन्वेस्ट इंडिया", "type": "ORG"}]`
- **Pred**: `{"entities": [{"text": "सीआईआई", "type": "ORG"}, {"text": "फिक्की", "type": "ORG"}, {"text": "एसोचैम", "type": "ORG"}, {"text": "पीएचडीसीसीआई", "type": "ORG"}, {"text": "एआईएफपीए", "type": "ORG"}, {"text": "आईसीसी", "type": "ORG"}, {"text": "एफआईएनईआर", "type": "ORG"}, {"text": "डीआईसीसीआई", "type": "ORG"}, {"text": "टास्क फोर्स", "type": "ORG"}, {"text": "खाद्य प्रसंस्करण मंत्रालय", "type": "ORG"}, {"text": "इन्वेस्ट इंडिया", "type": "ORG"}]}`

### 12. `test[184]` — Categories: `boundary_mismatch` (FP=1, FN=1)
- **Sentence**: `एनडीआरएफ और एसडीआरएफ के दलों को राहत एवं बचाव अभियानों के लिए श्रीकाकुलम और पड़ोसी विजयनगरम जिलों में तैनात किया गया है ।`
- **Gold**: `[{"text": "एनडीआरएफ", "type": "ORG"}, {"text": "एसडीआरएफ", "type": "ORG"}, {"text": "श्रीकाकुलम", "type": "LOC"}, {"text": "विजयनगरम", "type": "LOC"}]`
- **Pred**: `{"entities": [{"text": "एनडीआरएफ", "type": "ORG"}, {"text": "एसडीआरएफ", "type": "ORG"}, {"text": "श्रीकाकुलम", "type": "LOC"}, {"text": "पड़ोसी विजयनगरम", "type": "LOC"}]}`

### 13. `test[193]` — Categories: `extra_entity_in_sentence` (FP=2, FN=0)
- **Sentence**: `साथ ही विश्व तीरंदाजी यह भी फैसला करेगी कि इनडोर तीरंदाजी विश्व सीरीज में कोई व्यक्तिगत एथलीट भाग ले सकता है या नहीं ।`
- **Gold**: `[]`
- **Pred**: `{"entities": [{"text": "इनडोर", "type": "PER"}, {"text": "विश्व सीरीज", "type": "ORG"}]}`

### 14. `test[194]` — Categories: `missed_entity_fn_valid_json` (FP=0, FN=1)
- **Sentence**: `न्यूज़ एजेंसी एएनआई के मुताबिक़ , येचुरी ने कहा कि संघ की विचारधारा एक राष्ट्र , एक भाषा और एक संस्कृति की है , जिसे स्वीकार नहीं किया जा सकता ।`
- **Gold**: `[{"text": "एएनआई", "type": "ORG"}, {"text": "येचुरी", "type": "PER"}, {"text": "संघ", "type": "ORG"}]`
- **Pred**: `{"entities": [{"text": "एएनआई", "type": "ORG"}, {"text": "येचुरी", "type": "PER"}]}`

### 15. `test[202]` — Categories: `extra_entity_in_sentence` (FP=1, FN=0)
- **Sentence**: `गोरी तेरे प्यार में`
- **Gold**: `[]`
- **Pred**: `{"entities": [{"text": "गोरी", "type": "PER"}]}`

### 16. `test[208]` — Categories: `boundary_mismatch` (FP=1, FN=1)
- **Sentence**: `बॉलिवुड ऐक्टर शिल्पा शेट्टी अपने हज़्बंड राज कुंद्रा के साथ`
- **Gold**: `[{"text": "शिल्पा शेट्टी", "type": "PER"}, {"text": "राज कुंद्रा", "type": "PER"}]`
- **Pred**: `{"entities": [{"text": "शिल्पा शेट्टी", "type": "PER"}, {"text": "हज़्बंड राज कुंद्रा", "type": "PER"}]}`

### 17. `test[211]` — Categories: `boundary_and_type_mismatch, extra_entity_in_sentence` (FP=2, FN=1)
- **Sentence**: `दिल्ली विधानसभा चुनाव में 164 उम्मीदवार करोड़पति`
- **Gold**: `[{"text": "दिल्ली विधानसभा", "type": "ORG"}]`
- **Pred**: `{"entities": [{"text": "दिल्ली", "type": "LOC"}, {"text": "करोड़पति", "type": "PER"}]}`

### 18. `test[229]` — Categories: `boundary_mismatch` (FP=1, FN=1)
- **Sentence**: `भारतीय मूल के श्रीकांत दातार हार्वर्ड बिजनेस स्कूल के डीन बनाए गए`
- **Gold**: `[{"text": "श्रीकांत दातार", "type": "PER"}, {"text": "हार्वर्ड बिजनेस स्कूल", "type": "ORG"}]`
- **Pred**: `{"entities": [{"text": "श्रीकांत", "type": "PER"}, {"text": "हार्वर्ड बिजनेस स्कूल", "type": "ORG"}]}`

### 19. `test[250]` — Categories: `extra_entity_in_sentence` (FP=2, FN=0)
- **Sentence**: `घटना की सूचना मिलते ही स्थानीय पुलिस और जिला प्रशासन की टीम मौके पर पहुंच गई ।`
- **Gold**: `[]`
- **Pred**: `{"entities": [{"text": "स्थानीय", "type": "ORG"}, {"text": "जिला प्रशासन", "type": "ORG"}]}`

### 20. `test[277]` — Categories: `boundary_mismatch` (FP=1, FN=1)
- **Sentence**: `डुप्री संयुक्त राज्य अमेरिका के दक्षिण डकोटा राज्य की ज़ीबैक काउण्टी की काउण्टी सीट है ।`
- **Gold**: `[{"text": "डुप्री", "type": "LOC"}, {"text": "संयुक्त राज्य अमेरिका", "type": "LOC"}, {"text": "दक्षिण डकोटा", "type": "LOC"}, {"text": "ज़ीबैक", "type": "LOC"}]`
- **Pred**: `{"entities": [{"text": "डुप्री", "type": "LOC"}, {"text": "अमेरिका", "type": "LOC"}, {"text": "दक्षिण डकोटा", "type": "LOC"}, {"text": "ज़ीबैक", "type": "LOC"}]}`

### 21. `test[307]` — Categories: `extra_entity_in_sentence, missed_entity_fn_valid_json` (FP=1, FN=1)
- **Sentence**: `आइपीएल की गवर्निंग काउंसिल में जनरल बॉडी के 2 ( दो ) प्रतिनिधियों का चुनाव ।`
- **Gold**: `[{"text": "आइपीएल", "type": "ORG"}, {"text": "गवर्निंग काउंसिल", "type": "ORG"}]`
- **Pred**: `{"entities": [{"text": "आइपीएल", "type": "ORG"}, {"text": "बॉडी", "type": "PER"}]}`

### 22. `test[313]` — Categories: `boundary_mismatch, missed_entity_fn_valid_json` (FP=2, FN=2)
- **Sentence**: `राजग के तीनों दल - भाजपा , जद ( यू ) और लोजपा चुनाव में उतरी हैं ।`
- **Gold**: `[{"text": "राजग", "type": "ORG"}, {"text": "भाजपा", "type": "ORG"}, {"text": "जद ( यू )", "type": "ORG"}, {"text": "लोजपा", "type": "ORG"}]`
- **Pred**: `{"entities": [{"text": "भाजपा", "type": "ORG"}, {"text": "जद", "type": "ORG"}, {"text": "यू", "type": "ORG"}, {"text": "लोजपा", "type": "ORG"}]}`

### 23. `test[319]` — Categories: `extra_entity_in_sentence` (FP=1, FN=0)
- **Sentence**: `अंबाला , 25 दिसंबर ( निस )`
- **Gold**: `[{"text": "अंबाला", "type": "LOC"}]`
- **Pred**: `{"entities": [{"text": "अंबाला", "type": "LOC"}, {"text": "निस", "type": "LOC"}]}`

### 24. `test[321]` — Categories: `entity_type_confusion` (FP=1, FN=1)
- **Sentence**: `तेलंगानाः असदुद्दीन ओवैसी और चार अन्य को 2005 मुतंगी मस्जिद विध्वंस मामले में कोर्ट ने किया बरी ।`
- **Gold**: `[{"text": "तेलंगानाः", "type": "LOC"}, {"text": "असदुद्दीन ओवैसी", "type": "PER"}, {"text": "मुतंगी मस्जिद", "type": "ORG"}]`
- **Pred**: `{"entities": [{"text": "तेलंगानाः", "type": "LOC"}, {"text": "असदुद्दीन ओवैसी", "type": "PER"}, {"text": "मुतंगी मस्जिद", "type": "LOC"}]}`

### 25. `test[335]` — Categories: `extra_entity_in_sentence` (FP=1, FN=0)
- **Sentence**: `मूसा ने यह ऑडियो क्लिप वॉट्सएप ग्रुप और टेलिग्राम पर शेयर की है ।`
- **Gold**: `[{"text": "मूसा", "type": "PER"}, {"text": "टेलिग्राम", "type": "ORG"}]`
- **Pred**: `{"entities": [{"text": "मूसा", "type": "PER"}, {"text": "वॉट्सएप ग्रुप", "type": "ORG"}, {"text": "टेलिग्राम", "type": "ORG"}]}`

### 26. `test[376]` — Categories: `entity_type_confusion, extra_entity_in_sentence` (FP=2, FN=1)
- **Sentence**: `अम्बाला शहर , 7 मई ( हप्र )`
- **Gold**: `[{"text": "अम्बाला", "type": "ORG"}]`
- **Pred**: `{"entities": [{"text": "अम्बाला", "type": "LOC"}, {"text": "हप्र", "type": "LOC"}]}`

### 27. `test[386]` — Categories: `boundary_mismatch` (FP=1, FN=1)
- **Sentence**: `और तुमने उसे बताया कि मम्मा बैंग्टा मर गयी थी ? हाँ , आप बेशक .`
- **Gold**: `[{"text": "मम्मा बैंग्टा", "type": "PER"}]`
- **Pred**: `{"entities": [{"text": "बैंग्टा", "type": "PER"}]}`

### 28. `test[410]` — Categories: `extra_entity_in_sentence` (FP=2, FN=0)
- **Sentence**: `जब हिंदू धर्म आया , हम हिंदू राष्ट्र बने .`
- **Gold**: `[]`
- **Pred**: `{"entities": [{"text": "हिंदू", "type": "LOC"}, {"text": "हिंदू", "type": "LOC"}]}`

### 29. `test[426]` — Categories: `boundary_mismatch` (FP=1, FN=1)
- **Sentence**: `प्रधानमंत्री ने कहा , " श्री मदन लाल खुराना जी के निधन से वे दुखी हैं ।`
- **Gold**: `[{"text": "मदन लाल खुराना जी", "type": "PER"}]`
- **Pred**: `{"entities": [{"text": "श्री मदन लाल खुराना", "type": "PER"}]}`

### 30. `test[435]` — Categories: `extra_entity_in_sentence` (FP=2, FN=0)
- **Sentence**: `मणिकर्णिकाः द क्वीन ऑफ झांसी`
- **Gold**: `[]`
- **Pred**: `{"entities": [{"text": "मणिकर्णिकाः", "type": "LOC"}, {"text": "द क्वीन ऑफ झांसी", "type": "LOC"}]}`

### 31. `test[440]` — Categories: `boundary_mismatch` (FP=1, FN=1)
- **Sentence**: `आयरलैंड टीम के विकेटकीपर बल्लेबाज नियाल ओ ' ब्रायन ने अंतर्राष्ट्रीय क्रिकेट से संन्यास का ऐलान कर दिया है ।`
- **Gold**: `[{"text": "आयरलैंड", "type": "LOC"}, {"text": "नियाल ओ ' ब्रायन", "type": "PER"}]`
- **Pred**: `{"entities": [{"text": "आयरलैंड", "type": "LOC"}, {"text": "ब्रायन", "type": "PER"}]}`

### 32. `test[442]` — Categories: `boundary_mismatch, missed_entity_fn_valid_json` (FP=1, FN=2)
- **Sentence**: `नियाल ओ ' ब्रायन आयरलैंड टीम के सबसे सफल विकेटकीपर रहे हैं , उन्होंने विकेट के पीछे 241 शिकार किए ।`
- **Gold**: `[{"text": "नियाल ओ ' ब्रायन", "type": "PER"}, {"text": "आयरलैंड", "type": "LOC"}]`
- **Pred**: `{"entities": [{"text": "ब्रायन आयरलैंड", "type": "PER"}]}`

### 33. `test[446]` — Categories: `boundary_mismatch` (FP=1, FN=1)
- **Sentence**: `बलदेव और सूबेदार मेजर ब्रह्मू ने कहा कि सीताराम भारद्वाज हमारे पड़ोसी हैं ।`
- **Gold**: `[{"text": "बलदेव", "type": "PER"}, {"text": "ब्रह्मू", "type": "PER"}, {"text": "सीताराम भारद्वाज", "type": "PER"}]`
- **Pred**: `{"entities": [{"text": "बलदेव", "type": "PER"}, {"text": "सूबेदार मेजर ब्रह्मू", "type": "PER"}, {"text": "सीताराम भारद्वाज", "type": "PER"}]}`

### 34. `test[452]` — Categories: `extra_entity_in_sentence` (FP=1, FN=0)
- **Sentence**: `कन्वेनर , नेशनल आरटीआई फोरम`
- **Gold**: `[{"text": "नेशनल आरटीआई फोरम", "type": "ORG"}]`
- **Pred**: `{"entities": [{"text": "कन्वेनर", "type": "ORG"}, {"text": "नेशनल आरटीआई फोरम", "type": "ORG"}]}`

### 35. `test[458]` — Categories: `extra_entity_in_sentence` (FP=4, FN=0)
- **Sentence**: `लगातार कॉलेज कला कला और विज्ञान ( बीए बीएससी बीकॉम ) परीक्षा महीने बीबीओयू समय तालिका 201 9 मार्च / अप्रैल में आयोजित करता है ।`
- **Gold**: `[]`
- **Pred**: `{"entities": [{"text": "कॉलेज कला", "type": "ORG"}, {"text": "विज्ञान", "type": "ORG"}, {"text": "बीए बीएससी बीकॉम", "type": "ORG"}, {"text": "बीबीओयू", "type": "ORG"}]}`

### 36. `test[473]` — Categories: `extra_entity_in_sentence` (FP=1, FN=0)
- **Sentence**: `मगर इस फोटो में सिर्फ चेहरा ट्रंप का है और धड़ हॉलीवुड के मशहूर एक्टर सिलवेस्ट स्टैलॉन का है ।`
- **Gold**: `[{"text": "ट्रंप", "type": "PER"}, {"text": "सिलवेस्ट स्टैलॉन", "type": "PER"}]`
- **Pred**: `{"entities": [{"text": "ट्रंप", "type": "PER"}, {"text": "धड़ हॉलीवुड", "type": "LOC"}, {"text": "सिलवेस्ट स्टैलॉन", "type": "PER"}]}`

### 37. `test[504]` — Categories: `boundary_mismatch, missed_entity_fn_valid_json` (FP=1, FN=2)
- **Sentence**: `बायर्न म्यूनिख में इस सीजन लोन पर शामिल हुए ब्राजील के खिलाड़ी फिलिप कोटिन्हो को कहना है कि वह जर्मन क्लब में लंबे समय तक रहकर कई ट्रॉफी जीतना चाहते हैं ।`
- **Gold**: `[{"text": "बायर्न म्यूनिख", "type": "ORG"}, {"text": "ब्राजील", "type": "LOC"}, {"text": "फिलिप कोटिन्हो", "type": "PER"}]`
- **Pred**: `{"entities": [{"text": "बायर्न", "type": "ORG"}, {"text": "फिलिप कोटिन्हो", "type": "PER"}]}`

### 38. `test[508]` — Categories: `extra_entity_in_sentence` (FP=1, FN=0)
- **Sentence**: `Home > खेल > अन्य खेल > चैंपियंस लीगः फाइनल . . . चैंपियंस लीगः फाइनल मुकाबले में बंद रहेगी कार्डिफ स्टेडियम की छत`
- **Gold**: `[{"text": "कार्डिफ स्टेडियम", "type": "LOC"}]`
- **Pred**: `{"entities": [{"text": "बंद", "type": "LOC"}, {"text": "कार्डिफ स्टेडियम", "type": "LOC"}]}`

### 39. `test[511]` — Categories: `boundary_mismatch` (FP=1, FN=1)
- **Sentence**: `फिलहाल संभावना है कि परीक्षा नियामक प्राधिकारी कार्यालय की ओर से इस बाबत कोई आदेश जारी किया जाएगा और अभ्यार्थियों को राहत दी जाएगी ।`
- **Gold**: `[{"text": "परीक्षा नियामक प्राधिकारी कार्यालय", "type": "ORG"}]`
- **Pred**: `{"entities": [{"text": "प्राधिकारी", "type": "ORG"}]}`

### 40. `test[517]` — Categories: `extra_entity_in_sentence` (FP=2, FN=0)
- **Sentence**: `ऐ जज़बा - ए - दिल गर मैं चाहूं हर चीज़ मुकाबिल आ जाए ।`
- **Gold**: `[]`
- **Pred**: `{"entities": [{"text": "जज़बा", "type": "PER"}, {"text": "ए", "type": "PER"}]}`

### 41. `test[522]` — Categories: `extra_entity_in_sentence` (FP=1, FN=0)
- **Sentence**: `स्वच्छ भारत मिशन को लेकर प्रधानमंत्री नरेन्द्र मोदी की सराहना करते हुए उन्होंने कहा कि टाटा ट्रस्ट इस कार्यक्रम पर सरकार के साथ काम करने के लिए प्रतिबद्ध है ।`
- **Gold**: `[{"text": "नरेन्द्र मोदी", "type": "PER"}, {"text": "टाटा ट्रस्ट", "type": "ORG"}]`
- **Pred**: `{"entities": [{"text": "भारत मिशन", "type": "ORG"}, {"text": "नरेन्द्र मोदी", "type": "PER"}, {"text": "टाटा ट्रस्ट", "type": "ORG"}]}`

### 42. `test[536]` — Categories: `boundary_mismatch` (FP=2, FN=1)
- **Sentence**: `उन्होंने भारतीय जनता पार्टी ( भाजपा ) का नाम लिए बिना कहा ,`
- **Gold**: `[{"text": "भारतीय जनता पार्टी ( भाजपा )", "type": "ORG"}]`
- **Pred**: `{"entities": [{"text": "भारतीय जनता पार्टी", "type": "ORG"}, {"text": "भाजपा", "type": "ORG"}]}`

### 43. `test[545]` — Categories: `entity_type_confusion` (FP=1, FN=1)
- **Sentence**: `इसी आलोक में राष्ट्रीय स्वयंसेवक संघ द्वारा रविवार को मधेपुरा में भी शस्त्र पूजन एवं पथ संचालन का आयोजन किया गया , जिसका समापन वेद व्यास कॉलेज मधेपुरा में हुआ .`
- **Gold**: `[{"text": "राष्ट्रीय स्वयंसेवक संघ", "type": "ORG"}, {"text": "मधेपुरा", "type": "LOC"}, {"text": "वेद व्यास कॉलेज मधेपुरा", "type": "LOC"}]`
- **Pred**: `{"entities": [{"text": "राष्ट्रीय स्वयंसेवक संघ", "type": "ORG"}, {"text": "मधेपुरा", "type": "LOC"}, {"text": "वेद व्यास कॉलेज मधेपुरा", "type": "ORG"}]}`

### 44. `test[601]` — Categories: `extra_entity_in_sentence` (FP=1, FN=0)
- **Sentence**: `लेकिन दिल्ली की टेलीवन कंज्यूमर प्राइवेट लिमिटेड के नाम की एक टेलीमार्केटिंग कंपनी ने उसके प्रोडक्ट को दिव्या जीवन किट का नाम देकर सोशल मीडिया पर अपनी कंपनी की ओर से एड डाल दी थी , जिसके बाद पुलिस ने उसके खिलाफ मामला दर्ज कर लिया ।`
- **Gold**: `[{"text": "दिल्ली", "type": "LOC"}, {"text": "टेलीवन कंज्यूमर प्राइवेट लिमिटेड", "type": "ORG"}]`
- **Pred**: `{"entities": [{"text": "दिल्ली", "type": "LOC"}, {"text": "टेलीवन कंज्यूमर प्राइवेट लिमिटेड", "type": "ORG"}, {"text": "दिव्या जीवन किट", "type": "ORG"}]}`

### 45. `test[610]` — Categories: `boundary_mismatch` (FP=1, FN=1)
- **Sentence**: `स्वामी अग्निवेश के साथ हुई घटना पर अभी तक भाजपा या भाजपा के किसी भी नेता ने खेद नही जताया है ।`
- **Gold**: `[{"text": "अग्निवेश", "type": "PER"}, {"text": "भाजपा", "type": "ORG"}, {"text": "भाजपा", "type": "ORG"}]`
- **Pred**: `{"entities": [{"text": "स्वामी अग्निवेश", "type": "PER"}, {"text": "भाजपा", "type": "ORG"}, {"text": "भाजपा", "type": "ORG"}]}`

### 46. `test[614]` — Categories: `boundary_mismatch, missed_entity_fn_valid_json` (FP=1, FN=2)
- **Sentence**: `विदेशमंत्री मुहम्मद जवाद ज़रीफ़ ने आसियान संघ से ईरान का जुड़ना , दुनिया की पाचवीं अर्थव्यवस्था के साथ ईरान के संबंधों में विस्तार के लिए महत्वपूर्ण क़दम है , कहा कि ईरान इस समझौते पर हस्ताक्षर करके आधारिक रूप से इसमें शामिल हो गया है ।`
- **Gold**: `[{"text": "मुहम्मद जवाद ज़रीफ़", "type": "PER"}, {"text": "आसियान", "type": "ORG"}, {"text": "ईरान", "type": "LOC"}, {"text": "ईरान", "type": "LOC"}, {"text": "ईरान", "type": "LOC"}]`
- **Pred**: `{"entities": [{"text": "मुहम्मद जवाद ज़रीफ़", "type": "PER"}, {"text": "आसियान संघ", "type": "ORG"}, {"text": "ईरान", "type": "LOC"}, {"text": "ईरान", "type": "LOC"}]}`

### 47. `test[627]` — Categories: `extra_entity_in_sentence` (FP=1, FN=0)
- **Sentence**: `फिल्मकार संजय लीला भंसाली ने अपनी आगामी फिल्म पद्मावती के सेट पर सुरक्षा बढा दी है , ताकि दीपिका पादुकोण और . . . पढ़ें`
- **Gold**: `[{"text": "संजय लीला भंसाली", "type": "PER"}, {"text": "दीपिका पादुकोण", "type": "PER"}]`
- **Pred**: `{"entities": [{"text": "संजय लीला भंसाली", "type": "PER"}, {"text": "पद्मावती", "type": "PER"}, {"text": "दीपिका पादुकोण", "type": "PER"}]}`

### 48. `test[634]` — Categories: `extra_entity_in_sentence` (FP=2, FN=0)
- **Sentence**: `सरयूतट पर लेजर शो के जरिए उभरे राम के प्रसंग`
- **Gold**: `[{"text": "उभरे राम", "type": "PER"}]`
- **Pred**: `{"entities": [{"text": "सरयूतट", "type": "LOC"}, {"text": "लेजर शो", "type": "PER"}, {"text": "उभरे राम", "type": "PER"}]}`

### 49. `test[638]` — Categories: `missed_entity_fn_valid_json` (FP=0, FN=1)
- **Sentence**: `एक अमेरिकी महिला ने पुर्तगाल के स्टार फुटबॉलर क्रिस्टियानो रोनाल्डो पर रेप का आरोप लगाया है .`
- **Gold**: `[{"text": "पुर्तगाल", "type": "LOC"}, {"text": "क्रिस्टियानो रोनाल्डो", "type": "PER"}]`
- **Pred**: `{"entities": [{"text": "क्रिस्टियानो रोनाल्डो", "type": "PER"}]}`

### 50. `test[642]` — Categories: `boundary_mismatch` (FP=2, FN=1)
- **Sentence**: `धोलेड़ा क्रेशर जोन में कंपनी ने अरावली के वन क्षेत्र में हजारों पौधों पर खनन का मलबा डाल दिया , जिससे वे नष्ट हो गए ।`
- **Gold**: `[{"text": "धोलेड़ा क्रेशर जोन", "type": "LOC"}, {"text": "अरावली", "type": "LOC"}]`
- **Pred**: `{"entities": [{"text": "धोलेड़ा", "type": "LOC"}, {"text": "क्रेशर जोन", "type": "LOC"}, {"text": "अरावली", "type": "LOC"}]}`

### 51. `test[650]` — Categories: `extra_entity_in_sentence` (FP=2, FN=0)
- **Sentence**: `वि किशन ने साल 1992 में पीताम्बर फिल्म से बॉलीवुड में डेब्यू किया था , जोकि एक बी ग्रेड फिल्म थी ।`
- **Gold**: `[{"text": "वि किशन", "type": "PER"}]`
- **Pred**: `{"entities": [{"text": "वि किशन", "type": "PER"}, {"text": "पीताम्बर", "type": "LOC"}, {"text": "बॉलीवुड", "type": "LOC"}]}`

### 52. `test[666]` — Categories: `extra_entity_in_sentence` (FP=1, FN=0)
- **Sentence**: `4981 ) श्रीमती शीला त्यागी : क्या लोक स्वास्थ्य परिवार कल्याण मंत्री महोदय यह बताने की कृपा करेंगे कि ( क ) क्या सर्वोदय विन्ध्य विकास समिति द्वारा रीवा जिले में आशा प्रशिक्षण का कार्य किया जा रहा है ?`
- **Gold**: `[{"text": "शीला त्यागी", "type": "PER"}, {"text": "सर्वोदय विन्ध्य विकास समिति", "type": "ORG"}, {"text": "रीवा", "type": "LOC"}]`
- **Pred**: `{"entities": [{"text": "शीला त्यागी", "type": "PER"}, {"text": "सर्वोदय विन्ध्य विकास समिति", "type": "ORG"}, {"text": "रीवा", "type": "LOC"}, {"text": "आशा प्रशिक्षण", "type": "ORG"}]}`

### 53. `test[668]` — Categories: `extra_entity_in_sentence` (FP=4, FN=0)
- **Sentence**: `यह भी पढ़ेंः धनतेरस , यम दीप , दिवाली , गोवर्द्धन पूजा और भैयादूज का शुभ मुहूर्त , जानिए यहां`
- **Gold**: `[]`
- **Pred**: `{"entities": [{"text": "धनतेरस", "type": "PER"}, {"text": "दिवाली", "type": "PER"}, {"text": "गोवर्द्धन पूजा", "type": "PER"}, {"text": "भैयादूज", "type": "PER"}]}`

### 54. `test[670]` — Categories: `extra_entity_in_sentence` (FP=2, FN=0)
- **Sentence**: `# वास्तु शास्त्र के मुताबिक़ ईशान कोण , नैऋत्य कोण और उत्तर दिशा को आर्थिक सम्पन्नता का प्रतीक माना गया है और ऐसा माना गया है ।`
- **Gold**: `[]`
- **Pred**: `{"entities": [{"text": "ईशान कोण", "type": "PER"}, {"text": "नैऋत्य कोण", "type": "PER"}]}`

### 55. `test[730]` — Categories: `extra_entity_in_sentence` (FP=2, FN=0)
- **Sentence**: `पार्थी ने उस पर विश्वास करके जूस की दुकान के पास जो एटीएम था उससे पंन्द्रह हजार रुपये नगद निकाल कर आकाश सिंह चंदेल को दे दिया .`
- **Gold**: `[{"text": "आकाश सिंह चंदेल", "type": "PER"}]`
- **Pred**: `{"entities": [{"text": "पार्थी", "type": "PER"}, {"text": "जूस", "type": "PER"}, {"text": "आकाश सिंह चंदेल", "type": "PER"}]}`

### 56. `test[733]` — Categories: `extra_entity_in_sentence, missed_entity_fn_valid_json` (FP=1, FN=1)
- **Sentence**: `कुल्लू — कुल्लू भ्रष्टाचार मामले को लेकर विजिलेंस की एसआईयू टीम गुरुवार को प्रदेश उच्च न्यायालय में अपनी रिपोर्ट पेश करेगी ।`
- **Gold**: `[{"text": "विजिलेंस", "type": "ORG"}, {"text": "एसआईयू", "type": "ORG"}, {"text": "प्रदेश उच्च न्यायालय", "type": "ORG"}]`
- **Pred**: `{"entities": [{"text": "कुल्लू", "type": "PER"}, {"text": "एसआईयू", "type": "ORG"}, {"text": "प्रदेश उच्च न्यायालय", "type": "ORG"}]}`

### 57. `test[779]` — Categories: `entity_type_confusion, extra_entity_in_sentence, missed_entity_fn_valid_json` (FP=2, FN=2)
- **Sentence**: `रजबी रोड के अकबर मैरिज हाल के मालिक मो .`
- **Gold**: `[{"text": "रोड", "type": "LOC"}, {"text": "अकबर मैरिज", "type": "LOC"}]`
- **Pred**: `{"entities": [{"text": "अकबर मैरिज", "type": "PER"}, {"text": "मो", "type": "PER"}]}`

### 58. `test[785]` — Categories: `extra_entity_in_sentence, missed_entity_fn_valid_json` (FP=1, FN=1)
- **Sentence**: `तहसील कर्नलगंज में आयोजित जिला स्तरीय तहसील दिवस में बिना बस्ते के आना सरैंया नान्हू के लेखपाल देवी .`
- **Gold**: `[{"text": "कर्नलगंज", "type": "LOC"}, {"text": "सरैंया नान्हू", "type": "PER"}]`
- **Pred**: `{"entities": [{"text": "कर्नलगंज", "type": "LOC"}, {"text": "देवी", "type": "PER"}]}`

### 59. `test[792]` — Categories: `extra_entity_in_sentence` (FP=2, FN=0)
- **Sentence**: `उन्मुक्त अनासक्त और प्रशांत भाव से प्रणय - श्रृंगार को संवारने में नागार्जुन निराला की ही तरह उदात्त है ।`
- **Gold**: `[{"text": "नागार्जुन निराला", "type": "PER"}]`
- **Pred**: `{"entities": [{"text": "प्रणय", "type": "PER"}, {"text": "श्रृंगार", "type": "PER"}, {"text": "नागार्जुन निराला", "type": "PER"}]}`

### 60. `test[796]` — Categories: `boundary_mismatch, extra_entity_in_sentence` (FP=2, FN=1)
- **Sentence**: `कोई भी उससे बात करना पसंद नहीं करता था पर रिंकू सियार बेशर्म बनकर उनके घर पहुंच जाता और उन्हें अपनी मीठी लच्छेदार बातों में फ़ंसाकर ठग लेता .`
- **Gold**: `[{"text": "रिंकू सियार", "type": "PER"}]`
- **Pred**: `{"entities": [{"text": "रिंकू", "type": "PER"}, {"text": "बेशर्म", "type": "PER"}]}`

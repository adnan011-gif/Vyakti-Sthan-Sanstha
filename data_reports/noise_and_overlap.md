# Step 2: Label Noise & Split Overlap Audit (`ai4bharat/naamapadam`, config `hi`)

Generated reproducibly by `src/analyze_noise_overlap.py`. All label-noise findings and examples below come strictly from `train` and `validation` (never `test`).

## 1. Tag Mapping & Orphan `I-` Convention

- **ClassLabel mapping**: All tag IDs are mapped exclusively via `ClassLabel.names` (`['O', 'B-PER', 'I-PER', 'B-ORG', 'I-ORG', 'B-LOC', 'I-LOC']`) with a full round-trip assertion against raw JSON string tags across all splits.
- **Orphan `I-` convention**: Any `I-<TYPE>` tag not immediately preceded by `B-<TYPE>` or `I-<TYPE>` (sentence start, after `O`, or after a different entity type) is treated as **`B-<TYPE>` (entity start)**. Applied identically across `train`, `validation`, and `test`.
- **Rows affected by orphan `I-` convention**: **`3,825`** `train` rows (0.388%, 5,513 tags) and **`56`** `validation` rows (0.416%, 74 tags).
- **Test split integrity check**: All **`867`** test rows preserved in exact order (including the 3 empty rows at indices `[156, 272, 331]`).

## 2. Label Error Summary (`train` & `validation` Only)

| Error Kind | Train Rows (% of 985,787) | Validation Rows (% of 13,460) |
|---|---:|---:|
| Orphan `I-` tags (`O`/`other -> I-X`) | 3,825 (0.388%) | 56 (0.416%) |
| Over-extended spans (`>= 8` tokens) | 17,520 (1.777%) | 259 (1.924%) |
| Punctuation-only entities | 515 (0.052%) | 6 (0.045%) |
| Punctuation on entity span edges | 8,881 (0.901%) | 126 (0.936%) |
| Adjacent same-type `B-X B-X` splits | 17,560 (1.781%) | 251 (1.865%) |
| Hindi closed-class function word as entity | 4,929 (0.500%) | 68 (0.505%) |
| Numeric/date-only entity span | 224 (0.023%) | 4 (0.030%) |
| Broken Devanagari matra / zero-width char near entity | 319 (0.032%) | 4 (0.030%) |
| High-confidence proper-noun type confusion (probe set) | 2,158 (0.219%) | 30 (0.223%) |
| All-`O` rows containing unambiguous proper noun (probe FN) | 983 (0.100%) | 18 (0.134%) |

### High-Confidence Proper Noun Probe (`train`)

| Token (Expected) | O (Missed) | B-PER / I-PER | B-ORG / I-ORG | B-LOC / I-LOC |
|---|---:|---:|---:|---:|
| `भारत` (`LOC`) | 15,407 | 459 / 373 | 7,915 / 2,222 | 75,908 / 1,172 |
| `दिल्ली` (`LOC`) | 2,387 | 144 / 58 | 5,185 / 944 | 16,507 / 7,976 |
| `पाकिस्तान` (`LOC`) | 1,985 | 94 / 47 | 1,424 / 340 | 13,956 / 153 |
| `मोदी` (`PER`) | 1,946 | 12,422 / 17,986 | 225 / 138 | 65 / 34 |
| `कांग्रेस` (`ORG`) | 1,783 | 161 / 166 | 20,213 / 2,977 | 20 / 10 |
| `भाजपा` (`ORG`) | 971 | 148 / 58 | 15,976 / 458 | 12 / 16 |

## 3. Real Examples per Label-Error Kind (`train`)

### 3.1 Orphan `I-` Tags (Treated as Entity Start)

**Example 1** (`train[49]` — 2 orphan I-* tag(s) treated as entity start):
- `tokens`: `['इस्लामिक', 'स्टेट', 'और', 'अलकायदा', 'ने', 'बांग्लादेश', 'में', 'कुछ', 'हमलों', 'की', 'जिम्मेदारी', 'ली', 'है', ',', 'हालांकि', 'सरकार', 'बांग्लादेश', 'में', 'उनकी', 'मौजूदगी', 'से', 'इंकार', 'करती', 'रही', 'है', '।']`
- `tags`: `['B-ORG', 'O', 'O', 'B-ORG', 'I-ORG', 'B-LOC', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'B-LOC', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'O', 'O', 'O']`
- `extracted_entities`: `[{"text": "इस्लामिक", "type": "ORG"}, {"text": "अलकायदा ने", "type": "ORG"}, {"text": "बांग्लादेश", "type": "LOC"}, {"text": "में कुछ हमलों की जिम्मेदारी ली है , हालांकि सरकार", "type": "ORG"}, {"text": "बांग्लादेश", "type": "LOC"}, {"text": "में उनकी मौजूदगी से इंकार करती", "type": "ORG"}]`

**Example 2** (`train[334]` — 1 orphan I-* tag(s) treated as entity start):
- `tokens`: `['पीएम', 'अहमदाबाद', 'स्थित', 'जायडस', 'बॉयोटेक', 'पार्क', ',', 'पुणे', 'स्थित', 'सीरम', 'इंस्टीट्यूट', 'और', 'हैदराबाद', 'स्थित', 'भारत', 'बॉयोटेक', 'गए', '.']`
- `tags`: `['O', 'B-LOC', 'O', 'B-LOC', 'I-LOC', 'I-LOC', 'O', 'B-LOC', 'O', 'B-ORG', 'I-ORG', 'I-ORG', 'B-LOC', 'I-ORG', 'I-ORG', 'O', 'O', 'O']`
- `extracted_entities`: `[{"text": "अहमदाबाद", "type": "LOC"}, {"text": "जायडस बॉयोटेक पार्क", "type": "LOC"}, {"text": "पुणे", "type": "LOC"}, {"text": "सीरम इंस्टीट्यूट और", "type": "ORG"}, {"text": "हैदराबाद", "type": "LOC"}, {"text": "स्थित भारत", "type": "ORG"}]`

**Example 3** (`train[535]` — 1 orphan I-* tag(s) treated as entity start):
- `tokens`: `['इस', 'बीच', 'जम्मू', 'कश्मीर', 'की', 'मुख्यमंत्री', 'महबूबा', 'मुफ्ती', 'ने', 'इस', 'हत्याकांड', 'की', 'निंदा', 'की', 'है', '।']`
- `tags`: `['O', 'O', 'B-LOC', 'I-LOC', 'I-LOC', 'I-LOC', 'B-PER', 'I-PER', 'I-LOC', 'I-LOC', 'I-LOC', 'I-LOC', 'I-LOC', 'I-LOC', 'O', 'O']`
- `extracted_entities`: `[{"text": "जम्मू कश्मीर की मुख्यमंत्री", "type": "LOC"}, {"text": "महबूबा मुफ्ती", "type": "PER"}, {"text": "ने इस हत्याकांड की निंदा की", "type": "LOC"}]`

**Example 4** (`train[563]` — 1 orphan I-* tag(s) treated as entity start):
- `tokens`: `['एमओए', 'ई', '-', 'गवर्नेन्स', 'सर्विसेज', 'इंडिया', 'लिमिटेड', 'के', 'साथ', 'परियोजना', 'ई', '-', 'गवर्नेन्स', 'सर्विसेज', 'इंडिया', 'लिमिटेड', ',', 'संचार', 'और', 'आईटी', 'मंत्रालय', 'से', 'एक', 'प्रस्ताव', 'मिला', 'उनकी', 'सामान्य', 'सेवा', 'केंद्र', 'झारखंड', 'में', '(', 'सीएससी', ')', 'के', 'माध्यम', 'से', 'विधिक', 'साक्षरता', 'के', 'प्रसार', 'के', 'लिए', '।']`
- `tags`: `['B-ORG', 'B-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'O', 'O', 'O', 'B-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'O', 'B-ORG', 'I-ORG', 'B-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'B-ORG', 'I-ORG', 'I-ORG', 'B-LOC', 'I-ORG', 'I-ORG', 'B-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'O', 'O']`
- `extracted_entities`: `[{"text": "एमओए", "type": "ORG"}, {"text": "ई - गवर्नेन्स सर्विसेज इंडिया लिमिटेड", "type": "ORG"}, {"text": "ई - गवर्नेन्स सर्विसेज इंडिया लिमिटेड", "type": "ORG"}, {"text": "संचार और", "type": "ORG"}, {"text": "आईटी मंत्रालय से एक प्रस्ताव मिला उनकी", "type": "ORG"}, {"text": "सामान्य सेवा केंद्र", "type": "ORG"}, {"text": "झारखंड", "type": "LOC"}, {"text": "में (", "type": "ORG"}, {"text": "सीएससी ) के माध्यम से विधिक साक्षरता के प्रसार के", "type": "ORG"}]`

### 3.2 Over-Extended / Alignment-Bleed Spans (`>= 8` Tokens)

**Example 1** (`train[29]` — Span of 10 tokens (LOC): 'नाबाते ( / ˌnæbətiːə / ) भी नामित किया गया'):
- `tokens`: `['नाबातियन', 'साम्राज्य', '(', 'अरबीः', 'المملكة', 'النبطية', ')', ',', 'जिसे', 'नाबाते', '(', '/', 'ˌnæbətiːə', '/', ')', 'भी', 'नामित', 'किया', 'गया', 'था', ',', 'शास्त्रीय', 'पुरातनता', 'के', 'दौरान', 'अरबनाबातियों', 'की', 'राजनीतिक', 'स्थिति', 'थी', '।']`
- `tags`: `['O', 'O', 'O', 'O', 'O', 'B-LOC', 'I-LOC', 'I-LOC', 'I-LOC', 'B-LOC', 'I-LOC', 'I-LOC', 'I-LOC', 'I-LOC', 'I-LOC', 'I-LOC', 'I-LOC', 'I-LOC', 'I-LOC', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O']`
- `extracted_entities`: `[{"text": "النبطية ) , जिसे", "type": "LOC"}, {"text": "नाबाते ( / ˌnæbətiːə / ) भी नामित किया गया", "type": "LOC"}]`

**Example 2** (`train[49]` — Span of 10 tokens (ORG): 'में कुछ हमलों की जिम्मेदारी ली है , हालांकि सरकार'):
- `tokens`: `['इस्लामिक', 'स्टेट', 'और', 'अलकायदा', 'ने', 'बांग्लादेश', 'में', 'कुछ', 'हमलों', 'की', 'जिम्मेदारी', 'ली', 'है', ',', 'हालांकि', 'सरकार', 'बांग्लादेश', 'में', 'उनकी', 'मौजूदगी', 'से', 'इंकार', 'करती', 'रही', 'है', '।']`
- `tags`: `['B-ORG', 'O', 'O', 'B-ORG', 'I-ORG', 'B-LOC', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'B-LOC', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'O', 'O', 'O']`
- `extracted_entities`: `[{"text": "इस्लामिक", "type": "ORG"}, {"text": "अलकायदा ने", "type": "ORG"}, {"text": "बांग्लादेश", "type": "LOC"}, {"text": "में कुछ हमलों की जिम्मेदारी ली है , हालांकि सरकार", "type": "ORG"}, {"text": "बांग्लादेश", "type": "LOC"}, {"text": "में उनकी मौजूदगी से इंकार करती", "type": "ORG"}]`

**Example 3** (`train[339]` — Span of 10 tokens (ORG): 'ग्रामीण विकास पर शोध पत्र और समन्वित दृष्टिकोण में बैंकों'):
- `tokens`: `['सर', 'पुरुषोत्तम', 'दास', 'ठाकुर', 'मेमोरियल', 'राष्ट्रीय', 'पुरस्कार', ',', 'ग्रामीण', 'विकास', 'पर', 'शोध', 'पत्र', 'और', 'समन्वित', 'दृष्टिकोण', 'में', 'बैंकों', 'की', 'भूमिका', 'के', 'लिए']`
- `tags`: `['O', 'B-PER', 'I-PER', 'I-PER', 'O', 'O', 'O', 'O', 'B-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'O', 'O', 'O', 'O']`
- `extracted_entities`: `[{"text": "पुरुषोत्तम दास ठाकुर", "type": "PER"}, {"text": "ग्रामीण विकास पर शोध पत्र और समन्वित दृष्टिकोण में बैंकों", "type": "ORG"}]`

**Example 4** (`train[376]` — Span of 9 tokens (ORG): 'दिल्ली बार काउंसिल से भी उम्र से संबंधित फर्जी'):
- `tokens`: `['अदालत', 'ने', 'दिल्ली', 'बार', 'काउंसिल', 'से', 'भी', 'उम्र', 'से', 'संबंधित', 'फर्जी', 'एफिडेविट', 'दायर', 'करने', 'के', 'लिए', 'उनके', 'खिलाफ', 'कार्रवाई', 'करने', 'को', 'कहा', 'था', '।']`
- `tags`: `['O', 'O', 'B-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'O', 'O', 'O', 'O', 'O', 'B-PER', 'O', 'O', 'O', 'O', 'O', 'O', 'O']`
- `extracted_entities`: `[{"text": "दिल्ली बार काउंसिल से भी उम्र से संबंधित फर्जी", "type": "ORG"}, {"text": "उनके", "type": "PER"}]`

### 3.3 Punctuation-Only Entities

**Example 1** (`train[974]` — Punctuation-only entity '।' (LOC)):
- `tokens`: `['इनमें', 'कोलकाता', 'विश्वविद्यालय', '(', 'और', 'प्रेसिडेंसी', 'तथा', 'सेंट', 'जेवियर्स', 'जैसे', 'प्रसिद्ध', 'विद्यालय', ')', ',', 'भारतीय', 'सांख्यिकी', 'संस्थान', ',', 'भारतीय', 'प्रबंधन', 'संस्थान', 'जैसे', 'अकादमिक', 'संस्थान', 'हैं', '।']`
- `tags`: `['O', 'B-ORG', 'I-ORG', 'O', 'O', 'B-ORG', 'O', 'B-ORG', 'I-ORG', 'O', 'O', 'O', 'O', 'O', 'B-ORG', 'I-ORG', 'I-ORG', 'O', 'B-ORG', 'I-ORG', 'I-ORG', 'O', 'O', 'O', 'O', 'B-LOC']`
- `extracted_entities`: `[{"text": "कोलकाता विश्वविद्यालय", "type": "ORG"}, {"text": "प्रेसिडेंसी", "type": "ORG"}, {"text": "सेंट जेवियर्स", "type": "ORG"}, {"text": "भारतीय सांख्यिकी संस्थान", "type": "ORG"}, {"text": "भारतीय प्रबंधन संस्थान", "type": "ORG"}, {"text": "।", "type": "LOC"}]`

**Example 2** (`train[1323]` — Punctuation-only entity ',' (ORG)):
- `tokens`: `['असम', ',', 'केरल', ',', 'पुडुचेरी', ',', 'तमिलनाडु', ',', 'पश्चिम', 'बंगाल', 'की', 'विधान', 'सभाओं', 'के', 'साधारण', 'निर्वाचन', ',', '2016', '-', 'लोक', 'प्रतिनिधित्व', 'अधिनियम', ',', '1951', 'की', 'धारा', '126', 'में', 'संदर्भित', 'अवधि', 'के', 'दौरान', 'मीडिया', 'कवरेज', '।']`
- `tags`: `['B-ORG', 'I-ORG', 'B-LOC', 'I-ORG', 'B-LOC', 'I-ORG', 'B-LOC', 'I-ORG', 'B-LOC', 'I-LOC', 'I-ORG', 'I-ORG', 'I-ORG', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O']`
- `extracted_entities`: `[{"text": "असम ,", "type": "ORG"}, {"text": "केरल", "type": "LOC"}, {"text": ",", "type": "ORG"}, {"text": "पुडुचेरी", "type": "LOC"}, {"text": ",", "type": "ORG"}, {"text": "तमिलनाडु", "type": "LOC"}, {"text": ",", "type": "ORG"}, {"text": "पश्चिम बंगाल", "type": "LOC"}, {"text": "की विधान सभाओं", "type": "ORG"}]`

**Example 3** (`train[3500]` — Punctuation-only entity ',' (ORG)):
- `tokens`: `['पर्सनैलिटी', 'टेस्ट', 'यूपीएससी', 'के', 'धौलपुर', 'हाउस', ',', 'शाहजहां', 'रोड', ',', 'नई', 'दिल्ली', '-', '110069', 'स्थित', 'ऑफिस', 'में', 'आयोजित', 'किए', 'जाएंगे', '।']`
- `tags`: `['O', 'O', 'B-ORG', 'I-ORG', 'B-LOC', 'I-LOC', 'I-ORG', 'B-LOC', 'I-LOC', 'I-ORG', 'B-LOC', 'I-LOC', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'O', 'O', 'O', 'O', 'O']`
- `extracted_entities`: `[{"text": "यूपीएससी के", "type": "ORG"}, {"text": "धौलपुर हाउस", "type": "LOC"}, {"text": ",", "type": "ORG"}, {"text": "शाहजहां रोड", "type": "LOC"}, {"text": ",", "type": "ORG"}, {"text": "नई दिल्ली", "type": "LOC"}, {"text": "- 110069 स्थित ऑफिस", "type": "ORG"}]`

**Example 4** (`train[4225]` — Punctuation-only entity '(' (ORG)):
- `tokens`: `['कृषि', 'मंत्रालय', 'में', 'पशुपालन', ',', 'डेयरी', 'और', 'मत्स्य', 'पालन', 'विभाग', '(', 'डीएडीएफ', ')', 'में', 'सचिव', 'श्री', 'देवेन्द्र', 'चौधरी', 'ने', '25', 'जून', '2016', 'को', 'आईसीएआर', '-', 'एनडीआरआई', 'और', 'एनबीएजीआर', ',', 'करनाल', '(', 'हरियाणा', ')', 'सुविधाओं', 'का', 'दौरा', 'किया', 'और', 'वैज्ञानिकों', 'के', 'साथ', 'बातचीत', 'की', '।']`
- `tags`: `['B-ORG', 'I-ORG', 'O', 'B-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'B-PER', 'I-PER', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'B-ORG', 'I-ORG', 'B-ORG', 'I-ORG', 'B-ORG', 'I-ORG', 'B-LOC', 'I-ORG', 'B-LOC', 'I-ORG', 'I-ORG', 'I-ORG', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O']`
- `extracted_entities`: `[{"text": "कृषि मंत्रालय", "type": "ORG"}, {"text": "पशुपालन , डेयरी और मत्स्य पालन विभाग ( डीएडीएफ ) में सचिव श्री", "type": "ORG"}, {"text": "देवेन्द्र चौधरी", "type": "PER"}, {"text": "ने 25 जून 2016 को", "type": "ORG"}, {"text": "आईसीएआर -", "type": "ORG"}, {"text": "एनडीआरआई और", "type": "ORG"}, {"text": "एनबीएजीआर ,", "type": "ORG"}, {"text": "करनाल", "type": "LOC"}, {"text": "(", "type": "ORG"}, {"text": "हरियाणा", "type": "LOC"}, {"text": ") सुविधाओं का", "type": "ORG"}]`

### 3.4 Punctuation on Entity Span Edges

**Example 1** (`train[178]` — Punctuation on span edge: 'गिनी बिसाउ की जनता के मुक्ति -' (LOC)):
- `tokens`: `['जिम्बाबवे', ',', 'अंगोला', ',', 'नामीबिया', ',', 'मोजाम्बिक', 'और', 'गिनी', 'बिसाउ', 'की', 'जनता', 'के', 'मुक्ति', '-', 'संघर्ष', 'को', 'अधिक', 'प्रभावी', 'सहायता', 'देने', 'के', 'उपाय', 'खोजने', 'होंगे', '।']`
- `tags`: `['B-LOC', 'O', 'B-LOC', 'O', 'B-LOC', 'O', 'B-LOC', 'O', 'B-LOC', 'I-LOC', 'I-LOC', 'I-LOC', 'I-LOC', 'I-LOC', 'I-LOC', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O']`
- `extracted_entities`: `[{"text": "जिम्बाबवे", "type": "LOC"}, {"text": "अंगोला", "type": "LOC"}, {"text": "नामीबिया", "type": "LOC"}, {"text": "मोजाम्बिक", "type": "LOC"}, {"text": "गिनी बिसाउ की जनता के मुक्ति -", "type": "LOC"}]`

**Example 2** (`train[734]` — Punctuation on span edge: 'इंडीजनस पीपल्स फ्रंट ऑफ त्रिपुरा (' (ORG)):
- `tokens`: `['भाजपा', 'ने', 'त्रिपुरा', 'चुनाव', 'के', 'लिए', 'इंडीजनस', 'पीपल्स', 'फ्रंट', 'ऑफ', 'त्रिपुरा', '(', 'आईपीएफटी', ')', 'के', 'साथ', 'गठबंधन', 'करने', 'का', 'ऐलान', 'किया', 'है', '.']`
- `tags`: `['B-ORG', 'O', 'B-LOC', 'O', 'O', 'O', 'B-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'B-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'O', 'O']`
- `extracted_entities`: `[{"text": "भाजपा", "type": "ORG"}, {"text": "त्रिपुरा", "type": "LOC"}, {"text": "इंडीजनस पीपल्स फ्रंट ऑफ त्रिपुरा (", "type": "ORG"}, {"text": "आईपीएफटी ) के साथ गठबंधन करने का ऐलान किया", "type": "ORG"}]`

**Example 3** (`train[1152]` — Punctuation on span edge: ', व्यापार एवं उद्योग मंत्रालय और भारत के इलेक्ट्रॉनिक्स एवं सूचना प्रौद्योगिकी मंत्रालय' (ORG)):
- `tokens`: `['जापान', '-', 'भारत', 'डिजिटल', 'साझेदारी', 'पर', 'जापान', 'के', 'अर्थव्यवस्था', ',', 'व्यापार', 'एवं', 'उद्योग', 'मंत्रालय', 'और', 'भारत', 'के', 'इलेक्ट्रॉनिक्स', 'एवं', 'सूचना', 'प्रौद्योगिकी', 'मंत्रालय', 'के', 'बीच', 'एमओसी']`
- `tags`: `['B-LOC', 'O', 'B-ORG', 'I-ORG', 'I-ORG', 'O', 'O', 'B-ORG', 'I-ORG', 'B-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'O', 'O', 'B-ORG']`
- `extracted_entities`: `[{"text": "जापान", "type": "LOC"}, {"text": "भारत डिजिटल साझेदारी", "type": "ORG"}, {"text": "के अर्थव्यवस्था", "type": "ORG"}, {"text": ", व्यापार एवं उद्योग मंत्रालय और भारत के इलेक्ट्रॉनिक्स एवं सूचना प्रौद्योगिकी मंत्रालय", "type": "ORG"}, {"text": "एमओसी", "type": "ORG"}]`

**Example 4** (`train[1187]` — Punctuation on span edge: 'तालिबान से संबंधित पांच संदिग्धों ऐतजाज शाह ,' (PER)):
- `tokens`: `['हालांकि', 'अदालत', 'ने', 'पाक', 'तालिबान', 'से', 'संबंधित', 'पांच', 'संदिग्धों', 'ऐतजाज', 'शाह', ',', 'शेर', 'जमान', ',', 'हसनैन', 'गुल', ',', 'राशिद', 'अहमद', 'और', 'रफाकत', 'हुसैन', 'को', 'बरी', 'कर', 'दिया', 'था', '।']`
- `tags`: `['O', 'O', 'O', 'O', 'B-PER', 'I-PER', 'I-PER', 'I-PER', 'I-PER', 'I-PER', 'I-PER', 'I-PER', 'B-PER', 'I-PER', 'I-PER', 'B-PER', 'I-PER', 'I-PER', 'B-PER', 'I-PER', 'I-PER', 'B-PER', 'I-PER', 'I-PER', 'I-PER', 'I-PER', 'I-PER', 'O', 'O']`
- `extracted_entities`: `[{"text": "तालिबान से संबंधित पांच संदिग्धों ऐतजाज शाह ,", "type": "PER"}, {"text": "शेर जमान ,", "type": "PER"}, {"text": "हसनैन गुल ,", "type": "PER"}, {"text": "राशिद अहमद और", "type": "PER"}, {"text": "रफाकत हुसैन को बरी कर दिया", "type": "PER"}]`

### 3.5 Adjacent Same-Type `B-X B-X` Splits

**Example 1** (`train[67]` — Adjacent B-LOC tags on 'जम्मू' and 'कश्मीर'):
- `tokens`: `['जम्मू', 'कश्मीर', 'की', 'विशेष', 'स्थिति']`
- `tags`: `['B-LOC', 'B-LOC', 'O', 'O', 'O']`
- `extracted_entities`: `[{"text": "जम्मू", "type": "LOC"}, {"text": "कश्मीर", "type": "LOC"}]`

**Example 2** (`train[112]` — Adjacent B-LOC tags on 'ईरान' and 'भारत'):
- `tokens`: `['ईरान', 'भारत', 'की', 'तेल', 'जरूरतों', 'का', '10', 'फीसदी', 'हिस्सा', 'पूरी', 'करता', 'है', '।']`
- `tags`: `['B-LOC', 'B-LOC', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O']`
- `extracted_entities`: `[{"text": "ईरान", "type": "LOC"}, {"text": "भारत", "type": "LOC"}]`

**Example 3** (`train[221]` — Adjacent B-LOC tags on 'राजशाही' and 'विभाग'):
- `tokens`: `['फरीदपुर', 'उपजिला', 'बांग्लादेश', 'के', 'पूर्वी', 'भाग', 'में', ',', 'राजशाही', 'विभाग', 'के', 'पाबना', 'जिले', 'में', 'स्थित', 'है', '।']`
- `tags`: `['B-LOC', 'O', 'B-LOC', 'O', 'O', 'O', 'O', 'O', 'B-LOC', 'B-LOC', 'O', 'B-LOC', 'I-LOC', 'O', 'O', 'O', 'O']`
- `extracted_entities`: `[{"text": "फरीदपुर", "type": "LOC"}, {"text": "बांग्लादेश", "type": "LOC"}, {"text": "राजशाही", "type": "LOC"}, {"text": "विभाग", "type": "LOC"}, {"text": "पाबना जिले", "type": "LOC"}]`

**Example 4** (`train[242]` — Adjacent B-PER tags on 'श्री' and 'यू'):
- `tokens`: `['जल', 'संसाधन', ',', 'नदी', 'विकास', 'तथा', 'गंगा', 'संरक्षण', 'मंत्रालय', 'के', 'सचिव', 'श्री', 'यू', '.', 'पी', '.', 'सिंह', 'ने', 'आज', 'अंतरराज्यीय', 'नदी', 'जल', 'विवाद', 'अधिनियम', '(', 'आईएसआरडब्ल्यूडी', ')', ',', '1956', 'की', 'धारा', '5', '(', '1', ')', 'के', 'तहत', 'महानदी', 'जल', 'विवाद', 'न्यायाधिकरण', 'के', 'अध्यक्ष', 'और', 'सर्वोच्च', 'न्यायालय', 'के', 'न्यायाधीश', 'न्यायमूर्ति', 'ए', '.', 'एम', '.', 'खानविलकर', 'को', 'महानदी', 'जल', 'विवाद', 'की', 'संचिका', 'सौंपी']`
- `tags`: `['B-ORG', 'I-ORG', 'I-ORG', 'B-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'O', 'B-PER', 'B-PER', 'I-PER', 'I-PER', 'I-PER', 'I-PER', 'O', 'O', 'B-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'B-ORG', 'O', 'O', 'O', 'B-ORG', 'I-ORG', 'O', 'O', 'O', 'B-PER', 'I-PER', 'I-PER', 'I-PER', 'I-PER', 'O', 'B-ORG', 'I-ORG', 'I-ORG', 'O', 'O', 'O']`
- `extracted_entities`: `[{"text": "जल संसाधन ,", "type": "ORG"}, {"text": "नदी विकास तथा गंगा संरक्षण मंत्रालय के", "type": "ORG"}, {"text": "श्री", "type": "PER"}, {"text": "यू . पी . सिंह", "type": "PER"}, {"text": "अंतरराज्यीय नदी जल विवाद", "type": "ORG"}, {"text": "न्यायाधिकरण", "type": "ORG"}, {"text": "सर्वोच्च न्यायालय", "type": "ORG"}, {"text": "ए . एम . खानविलकर", "type": "PER"}, {"text": "महानदी जल विवाद", "type": "ORG"}]`

### 3.6 Hindi Closed-Class Function Words Tagged as Entities

**Example 1** (`train[408]` — Closed-class function word 'उन्होंने' tagged as PER):
- `tokens`: `['फिल्म', 'जुदाई', 'में', 'उन्होंने', 'अनिल', 'कपूर', 'और', 'उर्मिला', 'मातोंडकर', 'के', 'साथ', 'काम', 'किया', '।']`
- `tags`: `['O', 'O', 'O', 'B-PER', 'B-PER', 'I-PER', 'I-PER', 'B-PER', 'I-PER', 'O', 'O', 'O', 'O', 'O']`
- `extracted_entities`: `[{"text": "उन्होंने", "type": "PER"}, {"text": "अनिल कपूर और", "type": "PER"}, {"text": "उर्मिला मातोंडकर", "type": "PER"}]`

**Example 2** (`train[417]` — Closed-class function word 'उन्होंने' tagged as PER):
- `tokens`: `['उन्होंने', 'कहा', 'कि', 'श्रमिकों', 'की', 'मांग', 'थी', 'कि', 'जिला', 'प्रशासन', 'उन्हें', 'उत्तर', 'प्रदेश', ',', 'बिहार', ',', 'ओडिशा', 'और', 'अन्य', 'राज्यों', 'में', 'स्थित', 'उनके', 'गृह', 'नगर', 'भेजने', 'का', 'प्रबंध', 'करे', '।']`
- `tags`: `['B-PER', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'B-LOC', 'I-LOC', 'O', 'B-LOC', 'O', 'B-LOC', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O']`
- `extracted_entities`: `[{"text": "उन्होंने", "type": "PER"}, {"text": "उत्तर प्रदेश", "type": "LOC"}, {"text": "बिहार", "type": "LOC"}, {"text": "ओडिशा", "type": "LOC"}]`

**Example 3** (`train[450]` — Closed-class function word 'मैं' tagged as PER):
- `tokens`: `['ट्रंप', 'ने', 'कहा', ',', '"', 'जब', 'तक', 'मैं', 'अमेरिका', 'का', 'राष्ट्रपति', 'हूं', ',', 'मैं', 'ईरान', 'को', 'कभी', 'भी', 'परमाणु', 'हथियार', 'हासिल', 'नहीं', 'करने', 'दूंगा', '।']`
- `tags`: `['B-PER', 'O', 'O', 'O', 'O', 'O', 'O', 'B-PER', 'B-LOC', 'O', 'O', 'O', 'O', 'O', 'B-LOC', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O']`
- `extracted_entities`: `[{"text": "ट्रंप", "type": "PER"}, {"text": "मैं", "type": "PER"}, {"text": "अमेरिका", "type": "LOC"}, {"text": "ईरान", "type": "LOC"}]`

**Example 4** (`train[483]` — Closed-class function word 'तथा' tagged as ORG):
- `tokens`: `['जितेन्द्र', 'सिंह', 'और', 'श्री', 'गंगाराम', 'अहीर', 'ने', 'हमले', 'में', 'मारे', 'गए', 'लोगों', 'के', 'परिजनों', 'और', 'घायल', 'के', 'लिए', 'व्यक्तियों', 'जम्मू', '-', 'कश्मीर', ',', 'गुजरात', 'तथा', 'महाराष्ट्र', 'सरकार', 'और', 'श्रीअमरनाथ', 'श्राइन', 'बोर्ड', 'द्वारा', 'घोषित', 'वित्तीय', 'सहायता', 'के', 'प्रति', 'आभार', 'व्यक्त', 'किया', '।']`
- `tags`: `['B-PER', 'I-PER', 'O', 'O', 'B-PER', 'I-PER', 'O', 'O', 'O', 'O', 'O', 'O', 'B-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'I-ORG', 'B-LOC', 'I-ORG', 'B-LOC', 'I-ORG', 'O', 'B-ORG', 'I-ORG', 'I-ORG', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O']`
- `extracted_entities`: `[{"text": "जितेन्द्र सिंह", "type": "PER"}, {"text": "गंगाराम अहीर", "type": "PER"}, {"text": "के परिजनों और घायल के लिए व्यक्तियों जम्मू - कश्मीर ,", "type": "ORG"}, {"text": "गुजरात", "type": "LOC"}, {"text": "तथा", "type": "ORG"}, {"text": "महाराष्ट्र", "type": "LOC"}, {"text": "सरकार", "type": "ORG"}, {"text": "श्रीअमरनाथ श्राइन बोर्ड", "type": "ORG"}]`

### 3.7 Numeric / Date-Only Entities

**Example 1** (`train[1397]` — Numeric/date-only span '4' tagged as ORG):
- `tokens`: `['ब्रिक्स', ',', 'इब्सा', ',', 'बेसिक', 'तथा', 'जी', '4', 'में', 'हमारा', 'सहयोग', 'हमारे', 'इस', 'संबंध', 'को', 'और', 'विशेषता', 'प्रदान', 'करता', 'है', '।']`
- `tags`: `['B-ORG', 'O', 'B-ORG', 'O', 'B-ORG', 'O', 'O', 'B-ORG', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O']`
- `extracted_entities`: `[{"text": "ब्रिक्स", "type": "ORG"}, {"text": "इब्सा", "type": "ORG"}, {"text": "बेसिक", "type": "ORG"}, {"text": "4", "type": "ORG"}]`

**Example 2** (`train[33026]` — Numeric/date-only span '50' tagged as PER):
- `tokens`: `['समाचार', 'में', 'विविधता', 'और', 'अन्य', 'मीडिया', 'ने', 'कहा', 'कि', 'एमी', 'रयान', ',', 'विंसेंट', 'डी', "'", 'ऑनफ्रायो', 'और', '50', 'सेंट', 'एस्केप', 'प्लान', 'के', 'कलाकारों', 'में', 'शामिल', 'हो', 'गए', 'थे', '।']`
- `tags`: `['O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'B-PER', 'I-PER', 'O', 'B-PER', 'I-PER', 'I-PER', 'I-PER', 'O', 'B-PER', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O']`
- `extracted_entities`: `[{"text": "एमी रयान", "type": "PER"}, {"text": "विंसेंट डी ' ऑनफ्रायो", "type": "PER"}, {"text": "50", "type": "PER"}]`

**Example 3** (`train[37271]` — Numeric/date-only span '20' tagged as ORG):
- `tokens`: `['दोनों', 'देश', 'जी', '-', '20', ',', 'आईएमएफ', ',', 'विश्व', 'बैंक', 'और', 'अन्य', 'बहुराष्ट्रीय', 'निकायों', 'में', 'सहयोग', 'सुदृढ़', 'करने', 'के', 'लिए', 'मिल', 'कर', 'काम', 'करने', 'का', 'वायदा', 'करते', 'हैं', '।']`
- `tags`: `['O', 'O', 'O', 'O', 'B-ORG', 'O', 'B-ORG', 'O', 'B-ORG', 'I-ORG', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O']`
- `extracted_entities`: `[{"text": "20", "type": "ORG"}, {"text": "आईएमएफ", "type": "ORG"}, {"text": "विश्व बैंक", "type": "ORG"}]`

**Example 4** (`train[41764]` — Numeric/date-only span '428' tagged as PER):
- `tokens`: `['428', ',', '23', 'मेंडी', 'जेन', 'कॉलिंस', 'ब', '.', 'जेम्स', 'माइकल', 'कोलिन्स', ',', '(', '2006', ')', '2', 'एच', '.', 'एल', '.', 'आर', '.', '446', '.']`
- `tags`: `['B-PER', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'B-PER', 'I-PER', 'I-PER', 'O', 'O', 'O', 'O', 'O', 'B-ORG', 'O', 'O', 'O', 'B-ORG', 'O', 'O', 'O']`
- `extracted_entities`: `[{"text": "428", "type": "PER"}, {"text": "जेम्स माइकल कोलिन्स", "type": "PER"}, {"text": "एच", "type": "ORG"}, {"text": "आर", "type": "ORG"}]`

### 3.8 Broken Devanagari Matra Splits / Zero-Width Artifacts

**Example 1** (`train[187]` — Broken Devanagari matra/zero-width char inside 'پارت‎' (LOC)):
- `tokens`: `['पार्थ', 'या', 'पार्थिया', '(', 'फ़ारसीः', 'پارت\u200e', ',', 'पार्त', '.', 'अंग्रेज़ीः', 'Parthia', ')', 'उत्तर', '-', 'पूर्वी', 'ईरान', 'और', 'उस', 'के', 'समीप', 'के', 'क्षेत्र', 'का', 'ऐतिहासिक', 'नाम', 'है', '।']`
- `tags`: `['B-LOC', 'O', 'O', 'O', 'O', 'B-LOC', 'O', 'O', 'O', 'O', 'B-LOC', 'O', 'O', 'O', 'O', 'B-LOC', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O']`
- `extracted_entities`: `[{"text": "पार्थ", "type": "LOC"}, {"text": "پارت‎", "type": "LOC"}, {"text": "Parthia", "type": "LOC"}, {"text": "ईरान", "type": "LOC"}]`

**Example 2** (`train[285]` — Broken Devanagari matra/zero-width char inside 'ोहम्मद' (PER)):
- `tokens`: `['ोहम्मद', 'अब्दुरहमान', 'मेमोरियल', 'अनाथालय', 'कॉलेज', 'और', 'भारतीयता', 'मोहम्मद', 'अब्दुरहमान', 'साहिब', 'अकादमी', ',', 'कोझिकोड', 'का', 'नाम', 'उनके', 'नाम', 'पर', 'रखा', 'गया', 'है', '।']`
- `tags`: `['B-PER', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'B-LOC', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O']`
- `extracted_entities`: `[{"text": "ोहम्मद", "type": "PER"}, {"text": "कोझिकोड", "type": "LOC"}]`

**Example 3** (`train[1233]` — Broken Devanagari matra/zero-width char inside 'ागरा' (LOC)):
- `tokens`: `['ागरा', '-', 'रात', 'के', 'समय', 'भगवान', '/', 'देवी', 'के', 'मंदिर', 'के', 'सामने', 'एक', 'विशाल', 'अग्नि', 'जलाई', 'जाती', 'है', 'और', 'ढोल', 'और', 'बांसुरी', 'की', 'आवाज', 'पर', 'अन्य', 'स्थानीय', 'लोग', 'आग', 'के', 'चारों', 'ओर', 'नृत्य', 'करते', 'हैं', '।']`
- `tags`: `['B-LOC', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O']`
- `extracted_entities`: `[{"text": "ागरा", "type": "LOC"}]`

**Example 4** (`train[12725]` — Broken Devanagari matra/zero-width char inside 'ॉमसन' (PER)):
- `tokens`: `['ॉमसन', ',', 'जी', '.']`
- `tags`: `['B-PER', 'O', 'B-PER', 'O']`
- `extracted_entities`: `[{"text": "ॉमसन", "type": "PER"}, {"text": "जी", "type": "PER"}]`

### 3.9 Entity-Type Confusion on Unambiguous Proper Nouns

**Example 1** (`train[366]` — Probe 'भाजपा' (expected ORG) tagged as B-PER):
- `tokens`: `['इसके', 'बाद', 'गुस्साए', 'कांग्रेस', 'के', 'विधायक', 'प्रताप', 'दुधत', 'ने', 'भाजपा', 'के', 'विधायक', 'जगदीश', 'पंचाल', 'पर', 'माइक्रोफोन', 'की', 'छड़', 'से', 'हमला', 'कर', 'दिया', '।']`
- `tags`: `['O', 'O', 'O', 'B-ORG', 'O', 'O', 'B-PER', 'I-PER', 'O', 'B-PER', 'I-PER', 'I-PER', 'I-PER', 'I-PER', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O']`
- `extracted_entities`: `[{"text": "कांग्रेस", "type": "ORG"}, {"text": "प्रताप दुधत", "type": "PER"}, {"text": "भाजपा के विधायक जगदीश पंचाल", "type": "PER"}]`

**Example 2** (`train[1084]` — Probe 'मोदी' (expected PER) tagged as I-ORG):
- `tokens`: `['इसका', 'प्रसारण', 'आकाशवाणी', ',', 'डीडी', 'और', 'नरेंद्र', 'मोदी', 'एप', 'पर', 'भी', 'किया', 'जाएगा', '।']`
- `tags`: `['O', 'O', 'B-ORG', 'O', 'B-ORG', 'O', 'B-ORG', 'I-ORG', 'I-ORG', 'O', 'O', 'O', 'O', 'O']`
- `extracted_entities`: `[{"text": "आकाशवाणी", "type": "ORG"}, {"text": "डीडी", "type": "ORG"}, {"text": "नरेंद्र मोदी एप", "type": "ORG"}]`

**Example 3** (`train[1623]` — Probe 'मोदी' (expected PER) tagged as B-ORG):
- `tokens`: `['प्रधानमंत्री', 'मोदी', 'ने', 'देश', 'के', 'लिए', 'काफी', 'कुछ', 'किया', 'है', 'और', 'उनके', 'काम', 'के', 'कारण', 'ही', 'मैंने', 'कहा', 'कि', 'जेएनयू', 'का', 'नाम', 'बदलकर', "'", 'मोदी', 'नरेंद्र', 'यूनिवर्सिटी', "'", 'रखा', 'जाना', 'चाहिए', '.']`
- `tags`: `['O', 'B-PER', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'B-ORG', 'O', 'O', 'O', 'O', 'B-ORG', 'I-ORG', 'I-ORG', 'O', 'O', 'O', 'O', 'O']`
- `extracted_entities`: `[{"text": "मोदी", "type": "PER"}, {"text": "जेएनयू", "type": "ORG"}, {"text": "मोदी नरेंद्र यूनिवर्सिटी", "type": "ORG"}]`

**Example 4** (`train[1790]` — Probe 'भारत' (expected LOC) tagged as B-PER):
- `tokens`: `['राष्ट्रपति', 'को', "'", 'ज्नान', 'ए', '-', 'जनान', 'एंड', 'बिजनानः', 'पोपेर', '-', 'एर', 'जनंतत्ता', "'", 'और', "'", 'समुद्र', 'बानीजेर', 'प्रेक्षिते', 'स्थल', 'बानीज्या', ',', 'भारत', 'महासागर', 'आंचल', ',', '1500', '-', '1800', "'", 'पुस्तकें', 'भेंट', 'की', 'गईं']`
- `tags`: `['O', 'O', 'O', 'B-PER', 'B-PER', 'O', 'B-PER', 'O', 'B-PER', 'B-PER', 'O', 'O', 'O', 'O', 'O', 'O', 'B-PER', 'I-PER', 'I-PER', 'I-PER', 'I-PER', 'O', 'B-PER', 'I-PER', 'I-PER', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O']`
- `extracted_entities`: `[{"text": "ज्नान", "type": "PER"}, {"text": "ए", "type": "PER"}, {"text": "जनान", "type": "PER"}, {"text": "बिजनानः", "type": "PER"}, {"text": "पोपेर", "type": "PER"}, {"text": "समुद्र बानीजेर प्रेक्षिते स्थल बानीज्या", "type": "PER"}, {"text": "भारत महासागर आंचल", "type": "PER"}]`

### 3.10 Missed Entities (False Negatives) in All-`O` Rows

**Example 1** (`train[1010]` — All-O row contains proper noun 'भारत' (expected LOC)):
- `tokens`: `['भारतीय', 'हाथियों', 'की', 'तुलना', 'में', 'कहीं', 'मजबूत', 'हैं', 'लीबिया', 'हाथियों', 'भारत', 'की', 'धरती', 'पर', 'भोजन', 'की', 'प्रचुरता', 'के', 'कारण', ',', '।']`
- `tags`: `['O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O']`
- `extracted_entities`: `[]`

**Example 2** (`train[1290]` — All-O row contains proper noun 'दिल्ली' (expected LOC)):
- `tokens`: `['स्टेप', '1', ':', 'उम्मीदवार', 'अपने', 'मोबाइल', 'पर', 'दिल्ली', 'स्टेट', 'सबॉर्डिनेट', 'सर्विसेज', 'बोर्ड', 'की', 'ऑफिशियल', 'वेबसाइट', 'dsssb', '.']`
- `tags`: `['O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O']`
- `extracted_entities`: `[]`

**Example 3** (`train[2578]` — All-O row contains proper noun 'भारत' (expected LOC)):
- `tokens`: `['दुनिया', 'में', 'भारत', 'जैसा', 'कोई', 'देश', 'नहीं', 'है', 'और', '"', 'हमें', 'इस', 'पर', 'गर्व', 'है', '।']`
- `tags`: `['O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O']`
- `extracted_entities`: `[]`

**Example 4** (`train[5351]` — All-O row contains proper noun 'भारत' (expected LOC)):
- `tokens`: `['इससे', 'पहले', ',', 'भारत', 'सरकार', 'सभी', 'राज्यों', 'में', 'समान', 'डिजाइन', 'के', 'साथ', 'एक', 'समान', 'ड्राइविंग', 'लाइसेंस', 'बनाने', 'की', 'योजना', 'बना', 'रही', 'थी', '।']`
- `tags`: `['O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O', 'O']`
- `extracted_entities`: `[]`

## 4. Split Overlap & Duplicate Audit

Normalised text = Unicode `NFC`, Unicode punctuation (`P*`) replaced with spaces, whitespace collapsed. Empty normalised strings (`''`, occurring only in 5 `test` rows: 3 empty + 2 punctuation-only; 0 in `train`/`validation`) are excluded from normalised duplicate/overlap matching.

### 4.1 Within-Split Duplicates

| Split | Total Rows | Exact Unique | Exact Extra Dups | Normalised Non-Empty Rows | Normalised Unique | Normalised Extra Dups |
|---|---:|---:|---:|---:|---:|---:|
| train | 985,787 | 963,174 | 22,613 | 985,787 | 928,025 | 57,762 |
| validation | 13,460 | 13,455 | 5 | 13,460 | 13,448 | 12 |
| test (read-only; never dropped) | 867 | 864 | 3 | 862 | 861 | 1 |

### 4.2 Cross-Split Overlaps

| Split Pair (A-B) | Exact Unique | Exact A Rows | Exact B Rows | Normalised Unique | Normalised A Rows | Normalised B Rows |
|---|---:|---:|---:|---:|---:|---:|
| `train-validation` | 559 | 690 | 559 | 1,527 | 1,833 | 1,529 |
| `train-test` | 16 | 20 | 16 | 39 | 46 | 40 |
| `validation-test` | 357 | 357 | 357 | 359 | 359 | 359 |

### 4.3 Combined Leakage Summary (Exact OR Normalised)

- **`train` rows overlapping `test`**: **46** (to remove from `train` in Step 3).
- **`validation` rows overlapping `test`**: **359** (critical: ~2.67% of validation / ~41.4% of test! Must be removed from `validation` before checkpoint selection).
- **`train` rows overlapping `validation`**: **1,833** (to remove from `train` in Step 3 so validation stays clean).

# Vyakti-Sthan-Sanstha (व्यक्ति-स्थान-संस्था: Person-Place-Organisation)

Fine-tuning a small (<2B) open-weight language model to extract named entities (`PER`, `ORG`, `LOC`) from Hindi sentences as structured JSON using `ai4bharat/naamapadam` (`hi`).

## Model Selection (`< 2B` Total Parameters, Research-Use Licence)

- **Chosen base model**: `Qwen/Qwen2.5-1.5B-Instruct` (`1,543,714,304` total parameters / `1.54B` on model card, `1.31B` non-embedding; `apache-2.0` licence).
- **Hindi tokenizer efficiency** (measured on 500 clean `validation` sentences in [tokenizer_comparison.md](data_reports/tokenizer_comparison.md)): `98.79` tokens/sentence, `4.557` tokens/word, `2.820` UTF-8 bytes/token, `0.0%` `<unk>` — outperforming `HuggingFaceTB/SmolLM2-1.7B-Instruct` (`117.42` tokens/sentence) and `TinyLlama/TinyLlama-1.1B-Chat-v1.0` (`116.02` tokens/sentence).
- **Excluded / unmeasured candidates**:
  - `meta-llama/Llama-3.2-1B-Instruct` and `google/gemma-3-1b-it` were not measured because unauthenticated Hub downloads failed on their gated repositories.
  - `Qwen/Qwen3-1.7B` was excluded because although its model card lists `1.7B` parameters (`1.4B` non-embedding), its `safetensors` total parameter count is `2,031,739,904` (`2.03B`), exceeding the strict `< 2B` total-parameter limit.

*(Remaining report sections will be populated from generated result files after experiments complete.)*

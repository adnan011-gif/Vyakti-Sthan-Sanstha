# Step 3: `<2B` Model & Hindi Tokenizer Comparison

Evaluated on **500** clean `validation` Hindi sentences (test-overlapping validation rows excluded; `test` split untouched).

| Model ID | Status | Licence | Total Params | < 2B? | Vocab | Avg Toks/Sent | Fertility (Tok/Word) | Chars/Tok | Bytes/Tok | Split-Byte Tok Share |
|---|---|---|---:|:---:|---:|---:|---:|---:|---:|---:|
| `Qwen/Qwen2.5-1.5B-Instruct` | `ok` | `apache-2.0` | 1,543,714,304 | Yes | 151,665 | 98.79 | 4.557 | 1.097 | 2.820 | 52.12% |
| `Qwen/Qwen2.5-0.5B-Instruct` | `ok` | `apache-2.0` | 494,032,768 | Yes | 151,665 | 98.79 | 4.557 | 1.097 | 2.820 | 52.12% |
| `Qwen/Qwen3-1.7B` | `ok` | `apache-2.0` | 2,031,739,904 | No | 151,669 | 98.79 | 4.557 | 1.097 | 2.820 | 52.12% |
| `Qwen/Qwen3-0.6B` | `ok` | `apache-2.0` | 751,632,384 | Yes | 151,669 | 98.79 | 4.557 | 1.097 | 2.820 | 52.12% |
| `HuggingFaceTB/SmolLM2-1.7B-Instruct` | `ok` | `apache-2.0` | 1,711,376,384 | Yes | 49,152 | 117.42 | 5.417 | 0.923 | 2.373 | 49.12% |
| `TinyLlama/TinyLlama-1.1B-Chat-v1.0` | `ok` | `apache-2.0` | 1,100,048,384 | Yes | 32,000 | 116.02 | 5.352 | 0.934 | 2.401 | 10.65% |
| `meta-llama/Llama-3.2-1B-Instruct` | `gated_or_download_failed` | `llama3.2` | 1,235,814,400 | Yes | - | - | - | - | - | - |
| `google/gemma-3-1b-it` | `gated_or_download_failed` | `gemma` | 999,885,952 | Yes | - | - | - | - | - | - |

## Gated / Unavailable Candidates

- `meta-llama/Llama-3.2-1B-Instruct` (`gated_or_download_failed`): You are trying to access a gated repo.
- `google/gemma-3-1b-it` (`gated_or_download_failed`): You are trying to access a gated repo.

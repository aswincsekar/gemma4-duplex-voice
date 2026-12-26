# Paper Evaluation Report — Gemma 4 E4B Full-Duplex Voice Agent (`v14.6`)

## 1. Latency Distribution (P50 / P95 / P99)
| Stage / Metric | P50 (ms) | P95 (ms) | P99 (ms) |
| :--- | ---: | ---: | ---: |
| Post-Endpoint LLM TTFT (Offline Prefill) | 194.5 | 247.5 | 266.2 |
| Post-Endpoint LLM TTFT (L0..23 Streaming) | 89.6 | 94.4 | 95.0 |
| Post-Endpoint LLM TTFT (Speculative Listening) | 0.0 | 0.1 | 0.1 |
| Zero-Weight Semantic EoT Probe | 105.8 | 117.6 | 126.8 |
| Zero-Weight Dual-Lane Overlap Router | 688.8 | 918.9 | 979.7 |
| Maya2-Native 8-bit MLX TTFA | 171.5 | 173.6 | 174.4 |
| Mouth-to-Ear (Full v14.6 Pipeline) | 532.0 | 534.1 | 534.5 |

## 2. Multi-Accent EoT & Takeover Rate (N = 80)
| Accent / Lang | N | TOR (%) ↓ | EoT F1 (%) ↑ | Acc (%) | P50 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `en` | 20 | 0.0 | 100.0 | 100.0 | 105.3 |
| `en_in` | 20 | 0.0 | 100.0 | 100.0 | 107.2 |
| `hi` | 20 | 20.0 | 80.0 | 80.0 | 103.3 |
| `ta` | 20 | 30.0 | 47.1 | 55.0 | 105.7 |
| **Overall** | **80** | **12.5** | **83.1** | **83.8** | **105.8** |

## 3. 5-Class Overlap & Steering Confusion Matrix (N = 100, Acc = 96.0%, Macro-F1 = 96.1%)
| Gold \ Pred | BACKCHANNEL | ADDITIVE | REPLACE_TOOL | CANCEL_TOOL | INTERRUPT | F1 (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `BACKCHANNEL` | 19 | 1 | 0 | 0 | 0 | 95.0 |
| `ADDITIVE` | 0 | 20 | 0 | 0 | 0 | 93.0 |
| `REPLACE_TOOL` | 0 | 1 | 19 | 0 | 0 | 97.4 |
| `CANCEL_TOOL` | 0 | 1 | 0 | 19 | 0 | 97.4 |
| `INTERRUPT` | 1 | 0 | 0 | 0 | 19 | 97.4 |

### Per-Accent & Acoustic Condition Overlap Accuracy
| Slice | N | Accuracy (%) |
| :--- | ---: | ---: |
| Lang: `en` | 25 | 100.0 |
| Lang: `en_in` | 25 | 100.0 |
| Lang: `hi` | 25 | 96.0 |
| Lang: `ta` | 25 | 88.0 |
| Condition: `clean` | 50 | 98.0 |
| Condition: `noise` | 25 | 96.0 |
| Condition: `echo` | 25 | 92.0 |

## 4. Centerpiece 6-Row Step-by-Step Ablation Table
| System Configuration | GPU RAM (GB) | Post-EP TTFT P50 (ms) | Mouth-to-Ear P50 (ms) | TOR (%) ↓ | Tool Acc (%) ↑ | Precond. Compliance (%) ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base Gemma 4 E4B | 3.81 | 89.4 | 837.8 | 100.0 | 50.0 (6/12) | 50.0 (2/4) |
| + v10 LoRA | 4.24 | 194.5 | 943.9 | 100.0 | 58.3 (7/12) | 0.0 (0/4) |
| + L0..23 Streaming Prefill | 4.24 | 89.6 | 683.1 | 12.5 | 58.3 (7/12) | 0.0 (0/4) |
| + Speculative Listening | 4.24 | 0.0 | 532.0 | 12.5 | 58.3 (7/12) | 0.0 (0/4) |
| + Dual-Lane Forking | 4.25 | 0.0 | 532.0 | 12.5 | 83.3 (10/12) | 0.0 (0/4) |
| + SWM (Full v14.6) | 4.25 | 0.0 | 532.0 | 12.5 | 91.7 (11/12) | 100.0 (4/4) |

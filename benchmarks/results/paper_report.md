# Paper Evaluation Report — Gemma 4 E4B Full-Duplex Voice Agent (`v14.6`)

## 1. Latency Distribution (P50 / P95 / P99)
| Stage / Metric | P50 (ms) | P95 (ms) | P99 (ms) |
| :--- | ---: | ---: | ---: |
| Post-Endpoint LLM TTFT (Offline Prefill) | 153.5 | 174.9 | 180.5 |
| Post-Endpoint LLM TTFT (L0..23 Streaming) | 104.5 | 120.1 | 122.5 |
| Post-Endpoint LLM TTFT (Speculative Listening) | 0.1 | 0.1 | 0.1 |
| Zero-Weight Semantic EoT Probe | 117.5 | 161.7 | 166.8 |
| Zero-Weight Dual-Lane Overlap Router | 765.5 | 980.0 | 1088.4 |
| Maya2-Native 8-bit MLX TTFA | 183.7 | 218.7 | 221.4 |
| Mouth-to-Ear (Full v14.6 Pipeline) | 543.4 | 547.0 | 547.0 |

## 2. Multi-Accent EoT & Takeover Rate (N = 80)
| Accent / Lang | N | TOR (%) ↓ | EoT F1 (%) ↑ | Acc (%) | P50 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `en` | 20 | 0.0 | 100.0 | 100.0 | 109.2 |
| `en_in` | 20 | 0.0 | 100.0 | 100.0 | 120.8 |
| `hi` | 20 | 10.0 | 84.2 | 85.0 | 117.8 |
| `ta` | 20 | 30.0 | 63.2 | 65.0 | 119.1 |
| **Overall** | **80** | **10.0** | **87.2** | **87.5** | **117.5** |

## 3. 5-Class Overlap & Steering Confusion Matrix (N = 100, Acc = 91.0%, Macro-F1 = 91.1%)
| Gold \ Pred | BACKCHANNEL | ADDITIVE | REPLACE_TOOL | CANCEL_TOOL | INTERRUPT | F1 (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `BACKCHANNEL` | 19 | 1 | 0 | 0 | 0 | 86.4 |
| `ADDITIVE` | 0 | 20 | 0 | 0 | 0 | 90.9 |
| `REPLACE_TOOL` | 0 | 1 | 19 | 0 | 0 | 97.4 |
| `CANCEL_TOOL` | 2 | 2 | 0 | 16 | 0 | 88.9 |
| `INTERRUPT` | 3 | 0 | 0 | 0 | 17 | 91.9 |

### Per-Accent & Acoustic Condition Overlap Accuracy
| Slice | N | Accuracy (%) |
| :--- | ---: | ---: |
| Lang: `en` | 25 | 100.0 |
| Lang: `en_in` | 25 | 100.0 |
| Lang: `hi` | 25 | 92.0 |
| Lang: `ta` | 25 | 72.0 |
| Condition: `clean` | 50 | 92.0 |
| Condition: `noise` | 25 | 88.0 |
| Condition: `echo` | 25 | 92.0 |

## 4. Centerpiece 6-Row Step-by-Step Ablation Table
| System Configuration | GPU RAM (GB) | Post-EP TTFT P50 (ms) | Mouth-to-Ear P50 (ms) | TOR (%) ↓ | Tool Acc (%) ↑ | Precond. Compliance (%) ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base Gemma 4 E4B | 3.81 | 115.7 | 874.9 | 100.0 | 50.0 (6/12) | 50.0 (2/4) |
| + v10 LoRA | 4.24 | 153.5 | 907.2 | 100.0 | 58.3 (7/12) | 0.0 (0/4) |
| + L0..23 Streaming Prefill | 4.24 | 104.5 | 710.3 | 10.0 | 58.3 (7/12) | 0.0 (0/4) |
| + Speculative Listening | 4.24 | 0.1 | 543.4 | 10.0 | 58.3 (7/12) | 0.0 (0/4) |
| + Dual-Lane Forking | 4.25 | 0.1 | 543.4 | 10.0 | 83.3 (10/12) | 0.0 (0/4) |
| + SWM (Full v14.6) | 4.25 | 0.1 | 543.4 | 10.0 | 91.7 (11/12) | 75.0 (3/4) |

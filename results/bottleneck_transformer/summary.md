# Baseline vs Bottleneck-Token Transformer

1024 held-out windows · context 256 bytes → predict 128 bytes

| Setting | Context slots | BPB (95% CI) | Perplexity | KV entries/layer | KV MB | Attention MFLOPs |
|---|---|---|---|---|---|---|
| Baseline, full context (256 bytes) | 256 | 1.911 [1.875, 1.948] | 3.76 | 384 | 2.36 | 126.0 |
| Baseline, truncated to last 32 bytes | 32 | 1.935 [1.898, 1.972] | 3.82 | 160 | 0.98 | 37.9 |
| Bottleneck (16 learned tokens + last 16 bytes) | 32 | 1.949 [1.911, 1.986] | 3.86 | 160 | 0.98 | 37.9 |

```json
{
  "bottleneck_vs_truncated": {
    "bpb_reduction_%": -0.7024068862526306,
    "paired_t": 5.058510780334473,
    "p_ttest": 5.006223204873095e-07,
    "p_wilcoxon": 6.4272039708157536e-06,
    "windows_better_%": 44.140625
  },
  "bottleneck_vs_full": {
    "bpb_gap": 0.037325263023376465,
    "p_ttest": 1.5854080630601332e-38,
    "gap_closed_vs_truncation_%": -57.26591459310677
  },
  "efficiency_vs_full": {
    "kv_reduction_%": 58.33333333333333,
    "attention_flops_reduction_%": 69.89079563182527,
    "decode_ms_per_token_full": 4.7820481640599155,
    "decode_ms_per_token_bottleneck": 2.334761148439668,
    "decode_latency_reduction_%": 51.17654468671271,
    "latency_note": "batch 8, CPU, median of 7 runs, same weights with different KV-cache size"
  }
}
```

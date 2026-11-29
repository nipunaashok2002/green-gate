# Baseline vs Bottleneck-Token Transformer

1024 held-out windows · context 256 bytes → predict 128 bytes

| Setting | Context slots | BPB (95% CI) | Perplexity | KV entries/layer | KV MB | Attention MFLOPs |
|---|---|---|---|---|---|---|
| Baseline, full context (256 bytes) | 256 | 1.911 [1.875, 1.948] | 3.76 | 384 | 2.36 | 126.0 |
| Baseline, truncated to last 32 bytes | 32 | 1.935 [1.898, 1.972] | 3.82 | 160 | 0.98 | 37.9 |
| Bottleneck (16 learned tokens + last 16 bytes) | 32 | 1.964 [1.927, 2.000] | 3.90 | 160 | 0.98 | 37.9 |

```json
{
  "bottleneck_vs_truncated": {
    "bpb_reduction_%": -1.4778064732351883,
    "paired_t": 10.966792106628418,
    "p_ttest": 1.5506973155367775e-26,
    "p_wilcoxon": 8.164250364522115e-25,
    "windows_better_%": 37.59765625
  },
  "bottleneck_vs_full": {
    "bpb_gap": 0.052329063415527344,
    "p_ttest": 0.0,
    "gap_closed_vs_truncation_%": -120.48278702522425
  },
  "efficiency_vs_full": {
    "kv_reduction_%": 58.33333333333333,
    "attention_flops_reduction_%": 69.89079563182527,
    "decode_ms_per_token_full": 4.999922984374905,
    "decode_ms_per_token_bottleneck": 2.2410657734361905,
    "decode_latency_reduction_%": 55.17799413231621,
    "latency_note": "batch 8, CPU, median of 7 runs, same weights with different KV-cache size"
  }
}
```

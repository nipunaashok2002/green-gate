# Benchmark summary – `results/mock_check`

Cost metric: `btokens_total`

| Policy           |   Tasks |   Pass@1 (%) | 95% CI           |   Escalation rate (%) |   Recovered after escalation |   Mean escalation input tokens |   Mean refinement output tokens |   Mean cost (btokens_total) |   Cost per correct task |   Mean latency (s) |
|:-----------------|--------:|-------------:|:-----------------|----------------------:|-----------------------------:|-------------------------------:|--------------------------------:|----------------------------:|------------------------:|-------------------:|
| Baseline         |       5 |       100.00 | [100.0%, 100.0%] |                  0.00 |                            0 |                           0.00 |                            0.00 |                     1155.00 |                 1155.00 |               7.22 |
| Standard Cascade |       5 |       100.00 | [100.0%, 100.0%] |                 80.00 |                            4 |                         234.50 |                          157.50 |                     2416.30 |                 2416.30 |              17.19 |
| Smart Cascade    |       5 |       100.00 | [100.0%, 100.0%] |                 80.00 |                            4 |                         140.75 |                           75.00 |                     1482.60 |                 1482.60 |               7.42 |

## Statistical tests (Standard vs Smart)

- **cost_total**: metric=btokens_total, A=Standard Cascade, B=Smart Cascade, mean_A=2416, mean_B=1483, reduction_%=38.64, t=3.884, p_ttest=0.01779, p_wilcoxon=0.125, n=5
- **cost_output**: metric=btokens_output, A=Standard Cascade, B=Smart Cascade, mean_A=937.5, mean_B=390.8, reduction_%=58.31, t=4, p_ttest=0.01613, p_wilcoxon=0.125, n=5
- **latency**: metric=latency_s, A=Standard Cascade, B=Smart Cascade, mean_A=17.19, mean_B=7.418, reduction_%=56.86, t=3.999, p_ttest=0.01615, p_wilcoxon=0.125, n=5
- **escalation_input_tokens**: metric=escalation_input_tokens, A=Standard Cascade, B=Smart Cascade, mean_A=234.5, mean_B=140.8, reduction_%=39.98, t=9.762, p_ttest=0.002284, p_wilcoxon=0.125, n=4
- **refinement_output_tokens**: metric=refinement_output_tokens, A=Standard Cascade, B=Smart Cascade, mean_A=157.5, mean_B=75, reduction_%=52.38, t=165, p_ttest=4.909e-07, p_wilcoxon=0.125, n=4
- **accuracy_mcnemar**: A=Standard Cascade, B=Smart Cascade, only_B_solved=0, only_A_solved=0, p_exact=1
- **accuracy_vs_baseline_mcnemar**: A=Baseline, B=Smart Cascade, only_B_solved=0, only_A_solved=0, p_exact=1

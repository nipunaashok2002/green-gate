# Phase 1 – Comparative Study of Generative Architectures

**Goal.** Compare Transformer, GAN, VAE and Diffusion models on training stability, output quality, generation speed and latent-space interpretability, and choose one architecture for Phases 2–4.

**Outcome.** Decoder-only Transformer, chosen for its strength on discrete sequences such as code. The limitation carried into Phase 2 is inference cost that grows with context length: $O(n^2 d)$ attention prefill, $O(nd)$ per decoded token and a KV-cache that grows linearly in $n$.

## Deliverables

| Item | Location |
|---|---|
| Report | [`docs/phase1_comparative_study.md`](../../docs/phase1_comparative_study.md) |

## Report contents

1. Formulation of each architecture (autoregressive likelihood, adversarial minimax, ELBO, DDPM denoising loss)
2. Comparison table across the four required criteria plus objective, mode coverage, likelihood and conditioning
3. Advantages and disadvantages of each architecture
4. Choice of architecture and limitation for Phases 2–4

This phase is a written study; there is no code to run.

**Next:** [Phase 2 – Bottleneck & modification](../phase2_bottleneck/README.md)

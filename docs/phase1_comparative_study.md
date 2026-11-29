# Phase 1 – Comparative Study of Generative Architectures

**Project: GreenGate** – *Every Token Counts – Test-Gated Transformer Cascades with KV-Lean Attention Bottlenecks for Carbon-Aware Code Generation*

**Course:** Generative AI – CAC | **Student:** Nipuna Ashok | **Programme:** M.Sc. Data Science, CHRIST (Deemed to be University)

This report compares the four architectures named in the brief – **Transformer, GAN, VAE and Diffusion models** – on the four axes the brief asks for: training stability, output quality, generation speed and latent-space interpretability. It ends by explaining why the Transformer was chosen for Phases 2–4.

---

## 1. How each architecture works

### 1.1 Transformer (autoregressive)

A decoder-only Transformer models a sequence by factorising its probability left to right:

$$p_\theta(x_1,\dots,x_n)=\prod_{t=1}^{n}p_\theta(x_t\mid x_{<t})$$

Each layer applies **multi-head self-attention** followed by a position-wise MLP, both wrapped in residual connections and layer norm:

$$\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}+M\right)V$$

where $M$ is the causal mask. Training minimises next-token cross-entropy with teacher forcing, so every position is trained in parallel. Generation is sequential: one forward pass per new token, with a **KV-cache** holding the keys and values of all previous tokens.

### 1.2 Generative Adversarial Network (GAN)

A generator $G$ maps noise $z\sim p(z)$ to samples; a discriminator $D$ tries to tell real from fake. They play a minimax game:

$$\min_G\max_D\ \mathbb{E}_{x\sim p_{data}}[\log D(x)]+\mathbb{E}_{z\sim p(z)}[\log(1-D(G(z)))]$$

At the optimum of $D$, this minimises the Jensen–Shannon divergence between $p_{data}$ and $p_G$. Variants change the divergence (WGAN uses the Wasserstein-1 distance with a Lipschitz constraint) or the architecture (StyleGAN's mapping network and style modulation).

### 1.3 Variational Autoencoder (VAE)

An encoder $q_\phi(z\mid x)$ and a decoder $p_\theta(x\mid z)$ are trained jointly to maximise the evidence lower bound:

$$\log p_\theta(x)\ \ge\ \mathbb{E}_{q_\phi(z\mid x)}[\log p_\theta(x\mid z)]-\mathrm{KL}\big(q_\phi(z\mid x)\,\|\,p(z)\big)$$

The **reparameterisation trick** $z=\mu_\phi(x)+\sigma_\phi(x)\odot\epsilon,\ \epsilon\sim\mathcal N(0,I)$ makes the sampling step differentiable. Sampling is one decoder pass from $z\sim\mathcal N(0,I)$.

### 1.4 Diffusion model (DDPM)

A fixed forward process gradually adds Gaussian noise over $T$ steps:

$$q(x_t\mid x_0)=\mathcal N\big(\sqrt{\bar\alpha_t}\,x_0,\ (1-\bar\alpha_t)I\big)$$

A network $\epsilon_\theta(x_t,t)$ (usually a U-Net or a DiT) learns to predict the added noise with the simple loss

$$\mathcal L=\mathbb E_{t,x_0,\epsilon}\big\|\epsilon-\epsilon_\theta(\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\,\epsilon,\ t)\big\|^2$$

Sampling runs the learned reverse process from pure noise, typically 25–1000 network evaluations (fewer with DDIM, DPM-Solver, distillation or consistency models). Latent diffusion (Stable Diffusion) runs this process in a VAE's latent space.

---

## 2. Comparison

### 2.1 Summary table

| Criterion | Transformer (AR) | GAN | VAE | Diffusion |
|---|---|---|---|---|
| **Training objective** | Exact likelihood (cross-entropy) | Adversarial minimax | Lower bound on likelihood (ELBO) | Denoising score matching (weighted ELBO) |
| **Training stability** | High – single convex-per-step loss; main risks are loss spikes at scale (handled by warm-up, LR schedules, gradient clipping) | **Low** – non-stationary two-player game; mode collapse, oscillation, vanishing gradients; sensitive to hyper-parameters | High – single objective; risk of posterior collapse with strong decoders | High – simple regression loss; stable and scales well |
| **Output quality** | State of the art for text, code and other discrete sequences; strong for images when tokenised | Very sharp images; weaker diversity (mode collapse) | **Blurry** samples due to Gaussian likelihood and the KL term | State of the art for images, audio and video; excellent diversity |
| **Mode coverage / diversity** | High (likelihood-based) | Low–medium | High | High |
| **Generation speed** | Medium–slow: one pass per token; cost grows with context length | **Fastest** – one forward pass | **Fast** – one decoder pass | **Slowest** – tens to hundreds of passes per sample (improving with distillation) |
| **Inference cost driver** | Sequence length $n$: attention $O(n^2d)$ prefill, $O(nd)$ per decoded token, KV-cache memory $O(n)$ | Network size | Network size | Number of denoising steps × network size |
| **Latent-space interpretability** | **Low** – no explicit low-dimensional latent; representations are distributed across layers (probing/SAEs needed) | Medium – $z$ space is smooth; StyleGAN's $W$ space is quite disentangled | **High** – explicit, regularised, continuous latent; β-VAE encourages disentanglement | Low–medium – noisy latents $x_t$ have image dimensionality; DDIM inversion gives a deterministic but high-dimensional latent |
| **Exact likelihood?** | Yes | No | Bound | Bound (exact via probability-flow ODE, expensive) |
| **Conditioning / control** | Very flexible (prompting, in-context learning) | Conditional GANs, needs retraining | Conditional VAE | Classifier-free guidance – very effective |
| **Typical use today** | LLMs, code assistants, agents | Super-resolution, real-time image synthesis, data augmentation | Compression, representation learning, latent space for LDMs, anomaly detection | Text-to-image/video/audio |

### 2.2 Training stability

- **Transformer.** Maximum-likelihood training gives a single, well-defined loss that decreases smoothly. Instabilities appear mainly at very large scale (loss spikes, attention-logit growth) and are handled with warm-up, pre-LayerNorm, gradient clipping and QK-norm.
- **GAN.** The least stable of the four. The generator chases a moving target; if $D$ becomes too strong, $\nabla_G$ vanishes; if $G$ finds one output that fools $D$, it collapses onto it. WGAN-GP, spectral normalisation and TTUR help, but tuning is still delicate.
- **VAE.** Stable, but can suffer **posterior collapse**: a powerful decoder ignores $z$ and the KL term goes to zero. KL annealing and free bits are common fixes.
- **Diffusion.** A plain regression loss over random timesteps; very stable and predictable with scale.

### 2.3 Output quality

Diffusion models currently lead on perceptual image quality and diversity (FID); GANs give sharp images but often less diversity; VAEs give the blurriest outputs. For **discrete sequences such as code**, autoregressive Transformers are the clear leaders – which matters for this project, since the use-case is code generation (HumanEval).

### 2.4 Generation speed

GANs and VAEs need one forward pass per sample. Diffusion needs many steps. Transformers need one pass per **token**, and – crucially for this project – the cost of each pass grows with the **length of the context**. Prefill attention is quadratic in prompt length, decoding attends over the whole KV-cache, and the KV-cache's memory grows linearly. In agentic loops, where prompts accumulate failed attempts and tracebacks, this becomes the dominant cost.

### 2.5 Latent-space interpretability

VAEs are the most interpretable: a low-dimensional, Gaussian-regularised latent that supports smooth interpolation and, with β-VAE, partly disentangled factors. GANs (especially StyleGAN's $W$ space) also support semantic editing. Diffusion latents are as large as the data. Transformers have no explicit latent variable at all; interpretation relies on probing, attention analysis or sparse autoencoders.

---

## 3. Advantages and disadvantages

| Architecture | Key advantages | Key disadvantages |
|---|---|---|
| Transformer | Parallel training; exact likelihood; scales predictably; in-context learning; best for text/code | Attention cost $O(n^2)$ in context length; KV-cache memory; sequential decoding; hallucination; expensive at large size |
| GAN | Single-pass, real-time generation; sharp outputs | Unstable training; mode collapse; no likelihood; hard to evaluate |
| VAE | Stable; interpretable latent; fast sampling; principled likelihood bound | Blurry samples; posterior collapse; looser bound |
| Diffusion | Best image quality and diversity; stable training; strong guidance/conditioning | Slow sampling; heavy compute; latent not compact |

---

## 4. Choice for Phases 2–4

**Architecture chosen: Transformer (decoder-only LLMs).**

**Disadvantage targeted: inference cost that grows with context length** – self-attention's quadratic prefill and linear-per-token decoding cost. In multi-model LLM agents this shows up as *trajectory bloat*: when a small model fails and the task is escalated, the standard approach sends the whole failed trajectory (task + failed code + full traceback) to the largest, most expensive model.

This choice builds directly on my IEEE paper, *“An Efficient LLM Agent Framework for Cost Optimization through Token Optimization and Trajectory Reduction”* (Ashok, George, Singh, 2026), which introduced the **Smart Cascade**. Phase 2 formalises the modification; Phase 3 benchmarks it against a baseline; Phase 4 deploys it as a coding assistant for programming labs.

---

## References

1. A. Vaswani et al., “Attention Is All You Need,” *NeurIPS*, 2017.
2. I. Goodfellow et al., “Generative Adversarial Nets,” *NeurIPS*, 2014.
3. M. Arjovsky, S. Chintala, L. Bottou, “Wasserstein GAN,” *ICML*, 2017.
4. T. Karras, S. Laine, T. Aila, “A Style-Based Generator Architecture for GANs,” *CVPR*, 2019.
5. D. P. Kingma, M. Welling, “Auto-Encoding Variational Bayes,” *ICLR*, 2014.
6. I. Higgins et al., “β-VAE: Learning Basic Visual Concepts with a Constrained Variational Framework,” *ICLR*, 2017.
7. J. Ho, A. Jain, P. Abbeel, “Denoising Diffusion Probabilistic Models,” *NeurIPS*, 2020.
8. J. Song, C. Meng, S. Ermon, “Denoising Diffusion Implicit Models,” *ICLR*, 2021.
9. R. Rombach et al., “High-Resolution Image Synthesis with Latent Diffusion Models,” *CVPR*, 2022.
10. T. Dao et al., “FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness,” *NeurIPS*, 2022.
11. N. Ashok, J. George, M. Singh, “An Efficient LLM Agent Framework for Cost Optimization through Token Optimization and Trajectory Reduction,” IEEE, 2026.

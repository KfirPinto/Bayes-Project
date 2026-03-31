# Autocomplete / Next-Word Prediction for Financial News
## A Comparative Study: Hidden Markov Models vs. Elman Recurrent Neural Networks
### Final Project — Bayesian Inference Course

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Dataset and Preprocessing](#2-dataset-and-preprocessing)
3. [Algorithm 1: Hidden Markov Model with Baum-Welch](#3-algorithm-1-hidden-markov-model-with-baum-welch)
4. [Algorithm 2: Elman Recurrent Neural Network](#4-algorithm-2-elman-recurrent-neural-network)
5. [Experimental Setup](#5-experimental-setup)
6. [Results: Full 8-Model Comparison](#6-results-full-8-model-comparison)
7. [Sensitivity to Context Window](#7-sensitivity-to-context-window-seq_len)
8. [The Unknown Token Strategy](#8-the-unknown-token-strategy)
9. [Performance and Scalability](#9-performance-and-scalability)
10. [The Winning Model](#10-the-winning-model)
11. [Conclusion](#11-conclusion-and-summary)
12. [References](#12-references)

---

## 1. Introduction

### 1.1 Task

This project implements and compares two sequential probabilistic models on **next-word prediction** (autocomplete) in the financial news domain. Given a seed string such as *"the market is"*, each model predicts the most probable next word along with a calibrated Bayesian confidence score. The pipeline also supports **continuous text generation**: the top-1 predicted word is recursively appended to the context and fed back in to generate multi-word continuations.

### 1.2 Why Financial News?

Financial language is structurally rich: recurring syntactic patterns (*"X raised/cut interest rates"*), domain vocabulary (*yield curve*, *stablecoin*, *quantitative easing*), and strong sequential dependencies (*"the Federal Reserve"* followed by *"raised"* vs *"held"* vs *"cut"* carries different macro-economic meaning). These properties expose architectural differences between the HMM and RNN in a meaningful way.

### 1.3 Key Contributions

1. **Dual context-window experiment**: models trained at both `seq_len=4` (short memory) and `seq_len=10` (long memory) under identical conditions.
2. **8-model comparison**: 2 algorithms x 2 capacity configurations x 2 context lengths.
3. **Bayesian confidence display**: every prediction is accompanied by its exact probability score from the model's distribution.
4. **Continuous generation with UNK filtering**: human-readable multi-word continuations from all models.

---

## 2. Dataset and Preprocessing

### 2.1 Corpus: AG News Business Category

- **Source**: HuggingFace `datasets` library, `"ag_news"` split `"train"`
- **Filter**: `label == 2` (Business category)
- **Size**: 15,000 sentences (headlines and article descriptions)

### 2.2 Preprocessing Pipeline

| Step | Operation |
|---|---|
| Lowercase | All text converted to lowercase |
| Cleaning | Non-alphabetic characters removed; apostrophes kept |
| Tokenization | Whitespace split; sentences < 2 tokens discarded |
| Vocabulary | Top 3,000 most frequent words; `<PAD>`=0, `<UNK>`=1 reserved |
| Sequences | Sliding window of `seq_len` tokens; last column = prediction target |
| Split | 80% train / 20% validation (shuffled, seed=42) |

### 2.3 Sliding-Window Encoding

For *"the market is expected to rise"* with `seq_len=4`:

```
Input context           Target
[the, market, is]    →  expected
[market, is, expected]→  to
[is, expected, to]   →  rise
```

### 2.4 Dataset Statistics

| seq_len | Train sequences | Val sequences | Total tokens (train) |
|---|---|---|---|
| 4  | 428,803 | 107,201 | 1,715,212 |
| 10 | 356,803 |  89,201 | 3,568,030 |

Vocabulary: **3,002 tokens** (3,000 words + `<PAD>` + `<UNK>`)

---

## 3. Algorithm 1: Hidden Markov Model with Baum-Welch

### 3.1 Formal Definition

An HMM is defined by the parameter triple **θ = (A, B, π)**:

| Symbol | Shape | Meaning |
|---|---|---|
| **A** | N × N | Transition: `A_{ij} = P(z_{t+1}=j | z_t=i)` |
| **B** | N × V | Emission: `B_{jv} = P(x_t=v | z_t=j)` |
| **π** | N | Initial: `π_i = P(z_1=i)` |

N = number of hidden states, V = vocabulary size (3,002).

### 3.2 Forward–Backward Algorithm

**Forward variable** `α_t(i) = P(x_{1:t}, z_t=i | θ)`:
```
Init:      α_1(i) = π_i · B_{i,x_1}
Recursion: α_{t+1}(j) = [Σ_i α_t(i) · A_{ij}] · B_{j, x_{t+1}}
```

**Backward variable** `β_t(i) = P(x_{t+1:T} | z_t=i, θ)`:
```
Init:      β_T(i) = 1
Recursion: β_t(i) = Σ_j A_{ij} · B_{j, x_{t+1}} · β_{t+1}(j)
```

Both run in O(N²T) — exponentially faster than brute-force enumeration.

**State posterior γ** and **joint posterior ξ**:
```
γ_t(i) = P(z_t=i | x_{1:T}, θ) = α_t(i) · β_t(i) / P(x_{1:T} | θ)

ξ_t(i,j) = α_t(i) · A_{ij} · B_{j,x_{t+1}} · β_{t+1}(j) / P(x_{1:T} | θ)
```

### 3.3 Baum-Welch (EM)

Baum-Welch is the Expectation-Maximisation algorithm for HMMs. It iteratively maximises `Q(θ, θ_old) = E[log P(x,z|θ) | x, θ_old]`.

**E-step**: compute γ and ξ via forward-backward under current θ.

**M-step** (closed-form updates):
```
π_i    ← γ_1(i)

A_{ij} ← Σ_{t=1}^{T-1} ξ_t(i,j)  /  Σ_{t=1}^{T-1} γ_t(i)

B_{jv} ← Σ_{t: x_t=v} γ_t(j)  /  Σ_{t=1}^{T} γ_t(j)
```

Each M-step guarantees non-decreasing log-likelihood, converging to a local maximum. We use `n_iter=100`, `tol=1e-4`. `verbose=True` was set so the iteration-by-iteration log-likelihood progression was visible during the ~34–74 minute training runs.

### 3.4 HMM Prediction Logic (Syllabus-Mandated)

> **Critical**: prediction at time T+1 requires applying the Transition matrix A before the Emission matrix B. Skipping A would predict the current word's distribution, not the next word's.

Given seed x_{1:T} and trained θ = (A, B, π):

```python
# Step 1: posterior state distribution at last observed position T
gamma = model.predict_proba(obs)    # shape (T, N) — forward-backward posteriors
gamma_T = gamma[-1]                 # P(z_T = i | x_{1:T}, θ)

# Step 2: TRANSITION to T+1 — MUST come before emission
state_T1 = gamma_T @ A             # P(z_{T+1} = j | x_{1:T}, θ)

# Step 3: PROJECT through emission matrix to get word distribution
p_next = state_T1 @ B              # P(x_{T+1} = v | x_{1:T}, θ)

# Step 4: return top-K word indices
top_k = np.argsort(p_next)[::-1][:k]
```

**Parameter shapes (verified in code):**
- `A = model.transmat_`      shape `(N, N)`
- `B = model.emissionprob_`  shape `(N, V)`
- `π = model.startprob_`     shape `(N,)`

---

## 4. Algorithm 2: Elman Recurrent Neural Network

### 4.1 Elman Architecture (Exact Syllabus Equations)

The Elman RNN (Elman, 1990) is defined by:

```
h_t = σ_h(W_h · x_t  +  U_h · h_{t-1}  +  b_h)    [hidden state update]
y_t = σ_y(W_y · h_t  +  b_y)                         [output projection]
```

| Symbol | Meaning | PyTorch mapping |
|---|---|---|
| x_t | Input embedding at step t | `nn.Embedding` output |
| h_t | Hidden state at step t | `nn.RNN` hidden output |
| W_h | Input→hidden weights | `weight_ih_l0` |
| U_h | Hidden→hidden (recurrent) weights | `weight_hh_l0` |
| b_h | Hidden bias | `bias_ih_l0 + bias_hh_l0` |
| W_y | Hidden→output weights | `nn.Linear.weight` |
| b_y | Output bias | `nn.Linear.bias` |
| σ_h | Tanh activation | `torch.tanh` (default) |
| σ_y | Log-softmax | `nn.LogSoftmax` (for NLLLoss) |

**`torch.nn.RNN` is a direct, unmodified implementation of the Elman architecture.** No LSTM or GRU gating is used — this choice is intentional to maintain alignment with the course material.

### 4.2 Full Architecture Stack

```
Input:  token indices  (batch, seq_len-1)
          ↓
nn.Embedding(3002, 64)          → (batch, seq_len-1, 64)   # x_t
          ↓
nn.RNN(64, H, batch_first=True) → (batch, seq_len-1, H)    # h_t = σ_h(W_h·x_t + U_h·h_{t-1} + b_h)
          ↓
nn.Linear(H, 3002)              → (batch, seq_len-1, 3002) # y_t = W_y·h_t + b_y
          ↓
nn.LogSoftmax(dim=-1)           → (batch, seq_len-1, 3002) # log P(x_{t+1} | x_{1:t})
```

### 4.3 Training

- **Loss**: `nn.NLLLoss` — minimises negative log-likelihood of the true next token at every position (teacher forcing)
- **Optimiser**: Adam, lr=1e-3
- **Epochs**: 20 | **Batch size**: 64 | **Device**: NVIDIA L40S GPU

### 4.4 BPTT and the Vanishing Gradient

The RNN is trained via Backpropagation Through Time (BPTT). Gradients of the loss at step T with respect to h_1 involve T-1 multiplications by the Jacobian of the recurrence, which includes U_h and σ_h'. For tanh activation, repeated Jacobian multiplication causes gradients to shrink exponentially with distance — the **vanishing gradient** problem. This theoretically limits how far back in the sequence the RNN can propagate useful gradient signal, and is one reason seq_len=10 helps the RNN more than seq_len=4 (more signal, longer reach).

### 4.5 Bayesian Interpretation

The Elman hidden state h_t serves the same conceptual role as the HMM's posterior γ_t:

| HMM | Elman RNN |
|---|---|
| γ_t = P(z_t \| x_{1:t}) — distribution over N discrete states | h_t ∈ ℝ^H — continuous deterministic summary of history |
| Updated by exact Bayes' rule via forward-backward | Updated by learned nonlinear function via gradient descent |
| Interpretable: states correspond to latent topics | Black box: no direct semantic interpretation per dimension |
| O(N²T) — CPU sequential | O(H·embed_dim·T) — GPU-parallelisable |

---

## 5. Experimental Setup

### 5.1 Hyperparameter Grid

| Hyperparameter | Values |
|---|---|
| Context window (seq_len) | 4 (short-term memory), 10 (long-term memory) |
| HMM hidden states N | 5, 15 |
| RNN hidden dimension H | 32, 64 |

Total: **8 trained models** (4 HMM + 4 RNN).

### 5.2 Metrics

**Perplexity** (lower = better):
```
Perplexity = exp(-(1/T) Σ_t log P(x_t | x_{1:t-1}))
```

**Top-5 Accuracy** — fraction of validation samples where the true next word appears in the model's top-5 predictions. Practical metric for a 5-suggestion autocomplete UI.

**Training time** — wall-clock seconds (`time.perf_counter()`).

---

## 6. Results: Full 8-Model Comparison

### 6.1 seq_len = 4

| Model | Perplexity | Top-5 Acc | Train Time |
|---|---|---|---|
| HMM  (N=5,  seq4) | 392.86 | 26.8% | 34.1 min |
| HMM  (N=15, seq4) | 325.25 | 31.2% | 50.8 min |
| RNN  (H=32, seq4) |  78.75 | 47.6% |  4.6 min |
| **RNN  (H=64, seq4)** | **63.29** | **51.4%** | **5.1 min** |

### 6.2 seq_len = 10

| Model | Perplexity | Top-5 Acc | Train Time |
|---|---|---|---|
| HMM  (N=5,  seq10) | 342.87 | 24.8% | 33.1 min |
| HMM  (N=15, seq10) | 262.22 | 28.8% | 74.1 min |
| RNN  (H=32, seq10) |  58.23 | 53.8% |  5.5 min |
| **RNN  (H=64, seq10)** | **40.27** | **58.6%** | **6.0 min** |

### 6.3 Key Observations

1. **The worst RNN (rnn_small_seq4, perplexity=78.75) beats the best HMM (hmm_large_seq10, perplexity=262.22) by 3.3×.**
2. RNN top-5 accuracy is 20–30 percentage points higher than HMM at the same seq_len.
3. HMM training takes 5–12× longer despite using CPU-only versus GPU.
4. Both architectures benefit from larger capacity (N or H), but the RNN's benefit is proportionally larger.

---

## 7. Sensitivity to Context Window (seq_len)

### 7.1 Perplexity Change: seq4 → seq10

| Model | Perplexity (seq4) | Perplexity (seq10) | Reduction |
|---|---|---|---|
| HMM (N=5)  | 392.86 | 342.87 | −12.7% |
| HMM (N=15) | 325.25 | 262.22 | −19.4% |
| RNN (H=32) |  78.75 |  58.23 | −26.1% |
| **RNN (H=64)** | **63.29** | **40.27** | **−36.4%** |

### 7.2 Top-5 Accuracy Change: seq4 → seq10

| Model | Top-5 (seq4) | Top-5 (seq10) | Change |
|---|---|---|---|
| HMM (N=5)  | 26.8% | 24.8% | **−2.0 pp** |
| HMM (N=15) | 31.2% | 28.8% | **−2.4 pp** |
| RNN (H=32) | 47.6% | 53.8% | **+6.2 pp** |
| **RNN (H=64)** | **51.4%** | **58.6%** | **+7.2 pp** |

### 7.3 Interpretation

**For the RNN**, longer context is strictly beneficial: perplexity drops 26–36% and accuracy rises 6–7 pp. The Elman hidden state h_t integrates more historical signal during training on longer sequences, and BPTT provides gradient signal across more timesteps.

**For the HMM**, the picture is nuanced. Perplexity improves by 13–19%, but top-5 accuracy *decreases* slightly (−2 pp). The structural explanation: the Markov hidden state z_t is the only channel through which history influences predictions. With 5 or 15 discrete states over a 3,002-word vocabulary, this bottleneck is the binding constraint — no amount of additional sequence length can overcome it. The modest perplexity improvement reflects better joint sequence probability estimation, not better next-word discrimination.

**Takeaway**: context window length primarily benefits architectures with continuous, high-dimensional memory (RNN). For HMMs, increasing the number of hidden states N matters far more than context window length.

---

## 8. The Unknown Token Strategy

### 8.1 Why `<UNK>` Exists

The AG News Business corpus contains ~25,000 unique word types. We cap the vocabulary at **3,000 words** — the most frequent tokens — mapping everything else to `<UNK>` (index 1). This serves three purposes:

1. **Computational tractability**: HMM emission matrix B has shape (N × V). With V=3,002 and N=15, B has 45,030 entries; with V=25,000 it would have 375,000 — an 8× increase that would make each Baum-Welch M-step prohibitively slow.
2. **Regularisation**: rare words (proper nouns appearing 1–2 times) carry almost no statistical signal and would cause overfitting.
3. **Coverage**: a 3,000-word vocabulary covers ~97–98% of word frequency mass by Zipf's law. The remaining 2–3% of tokens are rare proper nouns (specific company names, executives) with minimal predictive value.

### 8.2 Impact on HMM Predictions

With only 5–15 hidden states over 3,002 vocabulary items, the HMM emission distribution B is diffuse. `<UNK>` accumulates disproportionately high probability because it absorbs all rare-word mass during training. Without filtering, `<UNK>` surfaces as the top-1 prediction for many seeds.

### 8.3 Filtering Strategy

For both prediction and generation, `<PAD>` (index 0) and `<UNK>` (index 1) are explicitly excluded:

```python
SPECIAL_TOKEN_INDICES = {0, 1}

def filtered_predict(predict_fn, context, k):
    fetch_k = k + len(SPECIAL_TOKEN_INDICES) + 5  # over-fetch for safety
    top_idxs, probs = predict_fn(context, fetch_k)
    filtered = [(i, p) for i, p in zip(top_idxs, probs)
                if i not in SPECIAL_TOKEN_INDICES]
    return filtered[:k]
```

Reported probabilities are **raw model probabilities, not renormalised** after filtering. The probability gap is therefore an honest measure of how much mass the model assigns to unknown tokens — itself a meaningful diagnostic.

---

## 9. Performance and Scalability

### 9.1 Hardware

| Component | Specification |
|---|---|
| GPU (RNN) | NVIDIA L40S |
| CPU (HMM) | Server-class multi-core, single-threaded scipy |
| Frameworks | PyTorch 2.8 (RNN), hmmlearn 0.3.3 (HMM) |

### 9.2 Why Training Times Cannot Be Directly Compared

A naive reading — *"HMM took 74 min, RNN took 6 min"* — would be misleading as a direct algorithmic comparison. The disparity arises from a fundamental difference in parallelisability:

**Baum-Welch is inherently sequential and CPU-bound:**
- Complexity: O(N² · T · n_iter)
- hmmlearn runs single-threaded C; cannot parallelise the forward-backward recurrence without approximation (variational or particle-based methods)
- For hmm_large_seq10: 15² × 3,568,030 × 100 ≈ **80 billion operations** on one CPU core

**SGD with BPTT is GPU-parallelisable:**
- Batch matrix multiplications `W_h · X_batch` computed simultaneously across 64 sequences
- NVIDIA L40S (18,176 CUDA cores) provides 100–1000× effective speedup vs. single-threaded CPU
- PyTorch's CUDA backend is optimised precisely for this workload

**The modern engineering conclusion**: Deep learning leverages GPU hardware in a way that classical probabilistic models fundamentally cannot (without approximation). As language modeling scales to millions of sentences, this gap becomes the dominant practical consideration. At 100× the data, the RNN's training time would grow ~linearly (more batches); the HMM's would grow linearly in T but remain CPU-bound, making it days vs. hours.

**The research conclusion**: This is not a flaw in Baum-Welch. For applications requiring exact Bayesian inference, formal probabilistic reasoning, or auditable model behaviour, the HMM's mathematical transparency is valuable. For production-scale language modeling where accuracy and speed dominate, gradient-based neural models are the state of the art.

---

## 10. The Winning Model

### 10.1 Winner: `rnn_large_seq10`

| Criterion | `rnn_large_seq10` | Best HMM (`hmm_large_seq10`) | Advantage |
|---|---|---|---|
| Perplexity | **40.27** | 262.22 | **6.5× lower** |
| Top-5 Accuracy | **58.6%** | 28.8% | **+29.8 pp** |
| Training Time | **6.0 min** | 74.1 min | **12.4× faster** |

### 10.2 Five Reasons the RNN Wins

**1. Continuous high-dimensional memory.** The hidden state h_t ∈ ℝ^64 can represent exponentially more distinct "memory patterns" than HMM's z_t ∈ {1,…,15}. Financial language has hundreds of distinct syntactic and semantic patterns; 15 discrete states cannot adequately cover them.

**2. Learned dense word embeddings.** The `nn.Embedding` layer maps each of 3,002 vocabulary words to a 64-dimensional vector, learned jointly with the rest of the model. Semantically similar words cluster nearby in embedding space (*rose*, *surged*, *climbed*). The HMM treats all words as equally distinct symbols — B_{j,rose} is learned independently of B_{j,surged}.

**3. Exploits longer context more effectively.** RNN perplexity drops 36% from seq4→seq10; HMM drops only 19% and its accuracy decreases. The RNN's BPTT training shapes the recurrent weights to capture long-range patterns; the HMM's Markov constraint limits how much additional history helps.

**4. Semantic coherence in generation.** Qualitative comparison:
```
Seed: "the market is"

rnn_large_seq10  → "the market is expected to be a little"   ← grammatical, coherent
hmm_large_seq10  → "the market is prices the u of the"       ← incoherent
```
The RNN hidden state encodes syntactic structure; the HMM's discrete state collapses it.

**5. Calibrated Bayesian confidence.** The RNN's top prediction receives 9–52% probability mass. The HMM's top prediction receives 2–5%. A well-calibrated autocomplete system needs concentrated probability distributions to surface high-confidence suggestions.

### 10.3 When HMM is Still Preferable

- **Interpretability**: A and B are directly inspectable — row j of B reveals which words characterise hidden state j; A reveals topic-transition dynamics.
- **Exact probabilistic model**: provides exact joint `P(x_{1:T}, z_{1:T} | θ)`, suitable for likelihood evaluation and anomaly detection.
- **No GPU required**: deployable on CPU-only infrastructure.
- **Few parameters**: N=15 gives only 45,255 parameters — trivial to inspect and store.

---

## 11. Conclusion and Summary

### 11.1 What Was Built

A complete, modular Python pipeline that:
1. Downloads and preprocesses the AG News Business corpus (15,000 sentences)
2. Trains 4 HMM models via Baum-Welch (θ = (A,B,π)) and 4 Elman RNN models via BPTT
3. Evaluates all 8 models on perplexity and top-5 accuracy
4. Provides a CLI for next-word prediction with Bayesian confidence scores and continuous text generation

### 11.2 Synthesis

**The HMM embodies Bayesian reasoning in its purest form.** Baum-Welch is a provably optimal coordinate-ascent procedure: E-steps compute exact forward-backward posteriors; M-steps perform closed-form parameter updates. The model is interpretable and mathematically transparent. Every prediction follows directly from the probability calculus: `P(x_{T+1} | x_{1:T}) = γ_T · A · B`.

**The Elman RNN approximates Bayesian sequential reasoning with a deterministic surrogate.** Rather than a probability distribution over states, it maintains a continuous vector h_t updated by learned weights. This loses the exact probabilistic interpretation but gains enormous representational capacity. The simple equations `h_t = σ_h(W_h·x_t + U_h·h_{t-1} + b_h)` and `y_t = σ_y(W_y·h_t + b_y)` are modest in appearance but powerful in practice.

### 11.3 The Scalability Insight

The 12× wall-clock training time gap (74 min HMM vs. 6 min RNN) would widen dramatically at scale. At 100× the current corpus size, the HMM would require days on CPU while the RNN would require hours on GPU. This disparity captures the defining practical tension of modern AI: classical probabilistic models offer exactness and interpretability but scale poorly; deep learning architectures sacrifice exactness but leverage modern hardware to scale to the datasets that matter.

### 11.4 The Broader Lesson

This project demonstrates that HMMs and Elman RNNs represent two fundamentally different philosophies of sequential inference — not opponents, but complementary tools. The HMM is the ideal teaching vehicle for Bayesian latent variable models: it makes every assumption explicit (θ = (A,B,π)), every computation transparent (forward-backward), and every update principled (EM). The Elman RNN demonstrates the power of end-to-end gradient optimisation and continuous representations for real-world language tasks.

Together, they map the spectrum from principled Bayesian inference to empirical deep learning — both essential to a complete understanding of modern data science.

### 11.5 Limitations and Future Work

- **LSTM/GRU**: gated recurrent units partially solve the vanishing gradient problem and would likely further improve long-context performance.
- **Subword tokenisation (BPE)**: would eliminate `<UNK>` and handle rare financial terminology.
- **Beam search**: replace greedy generation with beam search for more globally coherent continuations.
- **Transformer comparison**: multi-head self-attention would provide a third reference point at the current state of the art.
- **Variational HMM**: replacing exact Baum-Welch with variational EM would allow N to scale into the hundreds, partially closing the capacity gap with the RNN.

---

## 12. References

1. Baum, L. E., Petrie, T., Soules, G., & Weiss, N. (1970). *A maximization technique occurring in the statistical analysis of probabilistic functions of Markov chains.* The Annals of Mathematical Statistics, 41(1), 164–171.
2. Elman, J. L. (1990). *Finding structure in time.* Cognitive Science, 14(2), 179–211.
3. Rabiner, L. R. (1989). *A tutorial on hidden Markov models and selected applications in speech recognition.* Proceedings of the IEEE, 77(2), 257–286.
4. Hochreiter, S., & Schmidhuber, J. (1997). *Long short-term memory.* Neural Computation, 9(8), 1735–1780.
5. Dempster, A. P., Laird, N. M., & Rubin, D. B. (1977). *Maximum likelihood from incomplete data via the EM algorithm.* Journal of the Royal Statistical Society: Series B, 39(1), 1–22.
6. Bengio, Y., Ducharme, R., Vincent, P., & Janvin, C. (2003). *A neural probabilistic language model.* Journal of Machine Learning Research, 3, 1137–1155.
7. Zhang, X., Zhao, J., & LeCun, Y. (2015). *Character-level convolutional networks for text classification.* Advances in Neural Information Processing Systems, 28.

---

*Corpus: AG News Business, 15,000 sentences | Models: 8 trained (4 HMM + 4 RNN)*
*Source: `src/` | Models: `results/` | Metrics: `results/metrics.json`*

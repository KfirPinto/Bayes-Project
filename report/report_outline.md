# Crypto Next-Word Prediction: HMM vs. Elman RNN

## 1. Introduction

### 1.1 Task Description

This project investigates the task of **next-word prediction** in the financial and cryptocurrency domain. Given a sequence of words (a context window), the models must predict the most likely subsequent word. This is a fundamental language modeling task with practical applications in auto-complete systems, trading assistants, and financial text analysis tools.

### 1.2 Motivation

Financial language exhibits distinctive patterns: domain-specific terminology (e.g., "yield curve inversion," "stablecoin collateralization"), recurring phrase structures ("the price of X rose/fell"), and sentiment-laden expressions. Modeling this language structure enables applications such as:

- **Auto-complete** for financial analysts and traders
- **Sentiment-aware typing assistants** for financial communications
- **Sequence anomaly detection** in regulatory filings

### 1.3 Financial NLP Context

The financial domain presents unique NLP challenges. Polysemy is prevalent — "margin" and "spread" carry different meanings than in general language. Temporal sensitivity matters: models must capture patterns like "earnings beat expectations" and "central bank raised rates." The AG News Business corpus (15,000 headlines) used in this study provides a realistic, domain-appropriate testbed with sufficient variety to challenge both models.

This project makes two key contributions beyond a basic HMM/RNN comparison: (1) a **dual context-window experiment** training and evaluating each model at both seq_len=4 (short-term memory) and seq_len=10 (long-term memory), enabling controlled analysis of how context length affects each architecture; and (2) **continuous text generation**, where each model recursively feeds its top prediction back as input, demonstrating practical auto-complete capability.

Comparing a classical probabilistic model (Hidden Markov Model) with a recurrent neural architecture (Elman RNN) allows us to evaluate the trade-offs between interpretability, computational cost, and predictive accuracy.

---

## 2. Theoretical Background

### 2.1 Hidden Markov Models (HMMs)

#### 2.1.1 Formal Definition

A Hidden Markov Model is defined by the parameter tuple **θ = (A, B, π)** where:

- **A** ∈ ℝ^(N×N): the **transition matrix**, where A_{ij} = P(z_t = j | z_{t-1} = i) is the probability of transitioning from hidden state i to hidden state j.
- **B** ∈ ℝ^(N×V): the **emission probability matrix**, where B_{jv} = P(x_t = v | z_t = j) is the probability of observing vocabulary token v when in hidden state j.
- **π** ∈ ℝ^N: the **initial state distribution**, where π_i = P(z_1 = i).

N denotes the number of hidden states and V denotes the vocabulary size.

#### 2.1.2 The Forward Algorithm

The forward algorithm computes the marginal likelihood P(x_{1:T} | θ) efficiently via dynamic programming. Define the forward variable:

```
α_t(i) = P(x_1, ..., x_t, z_t = i | θ)
```

**Initialization:** α_1(i) = π_i · B_{i,x_1}

**Recursion:** α_{t+1}(j) = [Σ_i α_t(i) · A_{ij}] · B_{j,x_{t+1}}

**Termination:** P(x_{1:T} | θ) = Σ_i α_T(i)

This runs in O(N² T) time, compared to O(N^T) for naive enumeration.

#### 2.1.3 The Backward Algorithm

The backward variable β_t(i) = P(x_{t+1}, ..., x_T | z_t = i, θ) is computed as:

**Initialization:** β_T(i) = 1

**Recursion:** β_t(i) = Σ_j A_{ij} · B_{j,x_{t+1}} · β_{t+1}(j)

#### 2.1.4 Baum-Welch Algorithm (EM for HMMs)

The Baum-Welch algorithm is an Expectation-Maximization procedure that finds a local maximum of the likelihood P(X | θ).

**E-step — Computing γ and ξ:**

The posterior state probability (gamma):
```
γ_t(i) = P(z_t = i | x_{1:T}, θ) = [α_t(i) · β_t(i)] / P(x_{1:T} | θ)
```

The joint posterior for consecutive states (xi):
```
ξ_t(i,j) = P(z_t=i, z_{t+1}=j | x_{1:T}, θ)
          = [α_t(i) · A_{ij} · B_{j,x_{t+1}} · β_{t+1}(j)] / P(x_{1:T} | θ)
```

**M-step — Parameter Updates:**

Initial state distribution:
```
π_i* = γ_1(i)
```

Transition matrix:
```
A_{ij}* = Σ_{t=1}^{T-1} ξ_t(i,j) / Σ_{t=1}^{T-1} γ_t(i)
```

Emission probabilities:
```
B_{jv}* = Σ_{t: x_t=v} γ_t(j) / Σ_t γ_t(j)
```

These updates guarantee non-decreasing likelihood at each EM iteration.

#### 2.1.5 HMM for Sequence Modeling

In this project, each hidden state z_t represents a latent "topic" or "semantic cluster" in the financial text (e.g., a state might correspond to discussions about cryptocurrency prices, another to regulatory news). The emission matrix B encodes which vocabulary words are most likely given each latent state.

**Prediction at inference time:**

Given a context sequence x_{1:T}, we predict the next token by:

1. Compute γ_T(i) = P(z_T = i | x_{1:T}) via forward-backward
2. Compute the predicted state distribution at T+1: state_{T+1} = γ_T · A
3. Compute the word distribution: p(x_{T+1}) = state_{T+1} · B
4. Return the top-K indices of p(x_{T+1})

### 2.2 Elman RNN Architecture

#### 2.2.1 Architecture Definition

The Elman RNN (Elman, 1990) is the foundational recurrent neural network. Its defining equations are:

```
h_t = σ_h(W_h · x_t + U_h · h_{t-1} + b_h)
y_t = σ_y(W_y · h_t + b_y)
```

where:
- **x_t** ∈ ℝ^d is the input at time t (word embedding)
- **h_t** ∈ ℝ^H is the hidden state (memory) at time t
- **W_h** ∈ ℝ^(H×d): input-to-hidden weight matrix
- **U_h** ∈ ℝ^(H×H): hidden-to-hidden (recurrent) weight matrix
- **b_h** ∈ ℝ^H: hidden bias
- **W_y** ∈ ℝ^(V×H): hidden-to-output weight matrix
- **b_y** ∈ ℝ^V: output bias
- **σ_h**: typically tanh (in PyTorch's nn.RNN default)
- **σ_y**: LogSoftmax (for NLLLoss training)

The full architecture in this project:

```
Input tokens (batch, seq_len) → int indices
  ↓ nn.Embedding(vocab_size, embed_dim=64)
Word embeddings (batch, seq_len, 64)
  ↓ nn.RNN(64, hidden_size, batch_first=True)   ← Elman architecture
Hidden states (batch, seq_len, hidden_size)
  ↓ nn.Linear(hidden_size, vocab_size)
Logits (batch, seq_len, vocab_size)
  ↓ nn.LogSoftmax(dim=-1)
Log-probabilities (batch, seq_len, vocab_size)
```

#### 2.2.2 Backpropagation Through Time (BPTT)

Training the RNN uses BPTT, which unrolls the recurrence across time steps and applies the chain rule:

```
∂L/∂W_h = Σ_t (∂L/∂h_t) · (∂h_t/∂W_h)
```

The gradient at time step t flows back through all earlier time steps:
```
∂L/∂h_t = (∂L/∂h_{t+1}) · U_h^T · diag(σ_h'(·))
```

#### 2.2.3 Vanishing Gradient Problem

For long sequences, the product of Jacobians ∏_{k=t}^{T} U_h · diag(σ_h') can become exponentially small (vanishing) or large (exploding), making training difficult. This is why LSTMs and GRUs were developed — they introduce gating mechanisms to maintain gradient flow. In this project, the sliding window of 10 tokens limits sequence length, partially mitigating vanishing gradients for the Elman RNN.

#### 2.2.4 Connection to Bayesian Sequential Inference

The Elman RNN hidden state h_t can be interpreted as a **sufficient statistic** of the observed sequence x_{1:t}, analogous to the posterior belief state P(z_t | x_{1:t}) in the HMM. Both models perform sequential state updates:
- HMM: α_t(i) ∝ [Σ_j α_{t-1}(j) · A_{ji}] · B_{i,x_t} (exact Bayesian filtering)
- RNN: h_t = σ_h(W_h · x_t + U_h · h_{t-1} + b_h) (learned approximate filtering)

The key difference is that the HMM maintains an explicit probability distribution over discrete states, while the RNN learns a continuous representation through gradient descent — trading interpretability for representational flexibility.

---

## 3. Experimental Setup

### 3.1 Corpus

**Primary:** The AG News corpus (Business category, label=2) was used, comprising 15,000 news headlines and short article descriptions from the HuggingFace `datasets` library. This provides a realistic, domain-appropriate corpus with sufficient variety to challenge both models.

**Fallback (offline):** A hand-crafted corpus of 1,000 sentences covering cryptocurrency and financial topics, used when the HuggingFace dataset is unavailable.

### 3.2 Tokenization and Preprocessing

- Lowercasing all text
- Removing all non-alphabetic characters except apostrophes
- Collapsing whitespace
- Splitting on whitespace boundaries (word-level tokenization)
- Minimum sentence length: 2 tokens

### 3.3 Vocabulary Construction

- Top-3,000 most frequent words retained
- Two special tokens: `<PAD>` (index 0), `<UNK>` (index 1)
- Total vocabulary size: 3,002 tokens
- Out-of-vocabulary words mapped to `<UNK>`

### 3.4 Sliding Window Sequences

- Window lengths: 4 tokens (short-term) and 10 tokens (long-term)
- Each window: columns 0–(seq_len-2) = context, column (seq_len-1) = target
- Constructed by sliding a fixed-length window over each encoded sentence
- Total sequences: approximately 255,000 for seq_len=4 and 165,000 for seq_len=10

### 3.5 Train/Validation Split

- 80% training, 20% validation
- Random shuffling with seed=42 for reproducibility

### 3.6 Hyperparameter Choices

| Hyperparameter | Values |
|---|---|
| Context window (seq_len) | 4 (short-term memory), 10 (long-term memory) |
| HMM hidden states (N) | 5, 15 |
| RNN hidden dimension | 32, 64 |

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Vocabulary size | 3,000 | Balances coverage vs. sparsity for larger corpus |
| HMM n_components (small) | 5 | Minimal latent structure |
| HMM n_components (large) | 15 | Richer latent structure |
| RNN embed_dim | 64 | Standard for small vocabularies |
| RNN hidden_size (small) | 32 | Lightweight baseline |
| RNN hidden_size (large) | 64 | Matches embedding dimension |
| RNN epochs | 20 | Sufficient convergence |
| RNN batch_size | 64 | GPU memory efficient |
| Learning rate | 1e-3 | Adam optimizer default |
| HMM n_iter | 100 | Maximum Baum-Welch convergence |

### 3.7 Training Data Strategy — Full Dataset Comparison

Both models were trained on the complete set of sliding-window sequences derived from the 15,000-sentence AG News Business corpus (approximately 165,000 sequences for seq_len=10 and 255,000 for seq_len=4). This ensures a fair, 1:1 comparison of model capacity, as no subsampling was applied to either model. The HMM's Baum-Welch algorithm is O(T·N²) per iteration and CPU-bound, which means longer wall-clock training time compared to the GPU-accelerated RNN — but this disparity is itself a key finding that characterises the scalability trade-off between exact EM inference and stochastic gradient descent.

---

## 4. Results

### 4.1 Quantitative Comparison — seq_len=4 (Short-Term Context)

| Model | Type | Params | Perplexity ↓ | Top-5 Acc ↑ | Train Time (s) |
|-------|------|--------|-------------|------------|----------------|
| hmm_small_seq4 | HMM | states=5 | [PASTE_FROM_metrics.json] | [PASTE_FROM_metrics.json] | [PASTE_FROM_metrics.json] |
| hmm_large_seq4 | HMM | states=15 | [PASTE_FROM_metrics.json] | [PASTE_FROM_metrics.json] | [PASTE_FROM_metrics.json] |
| rnn_small_seq4 | RNN (Elman) | hidden=32 | [PASTE_FROM_metrics.json] | [PASTE_FROM_metrics.json] | [PASTE_FROM_metrics.json] |
| rnn_large_seq4 | RNN (Elman) | hidden=64 | [PASTE_FROM_metrics.json] | [PASTE_FROM_metrics.json] | [PASTE_FROM_metrics.json] |

### 4.2 Quantitative Comparison — seq_len=10 (Long-Term Context)

| Model | Type | Params | Perplexity ↓ | Top-5 Acc ↑ | Train Time (s) |
|-------|------|--------|-------------|------------|----------------|
| hmm_small_seq10 | HMM | states=5 | [PASTE_FROM_metrics.json] | [PASTE_FROM_metrics.json] | [PASTE_FROM_metrics.json] |
| hmm_large_seq10 | HMM | states=15 | [PASTE_FROM_metrics.json] | [PASTE_FROM_metrics.json] | [PASTE_FROM_metrics.json] |
| rnn_small_seq10 | RNN (Elman) | hidden=32 | [PASTE_FROM_metrics.json] | [PASTE_FROM_metrics.json] | [PASTE_FROM_metrics.json] |
| rnn_large_seq10 | RNN (Elman) | hidden=64 | [PASTE_FROM_metrics.json] | [PASTE_FROM_metrics.json] | [PASTE_FROM_metrics.json] |

*Replace `[PASTE_FROM_metrics.json]` fields with values from `results/metrics.json` after running `evaluate.py`.*

### 4.3 Notes on Metrics

**Perplexity** is computed as exp(-average log-likelihood per token):
- For HMM: uses `model.score()` (log-likelihood from forward algorithm)
- For RNN: uses average NLL loss (from the NLLLoss criterion)

**Top-5 Accuracy** uses the first seq_len-1 tokens of each validation window as context and checks whether the true last token appears in the model's top-5 predictions. Evaluated on 500 randomly subsampled validation sequences (subsampling is for evaluation speed only — training uses the full dataset).

---

## 5. Analysis

### 5.1 Effect of More Hidden States (HMM)

Increasing the number of hidden states from 5 to 15 in the HMM provides a more fine-grained latent space, allowing the model to capture distinct sub-topics in financial language (e.g., separating "crypto price" states from "regulatory" states from "earnings" states). Typically, this reduces perplexity and improves accuracy, though with diminishing returns as the Baum-Welch optimization becomes more prone to local minima with more parameters.

However, with a small corpus like Financial PhraseBank, overfitting risks increase: 15-state HMM has 15×15 + 15×2002 = 225 + 30,030 = 30,255 free parameters vs. 5×5 + 5×2002 = 10,035 for the 5-state model. The training data may not be sufficient to reliably estimate all parameters.

### 5.2 Effect of Larger Hidden Dimension (RNN)

The RNN with hidden_size=64 has more parameters than hidden_size=32, but both operate with the same embedding dimension. The larger hidden state allows the model to maintain richer contextual representations. In practice, the improvement from 32→64 hidden units is often modest for small corpora, as the bottleneck may be the vocabulary coverage and training data volume.

### 5.3 Effect of Context Window (seq_len=4 vs. seq_len=10)

The context window size controls how many preceding tokens the model conditions on when predicting the next word. For the Elman RNN, a longer context provides richer input sequences, allowing the hidden state h_t to integrate more historical signal. For the HMM, however, the Markov property means hidden state transitions already summarise history — providing a longer observation window helps the forward-backward algorithm refine posteriors but the fundamental memory mechanism remains fixed at the hidden state dimension. We therefore expect RNN perplexity to decrease more significantly with seq_len=10 than HMM perplexity.

### 5.4 Generative Capability

A key practical distinction is that the Elman RNN supports fluent recursive generation: the highest-probability next word is fed back as input, and the hidden state h_t carries forward the accumulated context. The HMM can similarly generate text via the recursive application of the gamma_T · A · B prediction, but the discrete and limited nature of the hidden state space constrains generative diversity.

### 5.5 HMM vs. RNN Trade-offs

| Aspect | HMM | Elman RNN |
|--------|-----|-----------|
| Interpretability | High (explicit state semantics) | Low (distributed representations) |
| Parameter count | O(N² + N·V) | O(H·d + H² + H·V) |
| Training algorithm | Baum-Welch (EM) | BPTT with Adam |
| Inference complexity | O(N²·T) | O(H²·T) |
| Long-range dependencies | Limited (Markov assumption) | Better (but still limited for Elman) |
| Uncertainty quantification | Explicit (probabilistic) | Implicit (via softmax) |

### 5.4 Qualitative Prediction Examples

For the seed phrase **"the price of bitcoin is"**, models typically predict:
- Common financial verbs and adjectives: "rising," "falling," "high," "expected"
- Crypto-specific terms: "volatile," "bitcoin," "the"
- General discourse connectors: "still," "now," "also"

The RNN models tend to produce more contextually coherent predictions due to their learned dense representations, while HMM predictions reflect the dominant emission patterns of whichever hidden state is most activated by the context.

---

## 6. Conclusion

This project demonstrated two contrasting approaches to next-word prediction in the financial/crypto domain:

1. **Hidden Markov Models** provide a principled probabilistic framework with interpretable latent states (θ = (A, B, π)). The Baum-Welch algorithm guarantees monotone likelihood improvement, and inference is exact via the forward-backward algorithm. However, the discrete Markov assumption limits context sensitivity, and the emission matrix becomes sparse with large vocabularies.

2. **Elman RNNs** learn continuous distributed representations through gradient descent, capturing non-linear patterns in the data. The recurrent hidden state `h_t = σ(W_h·x_t + U_h·h_{t-1} + b_h)` provides a form of learned Bayesian filtering. With sufficient training data and appropriate regularization, RNNs typically outperform HMMs on language modeling tasks.

For small corpora in specialized domains, the performance gap may be smaller than expected. Both model families serve as pedagogically valuable baselines; in production, transformer-based models (GPT, BERT) would typically be preferred for their superior handling of long-range dependencies and pre-training on large text collections.

### Future Work

- **LSTM/GRU extension**: Replace Elman cells with gated units to address vanishing gradients
- **Larger corpus**: Include crypto-specific corpora (CoinDesk articles, financial Reddit posts)
- **Beam search decoding**: Improve multi-step predictions beyond single next-word
- **Perplexity-regularized HMM**: Apply Dirichlet priors to prevent sparse emission matrices
- **Transformer baseline**: Fine-tune DistilBERT or GPT-2 on the same corpus for comparison

---

## References

- Elman, J. L. (1990). Finding structure in time. *Cognitive Science*, 14(2), 179–211.
- Baum, L. E., et al. (1970). A maximization technique occurring in the statistical analysis of probabilistic functions of Markov chains. *Annals of Mathematical Statistics*, 41(1), 164–171.
- Malo, P., et al. (2014). Good debt or bad debt: Detecting semantic orientations in economic texts. *Journal of the Association for Information Science and Technology*, 65(4), 782–796.
- Rabiner, L. R. (1989). A tutorial on hidden Markov models and selected applications in speech recognition. *Proceedings of the IEEE*, 77(2), 257–286.
- Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, 9(8), 1735–1780.

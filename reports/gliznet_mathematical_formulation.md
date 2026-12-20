# GliZNet: Mathematical Formulation and Architecture

## Abstract

GliZNet (Generalized Label-Informed Zero-Shot Network) is a novel architecture for zero-shot text classification that leverages label semantics through a carefully designed sequence construction, a label aggregator with cross-attention, and a multi-objective loss function combining one-vs-negatives softmax ranking, label repulsion, focal loss, cosine alignment regularisation, and training-only boundary-window label reconstruction. This document provides a comprehensive mathematical formulation of the model, detailing how each component contributes to the overall effectiveness. Model architecture lives in `gliznet`; the training objective and trainer live in `train_gliznet`.

---

## 1. Problem Formulation

### 1.1 Zero-Shot Classification Task

Given:

- A text sample $x$ (e.g., a sentence or document)
- A set of candidate labels $\mathcal{L} = \{l_1, l_2, \ldots, l_K\}$ where each $l_i$ is a text string
- No training examples for the specific labels at test time

Objective: Predict a subset $\mathcal{Y} \subseteq \mathcal{L}$ of labels that apply to $x$.

This is a multi-label classification problem where the model must:

1. Understand the semantic content of both text and labels
2. Compute compatibility scores between text and each label
3. Make independent binary decisions for each label

---

## 2. Input Representation and Tokenization

### 2.1 Sequence Construction

GliZNet employs a unified sequence that embeds both text and label information:

$$
\text{seq} = [\text{CLS}] \oplus T_x \oplus [\text{SEP}] \oplus T_{l_1} \oplus [\text{LAB}] \oplus T_{l_2} \oplus [\text{LAB}] \oplus \cdots \oplus T_{l_K} \oplus [\text{LAB}]
$$

where:

- $T_x = [t_1^x, t_2^x, \ldots, t_{n_x}^x]$ are tokenized text tokens
- $T_{l_i} = [t_1^{l_i}, t_2^{l_i}, \ldots, t_{n_{l_i}}^{l_i}]$ are tokenized label tokens
- $[\text{CLS}]$, $[\text{SEP}]$, $[\text{LAB}]$ are special tokens
- $\oplus$ denotes concatenation

**Key Innovation**: Unlike cross-encoder approaches that create separate sequences for each (text, label) pair, GliZNet processes all labels simultaneously in a single forward pass, enabling:

- Linear computational complexity in the number of labels: $\mathcal{O}(K)$ instead of $\mathcal{O}(K^2)$
- Rich contextual interactions between all labels within the same encoding

### 2.2 Label Mask (lmask)

A parallel mask sequence $\mathbf{m} \in \mathbb{N}^L$ is constructed where $L$ is the total sequence length:

$$
m_i = \begin{cases}
0 & \text{if position } i \text{ is text, special token, or } [\text{LAB}] \\
j & \text{if position } i \text{ belongs to label } l_j, \, j \in \{1, \ldots, K\}
\end{cases}
$$

This mask enables:

- Efficient identification of tokens belonging to each label
- Label-specific pooling operations
- Gradient flow control during backpropagation

---

## 3. Backbone Encoding

### 3.1 Transformer Encoder

The input sequence is processed by a pretrained transformer backbone $\mathcal{F}_{\text{backbone}}$:

$$
\mathbf{H} = \mathcal{F}_{\text{backbone}}(\text{seq}) \in \mathbb{R}^{L \times d_h}
$$

where:

- $\mathbf{H} = [\mathbf{h}_1, \mathbf{h}_2, \ldots, \mathbf{h}_L]$ is the sequence of hidden states
- $d_h$ is the hidden dimension of the backbone (e.g., 768 for BERT-base)
- Each $\mathbf{h}_i \in \mathbb{R}^{d_h}$ is the contextualized representation at position $i$

**Critical Property**: Due to self-attention, each hidden state $\mathbf{h}_i$ contains information about the entire sequence, including:

- Bidirectional text context
- All label semantics
- Cross-modal (text-label) interactions

---

## 4. Representation Space

GliZNet uses backbone hidden states with L2 normalisation but without a learned projection layer. All hidden states are unit-normalised before downstream operations:

$$
\mathbf{z}_i = \frac{\mathbf{h}_i}{\|\mathbf{h}_i\|_2} \in \mathbb{R}^{d_h}
$$

This normalisation stabilises the cross-attention scores and constrains the input magnitude to the bilinear scorer. Note that subsequent operations (dropout during training, fused projections in `LabelContextAttention`) alter the exact norm of label representations; when label enrichment is enabled, the enriched label embeddings are L2-normalised again after the cooperative attention residual update.

A configurable dropout is applied within the `LabelAggregator` after extracting label token representations, as a regulariser during training.

---

## 5. Label Representation Aggregation

### 5.1 [LAB] Token Embedding

The hidden state of the $[\text{LAB}]$ separator token that terminates each label span is used as the label representation:

$$
\mathbf{e}_j^{\text{label}} = \mathbf{z}_{i_j} \quad \text{where } i_j \text{ is the position of } [\text{LAB}] \text{ after label } j
$$

**Properties**:

- Single token per label — no pooling overhead
- The $[\text{LAB}]$ token has attended to all preceding label tokens via self-attention, compressing their semantics into one vector
- Dropout applied after extraction as regularisation during training

---

## 6. Label-Conditioned Text Representation

### 6.1 Motivation

Traditional approaches use the $[\text{CLS}]$ token as a global text representation:

$$
\mathbf{e}^{\text{text}} = \mathbf{z}_{\text{CLS}}^{\text{text}}
$$

**Limitation**: A single fixed vector may not optimally match different labels. For instance:

- Label "sports" should focus on sport-related words in the text
- Label "politics" should focus on political terms

GliZNet instead computes a **unique text representation for each label** via cross-attention, where the label embedding serves as the query and text tokens are keys/values.

### 6.2 Cross-Attention Primitive: `TextPool(Q, H, mask)`

All text pooling in GliZNet uses the same operation. Given a set of query vectors $\mathbf{Q} \in \mathbb{R}^{B \times K \times d_h}$ (one per label) and the text hidden states $\mathbf{H} \in \mathbb{R}^{B \times L \times d_h}$:

**Step 1 — Scaled dot-product scores** with learnable temperature:

$$
s_{b,j,i} = \tau_{\text{attn}} \cdot \langle \mathbf{q}_{b,j},\; \mathbf{z}_i \rangle
$$

where $\tau_{\text{attn}} = \exp(\log \sqrt{d_h})$ is a learnable scalar (initialised to $\sqrt{d_h}$). Text token keys $\mathbf{z}_i$ are L2-normalised (§4). Label queries $\mathbf{q}_{b,j}$ come from $[\text{LAB}]$ token embeddings processed through dropout and optionally through `LabelContextAttention`, so their norm is controlled but not strictly 1.

**Step 2 — Masking** to restrict attention to text positions only:

$$
\tilde{s}_{b,j,i} = \begin{cases}
s_{b,j,i} & \text{if } i \in \mathcal{T}_{\text{text}}^{(b)} \\
-\infty & \text{otherwise}
\end{cases}
$$

where $\mathcal{T}_{\text{text}}^{(b)}$ is the set of text token positions for sample $b$: positions where $m_i = 0$ (not a label-word token), attention mask is 1 (not padding), and the token is not the $[\text{LAB}]$ separator. Formally:

$$
\mathcal{T}_{\text{text}}^{(b)} = \{\,i \mid m_i^{(b)} = 0 \;\wedge\; \text{attn\_mask}_i^{(b)} = 1 \;\wedge\; \text{id}_i^{(b)} \neq \text{id}_{[\text{LAB}]}\,\}
$$

**Step 3 — Softmax normalisation**:

$$
\alpha_{b,j,i} = \frac{\exp(\tilde{s}_{b,j,i})}{\sum_{i' \in \mathcal{T}_{\text{text}}^{(b)}} \exp(\tilde{s}_{b,j,i'})}
$$

**Step 4 — Weighted aggregation**:

$$
\text{TextPool}(\mathbf{Q}, \mathbf{H}, \text{mask})_{b,j} = \sum_{i \in \mathcal{T}_{\text{text}}^{(b)}} \alpha_{b,j,i} \cdot \mathbf{z}_i
$$

**Vectorized form** (batched matrix multiplication):

$$
\text{TextPool}(\mathbf{Q}, \mathbf{H}, \text{mask}) = \text{softmax}\!\left(\tau_{\text{attn}} \cdot \mathbf{Q}\,\mathbf{H}^T \odot \text{mask}\right) \mathbf{H}
$$

This primitive is called once (without enrichment) or twice (with enrichment) — see below.

### 6.3 Full Pipeline

The pipeline depends on whether label enrichment is enabled (`enrich_labels=True` in the released models; the configuration default is `False`):

#### Without enrichment (single pass):

$$
\mathbf{e}_{b,j}^{\text{text}} = \text{TextPool}(\mathbf{E}^{\text{label}},\; \mathbf{H},\; \text{mask})_{b,j}
$$

Each raw label embedding directly queries the text. Done.

#### With enrichment (two passes — current model):

**Pass 1** — Each label independently pools text to get initial evidence:

$$
\mathbf{e}_{b,j}^{\text{text}(1)} = \text{TextPool}(\mathbf{E}^{\text{label}},\; \mathbf{H},\; \text{mask})_{b,j}
$$

**Fusion** — Concatenate each label with its text evidence and project to $d_h$:

$$
\mathbf{f}_{b,j} = \mathbf{W}_{\text{fuse}} [\mathbf{e}_{b,j}^{\text{label}} \| \mathbf{e}_{b,j}^{\text{text}(1)}] + \mathbf{b}_{\text{fuse}}, \quad \mathbf{W}_{\text{fuse}} \in \mathbb{R}^{d_h \times 2d_h}
$$

**Cooperative label attention** — Labels attend to each other's fused context (8-head MHA with residual + L2 normalisation):

$$
\tilde{\mathbf{E}}^{\text{label}} = \frac{\mathbf{E}^{\text{label}} + \text{MHA}(Q{=}\mathbf{E}^{\text{label}},\, K{=}\mathbf{F},\, V{=}\mathbf{F})}{\left\|\mathbf{E}^{\text{label}} + \text{MHA}(Q{=}\mathbf{E}^{\text{label}},\, K{=}\mathbf{F},\, V{=}\mathbf{F})\right\|_2}
$$

where $\mathbf{F} = [\mathbf{f}_{b,1}, \ldots, \mathbf{f}_{b,K}]$. A padding mask excludes invalid label positions.

**Pass 2** — The enriched labels re-query text with updated semantics:

$$
\mathbf{e}_{b,j}^{\text{text}} = \text{TextPool}(\tilde{\mathbf{E}}^{\text{label}},\; \mathbf{H},\; \text{mask})_{b,j}
$$

Only Pass 2's output is used for scoring. The enriched embeddings $\tilde{\mathbf{e}}_{b,j}^{\text{label}}$ are also used as the label representation for the bilinear scorer.

**Why two passes?** After Pass 1, label $i$ knows what text evidence label $j$ found (via the fused context in MHA). This lets labels cooperatively route their attention — e.g., if "sports" already claims athletic terms in Pass 1, "competition" can shift focus to other relevant tokens in Pass 2.

---

## 7. Similarity Computation

### 7.1 Similarity Metrics

For each (text, label) pair $(b, j)$, compute a similarity score:

$$
\text{sim}_{b,j} = f_{\text{sim}}(\mathbf{e}_{b,j}^{\text{text}}, \mathbf{e}_{b,j}^{\text{label}})
$$

GliZNet supports two similarity functions:

#### **7.1.1 Bilinear (Recommended — Current)**

$$
\text{sim}_{b,j} = (\mathbf{e}_{b,j}^{\text{text}})^T \mathbf{W}_{\text{bilinear}} \mathbf{e}_{b,j}^{\text{label}} + b_{\text{bilinear}}
$$

where $\mathbf{W}_{\text{bilinear}} \in \mathbb{R}^{d_h \times d_h}$ is a learned interaction matrix and $b_{\text{bilinear}}$ is a scalar bias.

Implemented as `nn.Bilinear(d_h, d_h, 1)`. The bilinear form learns asymmetric directional interactions: which dimensions of the text representation should respond to which dimensions of the label representation.

**Why bilinear?**

- Most expressive: captures cross-space interactions that cosine or dot product cannot
- Learns which dimensions of the text representation should interact with which dimensions of the label representation

#### **7.1.2 Cosine Similarity (Alternative)**

$$
\text{sim}_{b,j} = \tau \cdot \frac{\langle \mathbf{e}_{b,j}^{\text{text}}, \mathbf{e}_{b,j}^{\text{label}} \rangle}{\|\mathbf{e}_{b,j}^{\text{text}}\|_2 \cdot \|\mathbf{e}_{b,j}^{\text{label}}\|_2}
$$

where $\tau = \exp(\log \tau_0)$ is a learnable temperature (initialized to $1/0.07 \approx 14.3$, clamped to 100). The explicit L2-normalisation inside `CosineScoring` normalises the inputs onto the unit sphere regardless of upstream transformations.

**Trade-offs**:

- **Bilinear** *(current, recommended)*: Most expressive; learns a cross-space interaction matrix $\mathbf{W} \in \mathbb{R}^{d_h \times d_h}$; ~$d_h^2$ additional parameters
- **Cosine**: Robust, interpretable, fewer parameters (only 1 learnable scalar); constrains scores to $[-\tau, \tau]$

---

## 8. Loss Function: Multi-Objective Optimization

GliZNet's loss is a weighted combination of five complementary objectives:

$$
\mathcal{L}_{\text{total}} = \lambda_{\text{softmax}} \mathcal{L}_{\text{softmax}} + \lambda_{\text{repulsion}} \mathcal{L}_{\text{repulsion}} + \lambda_{\text{focal}} \mathcal{L}_{\text{focal}} + \lambda_{\text{alignment}} \mathcal{L}_{\text{alignment}} + \lambda_{\text{reconstruction}} \mathcal{L}_{\text{reconstruction}}
$$

where $\lambda_{\text{softmax}} = 0.8$, $\lambda_{\text{repulsion}} = 0.4$, $\lambda_{\text{focal}} = 1.2$, $\lambda_{\text{alignment}} = 0.2$, and $\lambda_{\text{reconstruction}} = 0.003$ are hyperparameters.

### 8.1 One-vs-Negatives Softmax Loss (Primary Objective)

#### **8.1.1 Formulation**

For each sample $b$, let:

- $\mathcal{P}_b = \{j \mid y_{b,j} = 1\}$ be the set of positive (ground truth) labels
- $\mathcal{N}_b = \{j \mid y_{b,j} = 0,\, \text{valid}\}$ be the valid negative labels

For each positive $p \in \mathcal{P}_b$, the loss is the cross-entropy of that positive against all negatives, with an optional additive margin $m \geq 0$ on the negatives (currently $m = 0.25$):

$$
\ell_{b,p} = \log\!\left(\exp(\text{sim}_{b,p}) + \sum_{n \in \mathcal{N}_b} \exp(\text{sim}_{b,n} + m)\right) - \text{sim}_{b,p}
$$

Positives **do not appear** in each other's denominator. The full loss averages over positives per sample, then over samples:

$$
\mathcal{L}_{\text{softmax}} = \frac{1}{|\mathcal{B}^+|} \sum_{b \in \mathcal{B}^+} \frac{1}{|\mathcal{P}_b|} \sum_{p \in \mathcal{P}_b} \ell_{b,p}
$$

where $\mathcal{B}^+ = \{b \mid |\mathcal{P}_b| > 0\}$.

#### **8.1.2 Intuition**

- **No positive competition**: Under a global softmax, positive labels compete with each other because probabilities must sum to 1. Here each positive is evaluated solely against the negatives.
- **Additive margin**: $+m$ on negative logits forces the model to maintain a gap of at least $m$ before the loss saturates, preventing lazy boundaries when the negative pool is small.
- **Numerical stability**: Implemented as $\text{logsumexp}([\text{sim}_{b,p},\; \text{neg\_lse}]) - \text{sim}_{b,p}$, where $\text{neg\_lse} = \log \sum_{n} \exp(\text{sim}_{b,n} + m)$.

> **Note**: This is *not* Supervised Contrastive Loss (SupCon/InfoNCE). It operates on per-sample classification logits, not on embedding views, and has no contrastive pairs or anchor structure.

### 8.2 Label Repulsion Loss (Per-Sample VICReg)

#### **8.2.1 Motivation**

Without constraints, the label embeddings within a sample might collapse to a single point:

$$
\mathbf{e}_{b,1}^{\text{label}} \approx \mathbf{e}_{b,2}^{\text{label}} \approx \cdots \approx \mathbf{e}_{b,K}^{\text{label}}
$$

This representation collapse destroys discriminative power. However, label embeddings are **contextual** (they depend on the text via cross-attention), so global repulsion across different samples would be incorrect — the same label should be free to have different embeddings in different text contexts.

GliZNet uses a per-sample VICReg-style regularisation (Bardes et al., ICLR 2022) that operates **within each sample independently**, computing variance and covariance terms over that sample's label embeddings only.

#### **8.2.2 Directional Normalisation**

Label embeddings are L2-normalised with **detached magnitude** so that the loss operates in directional space only (the gradient flows through the direction, not the scale):

$$
\hat{\mathbf{e}}_{b,j} = \frac{\mathbf{e}_{b,j}^{\text{label}}}{\|\mathbf{e}_{b,j}^{\text{label}}\|_2} \quad \text{(magnitude detached from the computation graph)}
$$

Samples with fewer than 2 labels are excluded (no meaningful variance/covariance to compute).

#### **8.2.3 Per-Sample Mean and Centering**

For each sample $b$ with $n_b \geq 2$ valid labels, the normalised embeddings are arranged in a dense tensor and mean-centred:

$$
\bar{\mathbf{e}}_b = \frac{1}{n_b} \sum_{j=1}^{n_b} \hat{\mathbf{e}}_{b,j}, \qquad \tilde{\mathbf{e}}_{b,j} = \hat{\mathbf{e}}_{b,j} - \bar{\mathbf{e}}_b
$$

Invalid (padding) positions are zeroed out so they do not contribute.

#### **8.2.4 Variance Term**

The per-sample, per-dimension standard deviation is computed with Bessel's correction:

$$
\sigma_{b,d} = \sqrt{\frac{\sum_{j=1}^{n_b} \tilde{e}_{b,j,d}^{\;2}}{n_b - 1} + \epsilon}
$$

where $\epsilon = 10^{-4}$ for numerical stability. The variance loss is a hinge that activates when the standard deviation falls below a target $\sigma^* = 0.05$:

$$
\mathcal{L}_{\text{var}} = \frac{1}{|\mathcal{B}'| \cdot d_h} \sum_{b \in \mathcal{B}'} \sum_{d=1}^{d_h} \max(0,\; \sigma^* - \sigma_{b,d})
$$

where $\mathcal{B}' = \{b \mid n_b \geq 2\}$. This encourages each embedding dimension to maintain a minimum spread across labels within a sample — preventing collapse along any axis.

#### **8.2.5 Covariance Term**

The per-sample covariance matrix of the centred embeddings is:

$$
\mathbf{C}_b = \frac{1}{n_b - 1} \tilde{\mathbf{E}}_b^T \tilde{\mathbf{E}}_b \in \mathbb{R}^{d_h \times d_h}
$$

where $\tilde{\mathbf{E}}_b \in \mathbb{R}^{n_b \times d_h}$ stacks the centred label embeddings. The diagonal is zeroed (self-correlation is expected), and the loss penalises the squared off-diagonal entries:

$$
\mathcal{L}_{\text{cov}} = \frac{1}{|\mathcal{B}'| \cdot d_h} \sum_{b \in \mathcal{B}'} \sum_{\substack{d \neq d'}} C_{b,d,d'}^{\;2}
$$

This decorrelates embedding dimensions — if dimension 3 and dimension 17 are always correlated across labels, the model is wasting capacity.

#### **8.2.6 Combined Repulsion Loss**

$$
\mathcal{L}_{\text{repulsion}} = \mathcal{L}_{\text{var}} + \lambda_{\text{cov}} \cdot \mathcal{L}_{\text{cov}}
$$

where $\lambda_{\text{cov}} = 0.04$.

#### **8.2.7 Why Per-Sample VICReg?**

Consider two samples:

- Sample A: "The team won the championship" with labels ["sports", "competition"]
- Sample B: "The election was competitive" with labels ["politics", "competition"]

The label "competition" should have different embeddings in A (sports context) vs. B (politics context). Per-sample computation preserves this contextual sensitivity — it prevents collapse **within** each sample without constraining embeddings **across** samples.

### 8.3 Focal Loss (Auxiliary)

#### **8.3.1 Formulation**

Let $p_{b,j} = \sigma(\text{sim}_{b,j})$ be the predicted probability for sample $b$, label $j$, and let:

$$
p_{b,j}^{(t)} = p_{b,j} \cdot y_{b,j} + (1 - p_{b,j})(1 - y_{b,j})
$$

be the probability assigned to the ground-truth class. The per-element focal loss is:

$$
\ell_{b,j} = (1 - p_{b,j}^{(t)})^{\gamma_b} \cdot \text{BCE}(p_{b,j},\, y_{b,j})
$$

where $\text{BCE}(p, y) = -[y \log p + (1-y)\log(1-p)]$, and padding positions ($y_{b,j} = -100$) are excluded.

#### **8.3.2 Adaptive Gamma**

For *pure-class* samples — where $\mathcal{P}_b = \varnothing$ (all-negative) or $\mathcal{N}_b = \varnothing$ (all-positive) — $\mathcal{L}_{\text{softmax}} = 0$ by design, since it requires both classes for its one-vs-negatives formulation. FocalLoss then becomes the **only** source of gradient for those samples. Applying full focal down-weighting ($\gamma = 1.85$) would suppress exactly the signal the model needs. The adaptive gamma disables focusing for pure-class samples:

$$
\gamma_b = \begin{cases} \gamma & \text{if } |\mathcal{P}_b| > 0 \text{ and } |\mathcal{N}_b| > 0 \quad \text{(mixed-class)} \\ 0 & \text{otherwise} \quad \text{(standard BCE)} \end{cases}
$$

Mixed-class samples retain full $\gamma = 1.85$ for hard-example mining. Pure-class samples revert to standard BCE for reliable, unattenuated gradients.

#### **8.3.3 Class-Balanced Per-Sample Aggregation**

Standard focal loss averages over all valid label positions in a sample:

$$
\frac{1}{|\mathcal{P}_b| + |\mathcal{N}_b|} \sum_{j \in \mathcal{P}_b \cup \mathcal{N}_b} \ell_{b,j}
$$

In a *needle* scenario (1 positive, 10 negatives), this gives the single positive $\frac{1}{11} \approx 9\%$ of the gradient weight, even though learning what a positive looks like is conceptually as important as learning what a negative looks like.

GliZNet instead computes the mean separately for each class, then combines them with equal weight:

$$
\bar{\ell}_b^{+} = \frac{1}{\max(|\mathcal{P}_b|, 1)} \sum_{j \in \mathcal{P}_b} \ell_{b,j}, \qquad \bar{\ell}_b^{-} = \frac{1}{\max(|\mathcal{N}_b|, 1)} \sum_{j \in \mathcal{N}_b} \ell_{b,j}
$$

$$
c_b = \mathbb{1}[|\mathcal{P}_b| > 0] + \mathbb{1}[|\mathcal{N}_b| > 0], \qquad \mathcal{L}_b^{\text{focal}} = \frac{\bar{\ell}_b^{+} + \bar{\ell}_b^{-}}{c_b}
$$

Here $c_b \in \{1, 2\}$: pure-class samples contribute only their one present class; mixed-class samples average the two class means. The batch loss then averages over all samples with at least one valid label ($\mathcal{B}_{\text{valid}} = \{b \mid \exists j : y_{b,j} \neq -100\}$):

$$
\mathcal{L}_{\text{focal}} = \frac{1}{|\mathcal{B}_{\text{valid}}|} \sum_{b \in \mathcal{B}_{\text{valid}}} \mathcal{L}_b^{\text{focal}}
$$

#### **8.3.4 Interaction with Softmax Loss**

The two losses have complementary gradient flows:

$$
\frac{\partial \mathcal{L}_{\text{softmax}}}{\partial \text{sim}_{b,j}} = p_{b,j}^{\text{softmax}} - \mathbb{1}[j \in \mathcal{P}_b]
$$

$$
\frac{\partial \mathcal{L}_{\text{focal}}}{\partial \text{sim}_{b,j}} = -(1 - p_{b,j}^{(t)})^{\gamma_b}\left[1 + \gamma_b \log p_{b,j}^{(t)}\right] \cdot p_{b,j}^{(t)}(1 - p_{b,j}^{(t)}) \cdot (y_{b,j} - p_{b,j}) \cdot \frac{1}{c_b}
$$

- **Softmax loss**: Relative gradient — depends on the full distribution over labels in the sample (ranking signal)
- **Focal loss**: Absolute gradient — amplified for hard examples ($p^{(t)}$ small), zeroed for pure-class samples ($\gamma_b = 0$), class-balanced so minority labels are not diluted

Together, they provide both **discriminative ranking** (which label is most compatible) and **calibrated thresholding** (is each label's probability above a meaningful decision boundary) signals.

### 8.4 Alignment Loss (Embedding Geometry Regularisation)

#### **8.4.1 Motivation**

The bilinear scorer (§7.1.1) learns a full interaction matrix $\mathbf{W}_{\text{bilinear}} \in \mathbb{R}^{d_h \times d_h}$, which is powerful but unconstrained — it can learn arbitrary projections that ignore the cosine geometry of the embedding space. Without regularisation, the model might rely entirely on the bilinear head while letting embeddings drift into degenerate configurations where geometrically similar vectors receive very different scores.

The alignment loss acts as an inductive bias: it encourages the embedding space to be meaningful *on its own* (high cosine similarity for matching text-label pairs, low for non-matching), so the bilinear head can refine an already informative geometry rather than building one from scratch.

#### **8.4.2 Formulation**

For each valid (text, label) pair $(b, j)$ with ground-truth target $y_{b,j} \in \{0, 1\}$, convert to the CosineEmbeddingLoss convention $\tilde{y}_{b,j} = 2y_{b,j} - 1 \in \{-1, +1\}$.

The per-element loss is:

$$
\ell_{b,j}^{\text{align}} = \begin{cases}
1 - \cos(\mathbf{e}_{b,j}^{\text{text}}, \mathbf{e}_{b,j}^{\text{label}}) & \text{if } \tilde{y}_{b,j} = +1 \text{ (positive pair)} \\
\max(0,\; \cos(\mathbf{e}_{b,j}^{\text{text}}, \mathbf{e}_{b,j}^{\text{label}}) - \mu) & \text{if } \tilde{y}_{b,j} = -1 \text{ (negative pair)}
\end{cases}
$$

where $\mu = 0.2$ is the margin. Positive pairs are pushed toward $\cos = 1$; negative pairs only incur loss if their cosine similarity exceeds $\mu$ (i.e., they are "too close").

#### **8.4.3 Asymmetric Weighting**

Positive and negative pairs receive different weights:

$$
\mathcal{L}_{\text{alignment}} = \frac{1}{|\mathcal{V}|} \sum_{(b,j) \in \mathcal{V}} w_{b,j} \cdot \ell_{b,j}^{\text{align}}
$$

where $\mathcal{V} = \{(b,j) \mid y_{b,j} \neq -100\}$ is the set of valid (non-padding) pairs, and:

$$
w_{b,j} = \begin{cases}
w_{\text{pos}} = 1.0 & \text{if } y_{b,j} = 1 \\
w_{\text{neg}} = 0.5 & \text{if } y_{b,j} = 0
\end{cases}
$$

**Why asymmetric?** The bilinear head is the primary scorer; the alignment loss is a regulariser. Positives should *strongly* cluster (full weight) to maintain embedding quality, but negatives only need to stay below the margin — pushing them too aggressively toward $\cos = -1$ would fight the bilinear head's ability to learn nuanced negative-pair scoring.

#### **8.4.4 Interaction with Other Losses**

The alignment loss provides a complementary gradient signal:

- **Softmax + Focal**: Operate on bilinear logits $\text{sim}_{b,j}$ — they shape the scoring function
- **Repulsion**: Operates on label embeddings within each sample — prevents collapse
- **Alignment**: Operates on cosine similarity between text and label embeddings — shapes the embedding *geometry* directly

This means the alignment loss regularises the representations that feed *into* the bilinear scorer, ensuring they carry meaningful directional information even before the learned interaction matrix is applied.

### 8.5 Boundary-Window Label Reconstruction Loss (Auxiliary, Training-Only)

Adapted from the ModernELECTRA §3.4 auxiliary objective, this term adds a denoising signal to the backbone without adding parameters to the inference model.

**Corruption**: During training, a fraction $p_{\text{corrupt}} = 0.3$ of label-token positions are corrupted using the 80/10/10 scheme: 80% are replaced by `[MASK]`, 10% by a random vocabulary token, and 10% are left unchanged. The clean label token IDs are stored as reconstruction targets. Any label containing at least one corrupted token receives classification target $-100$ so that its corrupted representation is excluded from the classification losses (softmax, focal, alignment).

**Boundary-window decoder**: For each label-token target at position $i$, sample a window width $w \in \{w_{\min}, \ldots, w_{\max}\}$ (defaults 3 to 12) and offset $o \in \{1, \ldots, w-2\}$, then define left/right boundaries:

$$
l = i - o, \qquad r = l + w - 1
$$

The window is valid when $0 \le l < i < r < L$ and both boundary tokens are unmasked. The interpolated boundary state is:

$$
\alpha_i = \frac{i - l}{w - 1}, \qquad \mathbf{b}_i = \text{LayerNorm}\!\left((1 - \alpha_i)\mathbf{h}_l + \alpha_i \mathbf{h}_r\right)
$$

A small FFN decoder maps $d_h \to 4d_h \to d_h$ (dropout 0.1, GELU) and is projected onto the backbone token embedding matrix $\mathbf{W}_E \in \mathbb{R}^{V \times d_h}$:

$$
\mathbf{d}_i = \text{Decoder}(\mathbf{b}_i), \qquad \mathbf{p}_i = \text{softmax}(\mathbf{W}_E \mathbf{d}_i)
$$

The reconstruction loss is the mean negative log-likelihood over target label tokens $t_{i_m}$:

$$
\mathcal{L}_{\text{reconstruction}} = -\frac{1}{M}\sum_{m=1}^{M} \log p_{i_m}[t_{i_m}]
$$

To bound peak memory, at most $M_{\max} = 256$ targets are sampled per batch (`reconstruction_max_targets`) and the vocabulary projection is evaluated in chunks of 256 positions. Token embeddings are optionally detached in the decoder (`reconstruction_detach_embeddings=True`) to avoid competing with the main objective. The head is discarded after training; training checkpoints store its weights under `loss_fn.*`, which `GliZNetForSequenceClassification.from_pretrained` safely ignores.

---

## 9. Training Dynamics and Optimization

### 9.1 Gradient Flow

The composite loss creates a rich gradient landscape. For label embedding $\mathbf{e}_j^{\text{label}}$:

$$
\frac{\partial \mathcal{L}_{\text{total}}}{\partial \mathbf{e}_j^{\text{label}}} = \lambda_{\text{softmax}} \frac{\partial \mathcal{L}_{\text{softmax}}}{\partial \text{sim}_j} \frac{\partial \text{sim}_j}{\partial \mathbf{e}_j^{\text{label}}} + \lambda_{\text{repulsion}} \frac{\partial \mathcal{L}_{\text{repulsion}}}{\partial \mathbf{e}_j^{\text{label}}} + \lambda_{\text{focal}} \frac{\partial \mathcal{L}_{\text{focal}}}{\partial \text{sim}_j} \frac{\partial \text{sim}_j}{\partial \mathbf{e}_j^{\text{label}}} + \lambda_{\text{alignment}} \frac{\partial \mathcal{L}_{\text{alignment}}}{\partial \mathbf{e}_j^{\text{label}}}
$$

**Five forces**:

1. **One-vs-negatives softmax**: For each positive, push its logit above all negative logits by at least margin $m$ (relative ranking)
2. **Repulsion**: Push different labels apart within the same sample (geometric)
3. **Focal loss**: Class-balanced, scenario-adaptive calibration signal. Full focusing ($\gamma = 1.85$) for mixed-class samples; standard BCE ($\gamma = 0$) for pure-class samples where softmax loss provides no gradient. Positive and negative class losses are averaged separately with equal weight, preventing minority-class dilution.
4. **Alignment**: Regularise the embedding geometry — push matching text-label pairs toward high cosine similarity and non-matching pairs below a margin, ensuring the bilinear head operates on a meaningful embedding space.
5. **Reconstruction**: Recover clean label tokens from surrounding boundary hidden states — shapes the backbone hidden representations without affecting the inference-time architecture. Its gradient flows into the backbone hidden states (and token embeddings unless detached), not directly into the label embeddings.

### 9.2 Learnable Parameters

Beyond the backbone, GliZNet introduces:

| Component                            | Parameters                                                          | Count             |
| ------------------------------------ | ------------------------------------------------------------------- | ----------------- |
| `BilinearScoring.bilinear`         | $\mathbf{W} \in \mathbb{R}^{d_h \times d_h}$, bias scalar         | $d_h^2 + 1$     |
| `LabelAggregator.attn_temperature` | Scalar (init$\log\sqrt{d_h}$)                                     | $1$             |
| `LabelContextAttention.fuse`       | $\mathbf{W}_{\text{fuse}} \in \mathbb{R}^{d_h \times 2d_h}$, bias | $2d_h^2 + d_h$  |
| `LabelContextAttention.attn`       | Q, K, V, O projections (8-head MHA)                                 | $4d_h^2 + 4d_h$ |
| `BoundaryWindowReconstructionHead` | Training-only FFN `d -> 4d -> d` + LayerNorm                        | $8d_h^2 + 7d_h$ |

**Inference-time new parameters**: $\approx 7d_h^2 + 5d_h + 2$. For $d_h = 768$ (DeBERTa-v3-base): $\approx 4.1\text{M}$ parameters.

**Training-only parameters**: the reconstruction head adds $\approx 4.7\text{M}$ parameters for $d_h = 768$ and is discarded at inference.

The `LabelContextAttention` block accounts for the vast majority of inference-time additions ($\approx 6d_h^2$). Without label enrichment (`enrich_labels=False`), only the bilinear head and attention temperature are added ($\approx d_h^2 + 2$).

### 9.3 Optimization Strategy

**Typical hyperparameters**:

- Optimizer: AdamW with weight decay
- Learning rate: 1e-5 to 5e-5 (lower for backbone, higher for new parameters)
- Warmup: 10% of total steps
- Loss weights: $\lambda_{\text{softmax}} = 0.8$, $\lambda_{\text{focal}} = 1.2$ ($\gamma = 1.85$, adaptive), $\lambda_{\text{repulsion}} = 0.4$, $\lambda_{\text{alignment}} = 0.2$, $\lambda_{\text{reconstruction}} = 0.003$; margin $m = 0.25$

**Scheduler**: Cosine decay after warmup to prevent overfitting

---

## 10. Inference and Prediction

### 10.1 Forward Pass

Given test sample $x$ and candidate labels $\mathcal{L} = \{l_1, \ldots, l_K\}$:

1. **Tokenize**: Construct sequence with [CLS], text, [SEP], labels with [LAB] separators
2. **Encode**: $\mathbf{H} = \mathcal{F}_{\text{backbone}}(\text{seq})$, then L2-normalise: $\mathbf{z}_i = \mathbf{h}_i / \|\mathbf{h}_i\|$
3. **Extract labels**: $\mathbf{e}_j^{\text{label}} = \mathbf{z}_{i_j}$ from each `[LAB]` token position
4. **Enrich** (if enabled): Two-pass pipeline (Pass 1 → fuse → cooperative MHA → Pass 2, see §6.3)
5. **Cross-attend**: Compute label-specific text representations $\mathbf{e}_j^{\text{text}}$ by attending over text tokens with $\mathbf{e}_j^{\text{label}}$ as query
6. **Score**: $\text{sim}_j = \text{Bilinear}(\mathbf{e}_j^{\text{text}}, \mathbf{e}_j^{\text{label}})$
7. **Probability**: Apply sigmoid: $p_j = \sigma(\text{sim}_j)$

### 10.2 Decision Rule

**Binary decision for each label**:

$$
\hat{y}_j = \begin{cases}
1 & \text{if } p_j \geq \delta \\
0 & \text{otherwise}
\end{cases}
$$

where $\delta \in [0, 1]$ is a threshold (typically 0.5, but can be tuned for precision/recall).

**Top-k selection** (alternative):

$$
\hat{\mathcal{Y}} = \text{top}_k(\{p_1, p_2, \ldots, p_K\})
$$

Select the $k$ labels with highest probabilities.

### 10.3 Computational Complexity

For batch size $B$, sequence length $L$, and $K$ labels:

- **Tokenization**: $\mathcal{O}(B \cdot L)$
- **Backbone encoding**: $\mathcal{O}(B \cdot L^2 \cdot d_h)$ (due to self-attention)
- **L2 normalisation**: $\mathcal{O}(B \cdot L \cdot d_h)$
- **Label aggregation**: $\mathcal{O}(B \cdot K \cdot d_h)$
- **Cross-attention (TextPool)**: $\mathcal{O}(B \cdot K \cdot L \cdot d_h)$ (batched matrix multiplication)
- **LabelContextAttention** (if enabled): $\mathcal{O}(B \cdot K^2 \cdot d_h)$ (label-to-label MHA)
- **Bilinear scoring**: $\mathcal{O}(B \cdot K \cdot d_h^2)$

**Total**: $\mathcal{O}(B \cdot L^2 \cdot d_h + B \cdot K \cdot L \cdot d_h)$

**Comparison to cross-encoder**:

- Cross-encoder requires $K$ forward passes: $\mathcal{O}(K \cdot B \cdot L^2 \cdot d_h)$
- GliZNet: Single forward pass with label-specific attention
- **Speedup**: ~$K \times$ faster for large $K$

---

## 11. Theoretical Analysis

### 11.1 Why Does This Work?

**Information Flow**:

1. **Backbone encoding**: Self-attention allows each token to "see" all labels, creating rich contextual embeddings
2. **L2 normalisation**: Places all representations on the unit hypersphere, stabilising attention and scoring
3. **Label-conditioned attention**: Each label focuses on relevant text parts, avoiding dilution from irrelevant content
4. **Label enrichment**: Labels cooperatively route by attending to each other's text evidence
5. **Repulsion**: Prevents collapse while respecting contextual differences
6. **Focal loss**: Focuses on hard examples, improving discrimination on difficult labels

**Mathematical Guarantees**:

- **Lipschitz continuity**: With L2-normalised inputs and bounded bilinear weights, the model is Lipschitz-continuous in input space
- **Universal approximation**: Bilinear similarity can approximate any scoring function (given sufficient $d_h$)
- **Optimization**: The loss is differentiable everywhere (except at repulsion threshold, but ReLU is subdifferentiable)

### 11.2 Comparison to Related Approaches

| Method                  | Sequence                          | Passes | Label Interaction     | Loss                                    |
| ----------------------- | --------------------------------- | ------ | --------------------- | --------------------------------------- |
| **Cross-Encoder** | [CLS] text [SEP] label            | $K$  | None (independent)    | BCE                                     |
| **Dual-Encoder**  | [CLS] text; [CLS] label           | 2      | None                  | Contrastive                             |
| **GliZNet**       | [CLS] text [SEP] labels [LAB] ... | 1      | Full (self-attention) | Softmax + Repulsion + Focal + Alignment |

**GliZNet advantages**:

- Captures label dependencies (e.g., "sports" and "competition" co-occurrence)
- Faster than cross-encoder ($1 \times$ vs. $K \times$ forward passes)
- Richer than dual-encoder (labels interact with text and each other)

---

## 12. Hyperparameter Sensitivity

### 12.1 Loss Weights

**$\lambda_{\text{softmax}}$**: Primary signal

- Higher → stronger ranking, better discrimination
- Lower → risk of poor calibration

**$\lambda_{\text{focal}}$**: Hard-example focus

- Higher → stronger focus on hard examples, may overfit
- Lower → less emphasis on hard examples, smoother training

**$\lambda_{\text{repulsion}}$**: Diversity

- Higher → more separated labels, risk of over-separation
- Lower → risk of collapse

**$\lambda_{\text{alignment}}$**: Embedding geometry

- Higher → stronger cosine-space regularisation, bilinear head has less freedom
- Lower → bilinear head dominates, embedding geometry may degrade

**Recommended**: Start with $(0.8, 1.2, 0.4, 0.2)$ for (softmax, focal, repulsion, alignment) and tune based on validation.

### 12.2 Attention Temperature $\tau_{\text{attn}}$

$\tau_{\text{attn}} = \exp(\theta)$ where $\theta$ is a learnable scalar initialised to $\log\sqrt{d_h}$:

- Higher → sharper attention (focus on few text tokens)
- Lower → diffuse attention (spread across many tokens)
- Initialised to $\sqrt{768} \approx 27.7$ for DeBERTa-v3-base

### 12.3 Repulsion Hyperparameters

- **$\sigma^* = 0.05$** (variance target): Minimum per-dimension standard deviation. Higher → more aggressive anti-collapse; lower → allows labels to be closer.
- **$\lambda_{\text{cov}} = 0.04$** (covariance weight): Strength of the decorrelation term relative to the variance term.
- **$\epsilon = 10^{-4}$** (numerical stability in $\sqrt{\cdot}$)
- The loss only activates for samples with $\geq 2$ labels.

---

## 13. Extensions and Future Directions

### 13.1 Hierarchical Labels

Extend repulsion loss to respect label hierarchy:

$$
\mathcal{L}_{\text{hier}} = \sum_{(j, k) \in \mathcal{H}} \max(0, \theta_{\text{parent}} - \text{cosim}(\mathbf{e}_j, \mathbf{e}_k))
$$

where $\mathcal{H}$ contains parent-child pairs, encouraging child labels to be similar to parents.

### 13.2 Few-Shot Adaptation

Use label prototypes from few examples:

$$
\mathbf{e}_j^{\text{proto}} = \frac{1}{N_j} \sum_{i=1}^{N_j} \mathbf{e}_{j,i}^{\text{label}}
$$

Adapt the model by fine-tuning on these prototypes.

### 13.3 Cross-Lingual Zero-Shot

Replace backbone with multilingual model (e.g., mBERT, XLM-R) to enable:

- Training on English labels
- Inference on text in any language

---

## 14. Conclusion

GliZNet represents a novel synthesis of:

- **Unified encoding**: Efficient single-pass processing of text and all labels
- **L2-normalised representation space**: Stable gradients without learned projections
- **Label-conditioned attention**: Dynamic text aggregation per label
- **Label enrichment**: Cooperative label context via multi-head self-attention
- **Multi-objective learning**: Balancing discrimination (softmax), diversity (repulsion), hard-example focus (focal loss), and embedding geometry (alignment)

The mathematical formulation reveals how these components interact:

- Contrastive learning provides strong discriminative gradients
- Repulsion prevents collapse while respecting context
- Attention enables fine-grained text-label matching
- Focal loss focuses training on hard examples
- Alignment loss regularises embedding geometry for the bilinear scorer
- Label enrichment enables cooperative routing between labels

Together, these design choices create a powerful, efficient, and interpretable zero-shot classification architecture.

---

## Appendix A: Notation Summary

| Symbol                             | Description                                   | Dimension                     |
| ---------------------------------- | --------------------------------------------- | ----------------------------- |
| $x$                              | Input text                                    | -                             |
| $\mathcal{L}$                    | Set of candidate labels                       | -                             |
| $K$                              | Number of labels                              | scalar                        |
| $B$                              | Batch size                                    | scalar                        |
| $L$                              | Sequence length                               | scalar                        |
| $d_h$                            | Hidden dimension of backbone                  | scalar                        |
| $\mathbf{H}$                     | Hidden states from backbone                   | $\mathbb{R}^{L \times d_h}$ |
| $\mathbf{h}_i$                   | Hidden state at position$i$                 | $\mathbb{R}^{d_h}$          |
| $\mathbf{z}_i$                   | L2-normalised hidden state at position$i$   | $\mathbb{R}^{d_h}$          |
| $\mathbf{e}_j^{\text{label}}$    | Aggregated label$j$ embedding               | $\mathbb{R}^{d_h}$          |
| $\mathbf{e}_j^{\text{text}}$     | Label-conditioned text embedding              | $\mathbb{R}^{d_h}$          |
| $\tau_{\text{attn}}$             | Learnable attention temperature               | scalar                        |
| $\text{sim}_{b,j}$               | Similarity score for sample$b$, label $j$ | scalar                        |
| $\mathcal{L}_{\text{softmax}}$   | One-vs-negatives softmax loss                 | scalar                        |
| $\mathcal{L}_{\text{repulsion}}$ | Per-sample VICReg repulsion loss              | scalar                        |
| $\mathcal{L}_{\text{focal}}$     | Adaptive focal loss                           | scalar                        |
| $\mathcal{L}_{\text{alignment}}$ | Cosine alignment regularisation loss          | scalar                        |
| $\mathcal{L}_{\text{reconstruction}}$ | Training-only boundary-window reconstruction loss | scalar                     |

---

---

**Document Version**: 2.3
**Last Updated**: December 19, 2026
**Author**: Alex Kameni

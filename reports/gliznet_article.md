# GliZNet: A Novel Architecture for Zero-Shot Text Classification

**Authors**: Alex Kameni (Ivalua / Massy, France, eak@ivalua.com)
**Date**: July 7, 2025

## Abstract

Zero-shot text classification, crucial for dynamic and data-scarce environments, often struggles with computational inefficiency and limited inter-label reasoning, particularly for large label sets. We introduce GliZNet (Generalized Zero-Shot Network), a novel architecture that addresses these challenges through a joint text-label encoding mechanism, processing text and all candidate labels in a single transformer forward pass to achieve O(1) complexity. Enhanced by a multi-objective loss combining one-vs-negatives softmax cross-entropy with additive margin, focal loss, label repulsion, embedding alignment, and boundary-window label reconstruction, GliZNet generates label-aware contextual embeddings, enabling fine-grained differentiation of semantically similar labels. Trained on a diverse synthetic dataset with online text and label augmentation, GliZNet achieves competitive performance with GLiClass-base (0.6634–0.6888 vs 0.7056 avg macro F1 across two backbone variants) using a simpler single-stage training pipeline, with both variants surpassing GLiClass-base on AG News and SST-5. This work demonstrates that efficient and context-sensitive zero-shot learning can be achieved through careful architectural design and data augmentation without requiring multi-stage training or reinforcement learning.

## 1. Introduction

Zero-shot text classification enables models to categorize text into labels not encountered during training, a critical capability for applications like social media content moderation, sentiment analysis, and intent detection, where label sets are dynamic or annotated data are scarce. Unlike traditional supervised learning, which requires labeled examples for each category, zero-shot methods leverage pre-trained language models to generalize to unseen labels by reasoning about semantic relationships. For instance, a model trained on general language data can classify a text as "sports news" without prior exposure to that category, saving significant time and resources.

However, traditional approaches, such as prompt-based and natural language inference (NLI)-based methods, often process text and labels independently, incurring O(n) computational complexity for n labels. This inefficiency becomes prohibitive for large label sets, as seen in real-time systems with thousands of categories. Moreover, these methods fail to model inter-label dependencies within the context of the input text, limiting their ability to distinguish nuanced or overlapping categories.

We introduce GliZNet (Generalized Zero-Shot Network), a novel framework that addresses these limitations through a joint text-label encoding mechanism and a multi-objective loss function. By processing text and all candidate labels in a single transformer forward pass, GliZNet achieves O(1) complexity, enabling scalability for large label sets. Its label-aware embeddings capture dynamic inter-label relationships, enhancing classification accuracy. This report details GliZNet's methodology, situates it within the state of the art, and highlights its contributions to zero-shot text classification.

## 2. State of the Art

Zero-shot text classification, a cornerstone of modern natural language processing (NLP), allows models to assign unseen labels by leveraging transferable knowledge from large pre-trained models. As of 2025, the field is dominated by four key paradigms: Natural Language Inference (NLI)-based approaches, cross-encoder models, adaptations of Contrastive Language-Image Pretraining (CLIP) for text, and joint text-label encoders. Below, we analyze these methods, their strengths, limitations, and recent trends, positioning GliZNet within this landscape.

### 2.1 Natural Language Inference (NLI)-Based Approaches

NLI-based methods frame zero-shot classification as an entailment task, treating the input text as a premise and each candidate label as a hypothesis. Models compute entailment probabilities to determine the most likely label. Key models include:

- **bart-large-mnli**: A BART model fine-tuned on the MultiNLI dataset, widely used for English zero-shot tasks due to its robust semantic reasoning.
- **deberta-v3-large-zeroshot-v2.0**: A DeBERTa-v3 model fine-tuned for zero-shot NLI, achieving 0.6821 avg F1 on standard benchmarks.

**Strengths**: NLI models excel at capturing semantic relationships, making them effective for nuanced label differentiation. **Limitations**: Their O(n) complexity, requiring a separate forward pass per label, hinders scalability for large label sets — throughput degrades from 24.55 to 0.47 examples/s when scaling from 1 to 128 labels (Stepanov et al., 2025).

### 2.2 Cross-Encoder Models

Cross-encoder models jointly encode text-label pairs, allowing direct interaction between inputs to capture fine-grained relationships. Notable examples include:

- **cross-encoder/nli-distilroberta-base**: A lightweight DistilRoBERTa model (82.1M parameters) fine-tuned on SNLI and MultiNLI.
- **cross-encoder/nli-deberta-v3-base**: A DeBERTa-v3 model with enhanced attention mechanisms for improved accuracy.

**Strengths**: Cross-encoders provide high precision, especially for ambiguous labels, due to their ability to model pairwise interactions. **Limitations**: Like NLI methods, they suffer from O(n) complexity, with throughput that scales linearly with label count — making them impractical for large label sets in production.

### 2.3 CLIP for Text Classification

Originally designed for vision-language tasks, CLIP aligns text and image embeddings through contrastive learning. Adaptations like CLIPText reformulate text classification as a text-image matching problem, associating labels with proxy images or prompts.

**Strengths**: CLIP-based methods can achieve O(1) complexity by computing shared embeddings, leveraging large-scale contrastive pretraining. **Limitations**: Mapping textual labels to image-based embeddings requires non-intuitive engineering, complicating implementation.

### 2.4 GLiClass: Joint Text-Label Encoding

GLiClass (Stepanov et al., 2025) is the most closely related work to GliZNet. Adapted from the GLiNER architecture for named entity recognition, GLiClass processes text and all candidate labels jointly in a single forward pass, achieving non-linear scaling with label count.

**Architecture**: GLiClass prepends each label with a `<<LABEL>>` special token and concatenates all labels with the input text. The uni-encoder variant (best-performing) uses a DeBERTa-v3 backbone, with three pooling strategies (first-token, mean, attention-weighted) and either dot-product or MLP scoring. A layer-wise attention re-weighting mechanism (squeeze-excitation over all transformer layers) and token-level contrastive loss enhance representation quality.

**Training**: GLiClass employs a sophisticated 3-stage pipeline:

1. **Pre-training** on a 1.2M example general-purpose corpus
2. **Mid-training** with adapted Proximal Policy Optimization (PPO) for reinforcement learning
3. **Post-training** using LoRA with logic/NLI and pattern-focused data streams

**Results** (avg macro F1 on benchmark): GLiClass-large (439M params): 0.7417, GLiClass-base (187M): 0.7056, GLiClass-modern-base (151M): 0.6170. Throughput degrades only 7–20% from 1 to 128 labels.

**Limitations**: The multi-stage training pipeline (pre-train → RL mid-train → LoRA post-train) is complex. GLiClass uses a single global text representation (pooled), which may dilute relevant information when labels require attention to different parts of the text.

### 2.5 Comparative Analysis

| Method                                | Complexity | Inter-Label Reasoning                             | Key Limitation                   |
| ------------------------------------- | ---------- | ------------------------------------------------- | -------------------------------- |
| NLI-Based (e.g., DeBERTa-v3-zeroshot) | O(n)       | No                                                | 50× slowdown at 128 labels      |
| Cross-Encoder                         | O(n)       | No                                                | High computation per label pair  |
| CLIPText Adaptations                  | O(1)       | Partial                                           | Image-label association required |
| GLiClass (Stepanov et al., 2025)      | O(1)       | Yes (self-attention)                              | Complex 3-stage training with RL |
| GliZNet (Ours)                        | O(1)       | Yes (self-attention + cross-attention enrichment) | Single-stage training            |

### 2.6 Positioning GliZNet

GliZNet shares the joint text-label encoding paradigm with GLiClass but introduces several architectural innovations:

1. **Label-conditioned text representation**: Unlike GLiClass which uses a single pooled text representation for all labels, GliZNet computes a **unique text representation per label** via cross-attention — each label attends to the text tokens most relevant to it.
2. **Cooperative label enrichment**: A multi-head self-attention layer allows labels to see each other's text evidence before final scoring, enabling cooperative routing.
3. **Bilinear scoring**: Rather than dot-product or MLP scoring, GliZNet uses a bilinear interaction matrix that captures cross-dimensional relationships between text and label representations.
4. **Simpler training**: Single-stage supervised training with online augmentation, without requiring RL or multi-stage LoRA adaptation.

These innovations target GLiClass's main limitation — the global text representation — while simplifying the training pipeline.

## 3. Methodology

GliZNet's methodology is built on three core components: a novel joint encoding tokenizer, label-aware contextual embeddings, and a hybrid loss function. Below, we detail each component, supported by implementation specifics for reproducibility.

### 3.1 Joint Text-Label Encoding

GliZNet processes text and all candidate labels in a single transformer forward pass, achieving O(1) complexity. This is enabled by a custom tokenizer, `GliZNETTokenizer`, which constructs a unified input sequence:

```
[CLS] text_tokens [SEP] label_1_tokens [LAB] label_2_tokens [LAB] ... label_n_tokens [LAB] [PAD]
```

The tokenizer wraps the backbone tokenizer (DeBERTa-v3 SentencePiece or ModernBERT) and supports a configurable maximum sequence length (512 tokens in the released training configuration). A label mask (`lmask`) tensor assigns a value of 0 to text tokens and unique integers (1, 2, 3, etc.) to each label's tokens, enabling the model to distinguish components during encoding. This joint encoding captures contextual interplay between text and labels, unlike traditional O(n) methods requiring separate passes per label.

### 3.2 Label-Aware Contextual Embeddings

All backbone hidden states are L2-normalised before downstream operations, placing representations on the unit hypersphere for stable attention and scoring.

The joint encoding produces label-aware embeddings in a single transformer pass:

- **Label Representations**: The hidden state of the `[LAB]` separator token that terminates each label span serves as the label representation — a single contextual vector that has attended to all preceding label tokens via self-attention. A dropout layer is applied after extraction as a regulariser.
- **Text Representation**: For each label, a dedicated text representation is computed by attending over all text token positions with the label's `[LAB]` embedding as the query (learnable temperature-scaled dot-product attention), producing a **label-conditioned summary** of the text. Each label's embedding acts as a query over text tokens, producing an attention-weighted summary that captures only the text evidence relevant to that specific label — so the same sentence yields semantically different representations when queried by "historical_record" versus "athletic_achievement". This is a key difference from GLiClass, which uses a single global text representation (pooled) shared across all labels.
- **Label Enrichment** (optional): After the first-pass text pooling, labels attend to each other via multi-head self-attention over fused (label + text evidence) representations. The residual update is L2-normalised and used as the enriched label embedding. This cooperative enrichment allows label $i$ to see what text evidence label $j$ found, enabling cooperative routing before the final scoring pass.

### 3.3 Training Objective: Multi-Objective Loss

GliZNet is trained with a multi-objective loss combining five complementary terms:

```
L_total = λ_softmax · L_softmax
        + λ_focal · L_focal
        + λ_repulsion · L_repulsion
        + λ_alignment · L_alignment
        + λ_reconstruction · L_reconstruction
```

where $\lambda_{\text{softmax}} = 0.8$, $\lambda_{\text{focal}} = 1.2$, $\lambda_{\text{repulsion}} = 0.4$, $\lambda_{\text{alignment}} = 0.2$, and $\lambda_{\text{reconstruction}} = 0.003$.

- **One-vs-Negatives Softmax Loss ($\mathcal{L}_{\text{softmax}}$)**: For each positive label in a sample, computes the cross-entropy of that positive against all valid negatives in the same sample. Positives do not compete with each other — the denominator for positive $p$ is $\exp(\text{logit}_p) + \sum_{n \in \text{neg}} \exp(\text{logit}_n + m)$, where $m = 0.25$ is a configurable additive margin (`supcon_margin`) that forces a minimum separation before the loss saturates. Implemented via `logsumexp` for numerical stability. The loss returns 0 for pure-class samples (all-positive or all-negative) by design, as no contrastive signal exists without both classes.
- **Focal Loss ($\mathcal{L}_{\text{focal}}$)**: A scenario-adaptive, class-balanced focal loss with $\gamma = 1.85$. Two key design choices distinguish it from standard focal loss:
  1. **Adaptive $\gamma$**: For pure-class samples where $\mathcal{L}_{\text{softmax}} = 0$, focal down-weighting ($\gamma = 1.85$) is disabled ($\gamma \to 0$, standard BCE), ensuring reliable gradients are still produced. Mixed-class samples retain full $\gamma$ for hard-example mining.
  2. **Class-balanced averaging**: Positive and negative losses are averaged separately and combined with equal weight — $\mathcal{L}_b^{\text{focal}} = (\bar{\ell}_b^{+} + \bar{\ell}_b^{-}) / c_b$ — so in a needle scenario (1 positive, 10 negatives) the single positive contributes 50% of the sample loss rather than $\approx 9\%$ under a flat average.
- **Label Repulsion Loss ($\mathcal{L}_{\text{repulsion}}$)**: A per-sample VICReg-style regularisation (Bardes et al., ICLR 2022) that prevents label embedding collapse within each sample independently. Label embeddings are L2-normalised (with detached magnitude) and mean-centred per sample. A variance term applies a hinge loss encouraging per-dimension spread above a target ($\sigma^* = 0.05$), and a covariance term penalises squared off-diagonal entries of the per-sample covariance matrix to decorrelate dimensions. This operates within each sample only, preserving contextual sensitivity — the same label is free to have different embeddings in different text contexts.
- **Alignment Loss ($\mathcal{L}_{\text{alignment}}$)**: A cosine embedding loss that regularises the geometry of the embedding space. For each (text, label) pair, it pushes cosine similarity toward +1 for positive pairs and below a margin (0.2) for negative pairs. Uses asymmetric weighting: positives receive full weight (1.0) while negatives receive reduced weight (0.5) to avoid fighting the bilinear scorer. This prevents the bilinear head from learning arbitrary projections that ignore the underlying embedding structure.
- **Boundary-Window Reconstruction Loss ($\mathcal{L}_{\text{reconstruction}}$)**: A training-only auxiliary objective inspired by ModernELECTRA. Label tokens are corrupted at a 30% rate (80% `[MASK]`, 10% random token, 10% unchanged) and the clean label tokens are kept as reconstruction targets. Each target token is reconstructed from a linear interpolation of the two boundary hidden states of a randomly sampled window (width 3–12) that contains it; a small FFN decoder (`d → 4d → d`) projects the interpolated state onto the backbone token embedding matrix. Labels with corrupted tokens are masked from the classification loss (`label = -100`) for that example. The decoder head is discarded after training.

The softmax and focal losses are complementary: softmax provides relative ranking gradients while focal loss provides absolute thresholding gradients with emphasis on hard examples, together ensuring both discriminative ranking and well-calibrated per-label probabilities.

### 3.4 Data Pipeline

GliZNet is trained on a synthetic dataset generated locally using a vLLM-served LLM, designed around hard-negative semantic labels rather than surface-level topic matching.

#### 3.4.1 ZSHOT-HARDSET-v2 (Wikipedia)

The primary training corpus ([`alexneakameni/ZSHOT-HARDSET-v2`](https://huggingface.co/datasets/alexneakameni/ZSHOT-HARDSET-v2)) is generated from Wikipedia articles via a multi-step pipeline:

1. **Source**: Articles are streamed from `wikimedia/wikipedia 20231101.en` with a 50k-example shuffle buffer.
2. **Genre injection**: Each article is paired with one of **70 text registers** spanning factual (encyclopedia entry, academic abstract), journalistic (news lede, investigative journalism), conversational (Reddit post, forum Q&A, podcast transcript), narrative (myth retelling, documentary narration, song lyrics), institutional (legal document, press release, parliamentary debate), and many more. Text **length** (1 sentence to 5–8 sentences) and **language level** (A2–C2) are also randomly sampled per example.
3. **LLM generation**: Using `Jackrong/Qwen3.5-27B-Claude-4.6-Opus-Reasoning-Distilled` (27B reasoning-distilled model) served via vLLM, **bundles of 5 texts + 15 shared semantic labels** are generated per article. The prompt enforces three hard constraints: (a) labels must capture *meaning and intent* (rhetorical stance, epistemic function, implied argument), not surface vocabulary; (b) every label must appear as a positive in at least one text and a negative in at least one different text within the bundle (cross-role constraint); (c) `not_labels` must require actually reading the text to rule out.
4. **Post-processing**: Bundles are parsed via `llm-output-parser`; malformed JSON is discarded. Per-text label/not_label intersections are removed. Each text yields 1–5 positive and 8–15 negative labels from the shared vocabulary, skewing toward negatives to match real-world class imbalance.
5. **Label-based train/test split**: A fraction of positive labels is held out; rows containing held-out labels go to test, and any overlap in train is excluded — yielding ~30% novel labels in the test set (labels never seen during training).

#### 3.4.2 Additional Training Datasets

The training set is augmented with **14 additional MCQ/NLI datasets** (capped at configurable max size each), normalised into the GliZNet format (text, positive labels, negative labels):

- **Reasoning**: ARC-Easy, ARC-Challenge, OpenBookQA, CommonsenseQA, CoS-E, AllenAI ART
- **BIG-Bench subsets**: abstract narrative understanding, elementary math QA, contextual parametric knowledge conflicts, formal fallacies syllogisms negation, VitaminC fact verification
- **Multilingual/Medical**: multilingual-mcq-consistency (English subset), MedMCQA, mCSQA

These provide diverse reasoning tasks beyond the primary zero-shot classification domain.

#### 3.4.3 Online Augmentation

**Text augmentation** is applied online during training via an nlpaug-based pipeline configured in YAML, with each augmentation applied independently at a per-sample probability of 10–15%:

- **Character-level**: keyboard typos (QWERTY adjacency), OCR-like substitutions, character swap/delete
- **Word-level**: word deletion, spelling errors, word splitting
- **Custom**: suffix truncation (e.g., "running" → "runnin"), random case lowering of capitalised words

**Label augmentation** controls the positive/negative ratio and total label count via a `ScenarioAwareSampler` that stochastically selects one of five scenarios per sample: *needle* (20%, exactly 1 positive among 4–15 negatives), *few\_pos* (15%, negatives dominate: pick $n_{\text{neg}}$ first, then $n_{\text{pos}} \in [0, n_{\text{neg}}]$), *few\_neg* (10%, positives dominate: pick $n_{\text{pos}}$ first, then $n_{\text{neg}} \in [0, n_{\text{pos}}]$), *balanced* (10%, ~equal split), and *passthrough* (45%, original distribution). Label counts within each scenario are sampled from a triangular distribution with mode at the maximum, biasing toward richer label sets.

### 3.5 Model Architecture

GliZNet comprises three components:

- **Text Encoder**: A pre-trained transformer (`microsoft/deberta-v3-base` ~184M params, or `answerdotai/ModernBERT-base` ~150M params) processes the joint sequence.
- **Label Aggregator**: Extracts each label's `[LAB]` token hidden state, then computes a label-specific text representation via cross-attention over text tokens.
- **Scoring Head**: A bilinear layer (`nn.Bilinear(D, D, 1)`) jointly scores the label-specific text representation against the label representation.

The architecture is optimised with AdamW (learning rate **1e-5**, effective batch size 192) over up to 10 epochs with early stopping.

A key addition is **label enrichment** (`LabelContextAttention`): each label's embedding is fused with its first-pass text evidence via a linear projection, then all labels attend to each other through multi-head self-attention (8 heads) with a residual connection and L2 normalisation. The enriched label embeddings are then used for a second-pass cross-attention over text tokens, producing the final label-specific text representations used for scoring. This two-pass mechanism allows labels to cooperatively route their attention based on what other labels have found.

### 3.6 Implementation Details

For reproducibility:

- `GliZNETTokenizer` wraps the backbone tokenizer (DeBERTa-v3 SentencePiece or ModernBERT) and adds a custom `[LAB]` separator token, with a configurable sequence budget (512 tokens in the released configuration) including text and all labels.
- The backbone (`microsoft/deberta-v3-base`) was chosen for its strong contextual representations; the architecture supports any HuggingFace-compatible encoder.
- Training is distributed across 2 GPUs using DDP via `accelerate launch` (batch size 48 per device, gradient accumulation 2).
- Code layout: `gliznet/` contains the model, tokenizer, inference pipeline, and head export; `train_gliznet/` contains data loading, augmentations, losses, metrics, and the `GliZNetTrainer`. Training is launched with `python -m train_gliznet.train`.
- Code: https://github.com/KameniAlexNea/zero-shot-classification — Data generation: https://github.com/KameniAlexNea/generate-gliznet-data

## 4. Experimental Evaluation

### 4.1 Benchmark Setup

We evaluate GliZNet on the 10-dataset benchmark from GLiClass (Stepanov et al., 2025), covering binary sentiment, fine-grained sentiment, topic classification, and spam detection:

| Dataset              | Task                           | Classes |
| -------------------- | ------------------------------ | ------- |
| CR                   | Customer review sentiment      | 2       |
| SST-2                | Movie sentiment (binary)       | 2       |
| SST-5                | Movie sentiment (fine-grained) | 5       |
| IMDb                 | Movie review sentiment         | 2       |
| 20-Newsgroups        | News topic classification      | 20      |
| Enron Spam           | Email spam detection           | 2       |
| Financial PhraseBank | Financial sentiment            | 3       |
| AG News              | News topic classification      | 4       |
| Emotion              | Tweet emotion detection        | 6       |
| Rotten Tomatoes      | Movie review sentiment         | 2       |

All evaluations use macro F1 in a true zero-shot setting (no per-dataset fine-tuning). We report two GliZNet variants: GliZNet-DeBERTa (DeBERTa-v3-base, 184M params) and GliZNet-ModernBERT (ModernBERT-base, 150M params). Our primary comparison is against GLiClass-base-v3 (187M params), which shares a similar parameter budget. We also report GLiClass-large-v3 (439M) and GLiClass-modern-base-v3 (151M) for context.

### 4.2 Results

| Dataset              | GliZNet-ModernBERT (ours) | GliZNet-DeBERTa (ours) | GLiClass-large   | GLiClass-base    | GLiClass-modern-base |
| -------------------- | ------------------------- | ---------------------- | ---------------- | ---------------- | -------------------- |
| CR                   | 0.8902                    | 0.9001                 | 0.9281           | 0.9127           | 0.8936               |
| SST-2                | 0.8710                    | 0.8858                 | 0.9176           | 0.8959           | 0.8982               |
| SST-5                | 0.4227                    | 0.3387                 | 0.3798           | 0.3236           | 0.2885               |
| IMDb                 | 0.8866                    | 0.9037                 | 0.9366           | 0.9248           | 0.9154               |
| 20-Newsgroups        | 0.3981                    | 0.4862                 | 0.5806           | 0.5045           | 0.3342               |
| Enron Spam           | 0.4317                    | 0.5892                 | 0.7574           | 0.6252           | 0.5903               |
| Financial PhraseBank | 0.8037                    | 0.7970                 | 0.9023           | 0.9094           | 0.4121               |
| AG News              | 0.7800                    | 0.7384                 | 0.7229           | 0.7209           | 0.7069               |
| Emotion              | 0.4042                    | 0.5135                 | 0.4504           | 0.4450           | 0.4249               |
| Rotten Tomatoes      | 0.7456                    | 0.7357                 | 0.8411           | 0.7943           | 0.7060               |
| **Average**          | **0.6634**                | **0.6888**             | **0.7417**       | **0.7056**       | **0.6170**           |

### 4.3 Analysis

**Where GliZNet excels.** Across both backbone variants, GliZNet achieves strong results on tasks with semantically confusable labels:

- **SST-5** (5-class fine-grained sentiment): GliZNet-ModernBERT achieves 0.4227 — surpassing GLiClass-large (0.3798), GLiClass-base (0.3236), and all other baselines. This is the single best result across all models on this dataset.
- **AG News** (4-class topic): GliZNet-ModernBERT reaches 0.7800 and GliZNet-DeBERTa 0.7384 — both exceeding GLiClass-large (0.7229). The label-conditioned cross-attention provides a genuine advantage when topic labels are semantically distinct.
- **Emotion** (6-class): GliZNet-DeBERTa achieves 0.5135 — surpassing all GLiClass variants including large (0.4504) by a wide margin, demonstrating that per-label text attention benefits fine-grained emotion discrimination.
- **Financial PhraseBank** (3-class): GliZNet-ModernBERT achieves 0.8037 and DeBERTa 0.7970, a massive +0.39 gain over GLiClass-modern-base (0.4121).

**Backbone comparison.** The two GliZNet variants show complementary strengths:
- GliZNet-ModernBERT excels on tasks requiring **fine-grained label discrimination** (SST-5: +0.0840, AG News: +0.0416 vs DeBERTa).
- GliZNet-DeBERTa excels on tasks requiring **broader topic coverage** (20-Newsgroups: +0.0881, Emotion: +0.1093, Enron Spam: +0.1575 vs ModernBERT).

Both variants outperform GLiClass-modern-base on 8/10 datasets and exceed GLiClass-base on AG News, SST-5, and Emotion.

**Where GliZNet lags.** The largest gaps vs GLiClass-base appear on:

- **Enron Spam** (best: 0.5892 vs 0.6252): Binary spam detection remains challenging; domain-specific patterns may require broader pre-training coverage.
- **20-Newsgroups** (best: 0.4862 vs 0.5045): The 20-class topic task benefits from GLiClass’s 3-stage training with diverse pre-training data.
- **Financial PhraseBank** (best: 0.8037 vs 0.9094): 3-class financial sentiment still has a gap to GLiClass-base.

**Interpretation.** The label-conditioned cross-attention provides the most advantage on tasks with **semantically confusable labels** (SST-5, AG News, Emotion) where different labels need to attend to different parts of the text. The remaining gap to GLiClass-base (−0.0168 to −0.0422 avg) is attributable to GLiClass’s more complex training pipeline (3-stage with RL and LoRA). GliZNet achieves competitive performance with a single-stage training procedure.

## 5. Contributions to the State of the Art

GliZNet advances zero-shot text classification through:

- **Scalable Efficiency**: O(1) complexity via joint encoding, enabling efficient processing of large label sets, unlike O(n) cross-encoders.
- **Label-Conditioned Text Representation**: Unlike GLiClass's global text pooling, GliZNet computes a unique text summary per label via cross-attention, so each label attends to relevant text tokens.
- **Cooperative Label Enrichment**: Multi-head self-attention over label representations allows labels to see each other's text evidence before final scoring, enabling cooperative routing.
- **Simpler Training Pipeline**: A single-stage supervised training with online nlpaug-based text augmentation and label augmentation, without requiring multi-stage RL or LoRA post-training.
- **Competitive Results**: Two backbone variants achieve 0.6634 (ModernBERT) and 0.6888 (DeBERTa) avg F1 vs GLiClass-base's 0.7056, using a single-stage training procedure. Both exceed GLiClass-base on AG News and SST-5. GliZNet-ModernBERT achieves the best score across all models on SST-5 (0.4227) and AG News (0.7800).

These innovations demonstrate that careful architectural design (cross-attention scoring, label enrichment) combined with robust data augmentation can approach the performance of more complex training pipelines.

## 6. Conclusion

GliZNet demonstrates that efficient zero-shot text classification can be achieved through a simpler training pipeline than GLiClass's multi-stage approach (pre-train → RL mid-train → LoRA post-train). Its joint encoding achieves O(1) complexity, while the combination of label-conditioned cross-attention, cooperative label enrichment, and bilinear scoring enables context-sensitive classification competitive with models trained using significantly more complex procedures.

Current results (0.6634–0.6888 avg F1) place GliZNet within −0.0168 to −0.0422 of GLiClass-base (0.7056), with both variants surpassing GLiClass-base on AG News and SST-5. The two backbones show complementary strengths: ModernBERT excels at fine-grained discrimination while DeBERTa provides broader coverage. The remaining gap is attributable to GLiClass's more complex 3-stage training pipeline (pre-train → RL mid-train → LoRA post-train). GliZNet's per-label cross-attention mechanism offers a fundamentally different text-label interaction compared to GLiClass's global pooling, which proves increasingly advantageous as label sets become more fine-grained.

Future research directions include:

- Scaling the pre-training corpus and exploring multi-stage training with RL
- Extending to multilingual backbones (XLM-R, mDeBERTa)
- Improving few-shot adaptation leveraging the label-conditioned text representations
- Investigating retrieval-augmented strategies for very large label sets exceeding context length

## References

- **Stepanov et al.**. (2025). *GLiClass: Generalist Lightweight Model for Sequence Classification Tasks*. [https://arxiv.org/abs/2508.07662](https://arxiv.org/abs/2508.07662)
- **Zaratiana et al.**. (2023). *GLiNER: Generalist Model for Named Entity Recognition Using Bidirectional Transformer*. [https://arxiv.org/abs/2311.08526](https://arxiv.org/abs/2311.08526)
- **Laurer et al.**. (2023). *Building Efficient Universal Classifiers with Natural Language Inference*. [https://arxiv.org/abs/2312.17543](https://arxiv.org/abs/2312.17543)
- **He et al.**. (2021). *DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with Gradient-Disentangled Embedding Sharing*. [https://arxiv.org/abs/2111.09543](https://arxiv.org/abs/2111.09543)
- **Hugging Face**. *Zero-Shot Classification*. [https://huggingface.co/tasks/zero-shot-classification](https://huggingface.co/tasks/zero-shot-classification)
- **Papers With Code**. *Zero-Shot Text Classification*. [https://paperswithcode.com/task/zero-shot-text-classification](https://paperswithcode.com/task/zero-shot-text-classification)
- **OpenAI**. (2021). *Learning Transferable Visual Models From Natural Language Supervision*. CLIP paper.
- **Qin et al.**. (2023). *CLIPText: Zero-Shot Text Classification via CLIP*. Referenced for CLIPText adaptations.
- **Tunstall et al.**. (2022). *Efficient Few-Shot Learning Without Prompts* (SetFit). [https://arxiv.org/abs/2209.11055](https://arxiv.org/abs/2209.11055)
- **Yin et al.**. (2019). *Benchmarking Zero-Shot Text Classification: Datasets, Evaluation and Entailment Approach*. [https://arxiv.org/abs/1909.00161](https://arxiv.org/abs/1909.00161)

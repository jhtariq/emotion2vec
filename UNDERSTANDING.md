# emotion2vec — Complete Deep-Dive Understanding

A comprehensive summary of the full codebase walkthrough, covering architecture,
feature extraction, teacher-student learning, masking, positional encoding,
downstream classification, and key concepts.

---

## Table of Contents

1. [What is emotion2vec?](#1-what-is-emotion2vec)
2. [Repository Structure](#2-repository-structure)
3. [Stage 1 — CNN Feature Extractor](#3-stage-1--cnn-feature-extractor)
4. [Stage 2 — Projection (512 → 768)](#4-stage-2--projection-512--768)
5. [Stage 3 — Positional Encoding](#5-stage-3--positional-encoding)
6. [Stage 4 — Masking](#6-stage-4--masking)
7. [Stage 5 — The Transformer Blocks (Prenet + Main)](#7-stage-5--the-transformer-blocks-prenet--main)
8. [Stage 6 — EMA Teacher-Student Learning](#8-stage-6--ema-teacher-student-learning)
9. [The Two Losses](#9-the-two-losses)
10. [What Pre-training Actually Teaches](#10-what-pre-training-actually-teaches)
11. [Downstream Classification](#11-downstream-classification)
12. [The Two Masks — Critical Distinction](#12-the-two-masks--critical-distinction)
13. [Layers vs Features — Common Misconception](#13-layers-vs-features--common-misconception)
14. [Full End-to-End Pipeline](#14-full-end-to-end-pipeline)
15. [Key File Reference Map](#15-key-file-reference-map)

---

## 1. What is emotion2vec?

emotion2vec is a **self-supervised speech representation learning** model whose goal
is to produce 768-dimensional embeddings from raw audio that capture emotional
content. It is built on the data2vec 2.0 framework and uses a teacher-student
paradigm with masked prediction as the core pre-training objective.

The key insight: instead of hand-crafting emotion features (like MFCCs, pitch,
energy), train a deep neural network on emotional speech data to automatically
learn what features matter for emotion. The result is a frozen encoder that produces
emotionally discriminative 768-dim vectors at 50Hz from raw audio — on top of which
a simple 2-layer linear classifier can achieve strong emotion recognition.

**This codebase is the inference/downstream repo.** The full pre-training code
lives in the fairseq framework. The checkpoint `emotion2vec_base.pt` is the result
of pre-training and is loaded here for feature extraction and downstream tasks.

---

## 2. Repository Structure

```
emotion2vec/
├── checkpoints/
│   └── emotion2vec_base.pt          # pre-trained model weights
├── iic/emotion2vec_base/
│   └── config.yaml                  # full model configuration (hyperparameters)
├── upstream/                        # pre-training architecture code
│   ├── models/
│   │   ├── emotion2vec.py           # main model class (Data2VecMultiModel)
│   │   ├── audio.py                 # AudioEncoder: CNN + positional enc + prenet
│   │   ├── base.py                  # ModalitySpecificEncoder: masking, alibi, EMA
│   │   ├── modules.py               # AltBlock, AltAttention, BlockEncoder, Decoder1d
│   │   └── config.py                # Data2VecMultiConfig dataclass
│   └── tasks/
│       └── audio_pretraining.py     # fairseq task: data loading, multi-corpus
├── iemocap_downstream/              # downstream classification
│   ├── model.py                     # BaseModel: 2-layer linear classifier
│   ├── main.py                      # 5-fold CV training loop
│   ├── data.py                      # SpeechDataset, feature loading
│   ├── utils.py                     # train/eval functions, WA/UA/F1 metrics
│   └── scripts/
│       └── emotion2vec_speech_features.py  # batch feature extraction
└── scripts/
    └── extract_features.py          # single-file feature extraction
```

---

## 3. Stage 1 — CNN Feature Extractor

### What it is

A 7-layer 1D convolutional network that operates **directly on the raw waveform**.
No STFT, no mel-spectrogram, no hand-crafted features. The CNN learns what to
extract end-to-end from emotional speech data.

**Architecture borrowed from wav2vec 2.0** — the class `ConvFeatureExtractionModel`
is imported from `fairseq.models.wav2vec`. But the weights are NOT wav2vec weights.
They are trained from scratch on emotion data. Same blueprint, completely different
learned values.

### Code location

- Spec defined:   `upstream/models/audio.py:26-32`
- Constructed:    `upstream/models/audio.py:63-71`
- Invoked:        `upstream/models/base.py:192` inside `local_features()`
- Implementation: `fairseq/models/wav2vec/wav2vec2.py:844-922`

### The conv layer specification

```python
# audio.py:27
"[(512, 10, 5)] + [(512, 3, 2)] * 4 + [(512,2,2)] + [(512,2,2)]"
# format: (out_channels, kernel_size, stride)
```

| Layer | (out, kernel, stride) | Notes |
|-------|-----------------------|-------|
| 1 | (512, 10, 5) | wide kernel, captures ~10ms window |
| 2 | (512, 3, 2) | |
| 3 | (512, 3, 2) | |
| 4 | (512, 3, 2) | |
| 5 | (512, 3, 2) | |
| 6 | (512, 2, 2) | |
| 7 | (512, 2, 2) | |

### Each conv block structure (mode = "layer_norm")

```
Conv1d(n_in, 512, kernel, stride, bias=False)   ← Kaiming normal init
Dropout(0.0)
TransposeLast() → LayerNorm(512) → TransposeLast()
GELU()
```

### Downsampling factor

Starting from 16,000 samples (1 second at 16kHz):

| Layer | L_in  | kernel | stride | L_out |
|-------|-------|--------|--------|-------|
| 1     | 16000 | 10     | 5      | 3199  |
| 2     | 3199  | 3      | 2      | 1599  |
| 3     | 1599  | 3      | 2      | 799   |
| 4     | 799   | 3      | 2      | 399   |
| 5     | 399   | 3      | 2      | 199   |
| 6     | 199   | 2      | 2      | 99    |
| 7     | 99    | 2      | 2      | 49    |

**16,000 samples → 49 frames ≈ 326× downsampling → ~50Hz frame rate (20ms/frame)**

Formula per layer: `floor((L_in - kernel) / stride + 1)`

### What the CNN extracts

- Layer 1-2: fine-grained temporal edges, onset/offset boundaries (low-level)
- Layer 3-5: phoneme-like patterns, short-term spectral shape (mid-level)
- Layer 6-7: longer context combinations (higher-level)
- Final output: 512-dim acoustic embedding at 50Hz

### The `local_features()` function — base.py:189-202

```python
def local_features(self, features):
    # features = raw waveform [B, T_samples]

    if self.local_grad_mult > 0:
        if self.local_grad_mult == 1.0:
            x = self.local_encoder(features)        # full gradients into CNN
        else:
            x = GradMultiply.apply(
                self.local_encoder(features), self.local_grad_mult
            )                                        # dampened gradients
    else:
        with torch.no_grad():
            x = self.local_encoder(features)        # CNN frozen

    x = self.project_features(x)                    # 512 → 768
    return x
```

With `local_grad_mult: 1.0` (config.yaml:79), the CNN trains normally with full
gradients. Setting to 0 would freeze the CNN entirely.

---

## 4. Stage 2 — Projection (512 → 768)

### Why we need this

The CNN outputs 512-dim features. The transformer expects 768-dim input. These
are different by design:

- CNN is narrow (512) for efficient strided processing of long waveforms
- Transformer is wide (768) because attention needs rich representation space
- The projection is the **modality adapter** — bridges the two worlds

In the original data2vec 2.0 framework, the 8 main transformer blocks are
modality-agnostic (shared across audio/text/vision). They all expect `embed_dim=768`.
The projection maps audio's native 512 into that shared space.

### Code location — audio.py:73-77

```python
project_features = nn.Sequential(
    TransposeLast(),              # [B, 512, T] → [B, T, 512]  (channel-first to last)
    nn.LayerNorm(512),            # normalize across 512 channels (stabilize CNN variance)
    nn.Linear(512, 768)           # learned weight matrix [512, 768] = 393,216 params
)
```

No activation after the Linear — pure linear remap. The LayerNorm before it
stabilizes CNN output variance, making the linear projection and subsequent
transformer layer norms more effective.

### Shape summary

```
[B, 512, T_frames]   CNN output (channel-first)
      ↓ TransposeLast
[B, T_frames, 512]
      ↓ LayerNorm(512)
[B, T_frames, 512]
      ↓ Linear(512 → 768)
[B, T_frames, 768]   ready for transformer
```

---

## 5. Stage 3 — Positional Encoding

There are **two separate positional encoding mechanisms** in emotion2vec. They
work differently and are added at different stages.

### A) Relative Conv Positional Encoder (added to token embeddings)

**Location:** `upstream/models/audio.py:79-102` (construction),
`upstream/models/base.py:258-275` (application)

A stack of 5 depthwise Conv1d layers:

```python
# 5 sequential blocks, each:
nn.Conv1d(768, 768, kernel=19, padding=9, groups=16)
SamePad(19)
TransposeLast() → LayerNorm(768) → TransposeLast()
GELU()
```

This is a **learned, relative positional encoder** — it encodes neighborhood
structure, not absolute position. The convolution sees a local window of frames
and learns what position patterns matter.

**When it is added:**
```python
# base.py:258-265
x_pos = self.relative_positional_encoder(x)   # compute positional signal on masked x
# then add only to unmasked tokens:
x = x_unmasked + gather_unmasked(x_pos, mask_info)
```

Key: positional encoding is computed AFTER masking is decided, added BEFORE the
prenet transformer blocks.

### B) ALiBi Bias (added inside every attention block, NOT to embeddings)

**Location:** `upstream/models/base.py:538-604` (computation),
`upstream/models/modules.py:306-309` (application inside attention)

```python
# modules.py:306-309 — inside AltAttention.forward()
if alibi_bias is not None:
    attn = attn.type_as(alibi_bias)
    attn[:, :alibi_bias.size(1)] += alibi_bias   # added to QK logits, not to x
```

ALiBi adds a **distance-based bias to attention logits**. For each attention head,
frames that are farther apart get a larger negative penalty, discouraging
long-range attention. The slopes are learned per-head (`learned_alibi_scale_per_head:
true`, config.yaml:85), so different heads specialize in different ranges.

**This is NOT added to the token embeddings** — it directly modifies the attention
score matrix [B, H, T, T] before softmax.

---

## 6. Stage 4 — Masking

### What is masked and why

Masking is the **core self-supervised learning mechanism**. 50% of audio frames
are masked (zeroed out) before the transformer sees them. The transformer must
then predict what the masked frames should look like — forcing it to learn the
underlying structure of emotional speech.

**Location:** `upstream/models/base.py:355-410` (`compute_mask()`),
`base.py:442-470` (`apply_mask()`)

### Masking parameters (config.yaml:66-75)

```yaml
mask_prob: 0.5          # mask 50% of frames
mask_length: 5          # in contiguous spans of 5 frames
encoder_zero_mask: true # zero out masked frames (not noise)
mask_channel_prob: 0.0  # no channel masking
inverse_mask: false
mask_prob_adjust: 0.05  # small random variation in mask probability
```

### How it works

```python
# base.py:386-403
mask = compute_mask_indices(
    (B, T),
    padding_mask,
    mask_prob=0.5,
    mask_length=5,      # contiguous spans of 5 frames
    min_masks=1,
    require_same_masks=True,
)
mask = torch.from_numpy(mask).to(device=x.device)
```

Then apply (zero out):
```python
# base.py:447-449
if cfg.encoder_zero_mask:
    x = x * (1 - mask.type_as(x).unsqueeze(-1))  # zero masked frames
```

### MAE efficiency trick

After masking, **only unmasked tokens are kept** and fed through the transformer:
```python
# base.py:262-263
x = mask_info.x_unmasked   # [B, ~T/2, 768] — only ~50% of frames
```

This halves the transformer compute cost. The student only processes what it can
see, then its output at visible positions is compared against teacher targets.

---

## 7. Stage 5 — The Transformer Blocks (Prenet + Main)

### Overall structure

12 total `AltBlock`s split into two groups:

| Group | Blocks | Location | Type |
|-------|--------|----------|------|
| Prenet | 4 | `AudioEncoder` (modality-specific) | `BlockEncoder` in audio.py:107-118 |
| Main | 8 | `Data2VecMultiModel` (shared) | `self.blocks` in emotion2vec.py:75 |

### What "modality-specific" vs "shared" means

The prenet belongs to the AudioEncoder — it processes audio-specific features and
builds local acoustic context. The 8 main blocks are designed to be modality-agnostic
(in data2vec 2.0 they handle audio, text, or vision all with the same weights).
The projection (512→768) and prenet are what make audio compatible with the shared
encoder.

### AltBlock — modules.py:184-249

Each block is a standard pre-norm or post-norm transformer block:

```python
# post-norm (layer_norm_first: false, which is this repo's config)
def forward(self, x, padding_mask=None, alibi_bias=None):
    # Multi-head self-attention + residual
    x = x + self.drop_path(self.attn(self.norm1(x), padding_mask, alibi_bias))
    # FFN + residual
    r = x = self.mlp(self.norm2(x))
    t = x                               # t = target signal for EMA loss
    x = r + self.drop_path(self.post_mlp_dropout(x))
    if not self.ffn_targets:
        t = x
    return x, t    # x = input to next block, t = used for teacher targets
```

### AltAttention — modules.py:252-322

**Multi-head self-attention** — Q, K, V all come from the same input sequence x.
Not cross-attention (which would require two sequences).

```python
# modules.py:282-291
qkv = self.qkv(x)   # Linear(768, 768*3) — single projection for Q, K, V
qkv = qkv.reshape(B, N, 3, num_heads, head_dim).permute(2,0,3,1,4)
q, k, v = qkv[0], qkv[1], qkv[2]

# scaled dot-product attention
q = q * self.scale          # scale = head_dim^(-0.5) = 64^(-0.5) = 0.125
attn = q @ k.transpose(-2, -1)   # [B, H, T, T] — every frame vs every frame
attn += alibi_bias                # add positional bias
attn = attn.softmax(dim=-1)
x = (attn @ v).transpose(1,2).reshape(B, N, C)
```

### Transformer configuration

| Parameter | Value |
|-----------|-------|
| embed_dim | 768 |
| num_heads | 12 |
| head_dim | 768 / 12 = 64 |
| mlp_ratio | 4.0 → FFN hidden dim = 3072 |
| encoder_dropout | 0.1 |
| attention_dropout | 0.1 |
| layer_norm_first | false (post-norm) |
| num extra tokens | 10 (learnable, prepended, stripped at output) |

### Shape through the transformer

```
[B, ~T/2, 768]       after masking (only unmasked tokens)
      ↓ prepend 10 extra tokens
[B, ~T/2 + 10, 768]
      ↓ 4× AltBlock (prenet)    — modality-specific local context
[B, ~T/2 + 10, 768]
      ↓ dropout
      ↓ 8× AltBlock (main)      — shared global context
[B, ~T/2 + 10, 768]
      ↓ LayerNorm
      ↓ strip 10 extra tokens
[B, ~T/2, 768]        final student output
```

Shape is **identical at every block** — transformers are shape-preserving.
The values change at every block (deeper contextualization), not the shape.

### What each additional block buys

```
After block 1-2:   low-level acoustic patterns (energy, pitch boundaries)
After block 4-6:   mid-level patterns (prosody, phoneme-like structure)
After block 10-12: high-level semantics (emotional tone, speaker state)
```

This is why the EMA teacher uses the top 8 layers — they carry the most
emotionally meaningful abstract signal. Early layers are still too low-level.

### 12 layers ≠ 12 features

A common misconception: "12 layers = 12 features learnt."

**Correct understanding:**
- 12 layers = 12 sequential processing stages of the same [B, T, 768] tensor
- Number of features = **768** (the embed_dim)
- Each of the 768 dimensions encodes a different learned feature
- More blocks = **deeper abstraction** of the same 768 features
- More embed_dim = **wider representation** (more features simultaneously)

---

## 8. Stage 6 — EMA Teacher-Student Learning

### The core concept

Two networks with identical architecture run in parallel during pre-training:

**Student** — sees masked audio, learns via gradient descent
**Teacher** — sees full unmasked audio, updated via EMA (no gradients)

The student must predict what the teacher's output looks like at every position
it processed. This forces the student to reconstruct full-audio representations
from partial input.

### Note: EMA code is NOT in this repo

This repo is the inference/downstream repo. Evidence:
- `emotion2vec.py:65`: `self.ema = None` — never populated
- `emotion2vec.py` forward when `features_only=False` has **no return statement**

The full EMA training code was in the fairseq pre-training pipeline. The
checkpoint `emotion2vec_base.pt` is its output.

### EMA update rule

```
θ_teacher = ema_decay × θ_teacher + (1 - ema_decay) × θ_student
```

With config.yaml settings:
```yaml
ema_decay: 0.999          # teacher updates very slowly
ema_end_decay: 0.99999    # becomes even slower over time
ema_anneal_end_step: 20000
ema_encoder_only: false   # update entire model, not just encoder
```

The teacher is a **smoothed, lagging version** of the student. It changes slowly
so the targets are stable. If the teacher updated as fast as the student, the
student would chase a randomly moving target and learn nothing.

### What the teacher produces as targets

```yaml
average_top_k_layers: 8          # average outputs of top-8 transformer blocks
instance_norm_target_layer: true  # normalize each layer output before averaging
```

Teacher target = InstanceNorm(average of top-8 layer outputs from teacher)

Each `AltBlock` returns `(x, t)` — `t` is the layer output used as the target
signal. See `modules.py:235-249`.

### What is input and what is predicted

```
TEACHER:
  Input:  full unmasked audio [B, T_samples]
  Output: top-8 layer average, InstanceNorm'd → TARGET [B, T, 768]

STUDENT:
  Input:  masked audio (50% zeroed) [B, T_samples]
  Output: transformer output at unmasked positions → PREDICTION [B, ~T/2, 768]

LOSS (d2v_loss):
  L2 or smooth-L1 between student prediction and teacher target
  computed only at positions the student processed (unmasked positions)
```

---

## 9. The Two Losses

### d2v_loss — self-supervised, no labels required

Frame-level loss. Student output at each unmasked position vs teacher target
at the same position.

```
student_output[t] ≈ teacher_target[t]   for each unmasked frame t
```

Uses L2 loss (loss_beta: 0.0 means L2, not smooth-L1).

**This loss has no emotion labels.** It forces the model to deeply understand
the structure of the speech signal. Because the training data IS emotional speech,
the model automatically learns emotionally relevant features.

### cls_loss — supervised, uses emotion labels

Utterance-level loss. The transformer output is mean-pooled to get a single
utterance vector, then passed through a classifier head trained against emotion
labels directly.

```
[B, T, 768] → mean pool → [B, 768] → classifier → [B, n_emotions]
                                                         ↓
                                              CrossEntropy vs emotion labels
```

`cls_type: chunk` in config.yaml:52 means the utterance is chunked and
classified chunk-by-chunk, not just the full utterance at once.

The classifier head used for cls_loss is **thrown away after pre-training**.
It was only a training signal.

### Combined training objective

```
total_loss = 1.0 × d2v_loss + 1.0 × cls_loss + 0.0 × recon_loss
```

Both weighted equally (config.yaml:45-47). recon_loss (reconstruction) is
disabled.

### Why the model learns emotion without labels (d2v_loss alone)

If training data is emotional speech, and you force the model to deeply understand
every frame of every utterance:

```
Bad features (e.g. random): angry ● ● sad ● happy ● neutral → all mixed
Good features (post-training): angry●●● happy●●● neutral●●● sad●●● → clustered
```

The model WILL learn emotion because emotion IS the dominant structure in emotional
speech data — it's encoded in pitch, energy, rhythm, timbre, and duration patterns
that the model is forced to capture by the d2v_loss objective.

---

## 10. What Pre-training Actually Teaches

Pre-training transforms randomly initialized weights → weights that encode
emotionally meaningful representations.

```
RANDOMLY INITIALIZED WEIGHTS
        ↓
Feed masked audio to student
Feed full audio to teacher
Compute loss: d2v_loss + cls_loss
Backprop → update student weights
EMA update → slowly update teacher from student
        ↓
Repeat for 100,000 steps (max_update: 100000 in config.yaml)
        ↓
SAVE STUDENT WEIGHTS → emotion2vec_base.pt
Teacher is discarded.
```

The checkpoint is the student network. The CNN + 12 transformer blocks now
produce 768-dim vectors where similar emotions cluster together in the feature
space, even for speakers and utterances never seen during training.

---

## 11. Downstream Classification

### Feature extraction (done once, offline)

The pre-trained encoder is loaded and frozen. Every audio file is processed
once and the output saved to disk.

**scripts/extract_features.py:56-57:**
```python
feats = model.extract_features(source, padding_mask=None)
feats = feats['x'].squeeze(0).cpu().numpy()   # [T_frames, 768]
np.save(target_file, feats)
```

Frame-level: save [T_frames, 768]
Utterance-level: np.mean(feats, axis=0) → [768]

**iemocap_downstream/scripts/emotion2vec_speech_features.py:**
Batch version — reads a TSV manifest file, processes all files, appends features
to a single concatenated .npy using NpyAppendArray.

Output files:
- `train.npy`:     [total_frames, 768] — all utterances concatenated
- `train.lengths`: [n_samples] — frame count per utterance
- `train.emo`:     [n_samples] — emotion label per utterance

### The downstream model (model.py:4-21)

```python
class BaseModel(nn.Module):
    def __init__(self, input_dim=768, output_dim=4):
        self.pre_net  = nn.Linear(768, 256)    # 196,608 params
        self.post_net = nn.Linear(256, 4)      # 1,024 params
        self.activate = nn.ReLU()

    def forward(self, x, padding_mask=None):
        x = self.activate(self.pre_net(x))     # [B, T, 768] → [B, T, 256]

        # masked mean pooling over time dimension
        x = x * (1 - padding_mask.unsqueeze(-1).float())   # zero pad positions
        x = x.sum(dim=1) / (1-padding_mask.float()).sum(dim=1, keepdim=True)
        # [B, T, 256] → [B, 256]   (mean of real frames only)

        x = self.post_net(x)                   # [B, 256] → [B, 4]
        return x                               # logits for 4 emotion classes
```

### Parameter comparison

```
emotion2vec encoder (frozen):   ~90,000,000 parameters
Downstream classifier (trained):    197,632 parameters  (~0.2% of encoder)
```

The classifier is trivially small because the encoder already did all the
representational work.

### Why 2 linear layers is enough

Pre-training forced the 768-dim vectors to cluster by emotion. The 2 linear layers
just need to find the right hyperplane to separate those clusters. If the features
were random, no number of linear layers would work. Because they're not random —
they're emotionally structured — even 2 layers suffice.

### Training setup (main.py)

```python
label_dict = {'ang': 0, 'hap': 1, 'neu': 2, 'sad': 3}   # 4 emotion classes
n_samples   = [1085, 1023, 1151, 1031, 1241]              # per IEMOCAP session

# 5-fold leave-one-session-out cross-validation
for fold in [0, 1, 2, 3, 4]:
    # hold out session `fold` as test set
    model     = BaseModel(input_dim=768, output_dim=4)
    optimizer = RMSprop(model.parameters(), lr=5e-4, momentum=0.9)
    scheduler = CyclicLR(optimizer, base_lr=5e-4, max_lr=1e-3, step_size_up=10)
    criterion = CrossEntropyLoss()

    for epoch in range(100):
        train_one_epoch(...)
        val_wa, val_ua, val_f1 = validate_and_test(...)
        if val_wa > best_val_wa:
            save_checkpoint(model)

    # test on held-out session with best checkpoint
    test_wa, test_ua, test_f1 = validate_and_test(model, test_loader)
```

Metrics: WA (weighted accuracy), UA (unweighted accuracy), F1 (weighted F1).

---

## 12. The Two Masks — Critical Distinction

This is one of the most important distinctions in the codebase. There are TWO
completely different masking operations with different purposes.

### Mask 1 — Pre-training mask (base.py:355-410)

| Property | Value |
|----------|-------|
| Purpose | Create self-supervised learning signal |
| What is masked | 50% of REAL audio frames |
| How | Zero out contiguous spans of 5 frames |
| Applied to | Token embeddings before transformer |
| Goal | Force student to predict masked content from context |

### Mask 2 — Padding mask (model.py:16-18)

| Property | Value |
|----------|-------|
| Purpose | Correct average pooling in batches |
| What is masked | Fake zero frames added for batch alignment |
| How | Exclude padding positions from mean computation |
| Applied to | After linear layer, before mean pool |
| Goal | Compute accurate utterance representation |

### Why padding mask is needed

Utterances in a batch have different lengths. PyTorch needs rectangular tensors:

```
utterance 1: [f1, f2, f3, f4, f5, f6, f7, f8]   length 8 (real)
utterance 2: [f1, f2, f3,  0,  0,  0,  0,  0]   length 3 + 5 padding zeros
utterance 3: [f1, f2, f3, f4, f5,  0,  0,  0]   length 5 + 3 padding zeros
```

Without padding mask: mean includes zeros → corrupted utterance representation
With padding mask:

```python
x = x * (1 - padding_mask.unsqueeze(-1).float())   # zero padding positions
x = x.sum(dim=1) / real_frame_count                # divide by real frames only
```

---

## 13. Layers vs Features — Common Misconception

**WRONG:** "12 layers = 12 features learnt"

**CORRECT understanding:**

| Concept | What it controls |
|---------|-----------------|
| Number of blocks (12) | Depth of processing — how many times features are refined |
| embed_dim (768) | Width of representation — how many features are encoded simultaneously |
| Number of heads (12) | How many attention patterns each block can learn |

More blocks → deeper abstraction of the SAME 768 features
More embed_dim → more features can be encoded in parallel

At each timestep `t`, the output is a **768-dimensional vector** where each of
the 768 numbers captures a different learned aspect of the audio at that moment
(energy, pitch, spectral shape, emotional tone, etc.).

The 12 blocks each transform [B, T, 768] → [B, T, 768]. Shape never changes.
Only the depth of understanding embedded in those 768 numbers increases.

---

## 14. Full End-to-End Pipeline

### Pre-training (done externally, result = emotion2vec_base.pt)

```
Emotional speech corpus WITH emotion labels
            ↓
  ┌─────── STUDENT ──────────────────────────────────────────────┐
  │  raw wav [B, T_samples]                                      │
  │      ↓ CNN (7 conv layers, layer_norm mode)    audio.py:66   │
  │  [B, 512, T_frames]                                          │
  │      ↓ LayerNorm(512) + Linear(512→768)        audio.py:73   │
  │  [B, T_frames, 768]                                          │
  │      ↓ compute_mask (50%, spans of 5)          base.py:355   │
  │      ↓ relative positional encoder             base.py:258   │
  │      ↓ keep only unmasked tokens               base.py:262   │
  │  [B, ~T/2, 768]                                              │
  │      ↓ prepend 10 extra tokens                 base.py:301   │
  │      ↓ 4-block prenet (AltBlock)               audio.py:112  │
  │      ↓ dropout                                               │
  │      ↓ 8-block main transformer (AltBlock)     emotion2vec:136│
  │  [B, ~T/2, 768]  ← student predictions                      │
  └──────────────────────────────────────────────────────────────┘
            ↓ d2v_loss (L2 vs teacher targets at same positions)
            ↓ cls_loss (CrossEntropy vs emotion labels)
            ↓ backprop → student weights updated

  ┌─────── TEACHER (EMA copy, no gradients) ─────────────────────┐
  │  raw wav [B, T_samples]  ← FULL, no masking                  │
  │      ↓ same CNN + transformer architecture                   │
  │  top-8 layer outputs → average → InstanceNorm                │
  │  [B, T, 768]  ← teacher targets                              │
  └──────────────────────────────────────────────────────────────┘
            ↑ EMA update: θ_t = 0.999*θ_t + 0.001*θ_s each step

Repeat 100,000 steps → save student weights → emotion2vec_base.pt
```

### Inference / Feature Extraction

```
raw wav (16kHz mono)
    ↓ optional: F.layer_norm(source, source.shape)   # normalize
    ↓ model.extract_features(source, mask=False)     # no masking at inference
    ↓ feats['x'].squeeze(0)                          # [T_frames, 768]
    ↓ frame-level: save as-is
      utterance-level: np.mean(axis=0) → [768]
    ↓ np.save(target_file, feats)
```

### Downstream Training

```
.npy features [T_frames, 768]
    ↓ SpeechDataset: load, pad to batch max length, create padding mask
    ↓ BaseModel:
        Linear(768→256) + ReLU
        masked mean pool over time → [B, 256]
        Linear(256→4)
    ↓ CrossEntropyLoss vs {angry=0, happy=1, neutral=2, sad=3}
    ↓ RMSprop(lr=5e-4, momentum=0.9) + CyclicLR
    ↓ 100 epochs, 5-fold LOSO-CV on IEMOCAP
    ↓ metrics: WA, UA, F1
```

---

## 15. Key File Reference Map

| Component | File | Lines |
|-----------|------|-------|
| Model registration | upstream/models/emotion2vec.py | 23-24 |
| Main forward pass | upstream/models/emotion2vec.py | 97-175 |
| extract_features API | upstream/models/emotion2vec.py | 177-188 |
| CNN spec string | upstream/models/audio.py | 26-32 |
| CNN construction | upstream/models/audio.py | 63-71 |
| Projection 512→768 | upstream/models/audio.py | 73-77 |
| Conv positional encoder | upstream/models/audio.py | 79-102 |
| Prenet (4 AltBlocks) | upstream/models/audio.py | 107-118 |
| Padding mask downsampling | upstream/models/audio.py | 140-182 |
| local_features() | upstream/models/base.py | 189-202 |
| contextualized_features() | upstream/models/base.py | 204-329 |
| Masking logic | upstream/models/base.py | 355-410 |
| Mask application (zero-out) | upstream/models/base.py | 442-470 |
| ALiBi bias computation | upstream/models/base.py | 538-604 |
| AltBlock transformer | upstream/models/modules.py | 184-249 |
| AltAttention (MHSA) | upstream/models/modules.py | 252-322 |
| BlockEncoder (prenet runner) | upstream/models/modules.py | 63-97 |
| Decoder1d | upstream/models/modules.py | 126-181 |
| EMA config | upstream/models/config.py | 56-71 |
| Loss weights config | upstream/models/config.py | 92-94 |
| All hyperparameters | iic/emotion2vec_base/config.yaml | 1-106 |
| Pre-training task | upstream/tasks/audio_pretraining.py | 42-109 |
| Multi-corpus loading | upstream/tasks/audio_pretraining.py | 174-211 |
| Downstream classifier | iemocap_downstream/model.py | 1-21 |
| 5-fold CV training | iemocap_downstream/main.py | 28-95 |
| Feature dataset | iemocap_downstream/data.py | 47-131 |
| Single-file extraction | scripts/extract_features.py | 26-69 |
| Batch extraction | iemocap_downstream/scripts/emotion2vec_speech_features.py | 44-119 |

---

*Generated from a complete walkthrough of the emotion2vec codebase.*
*All line numbers verified against the actual source files.*

# MEDUSA-IEMOCAP: Product Requirements Document

## 1. Project Overview

**Goal:** Replicate the MEDUSA framework adapted to IEMOCAP (4-class SER: angry/happy/neutral/sad).

**Reference:** arXiv:2506.09556v2, GitHub: [emopodntua/medusa](https://github.com/emopodntua/medusa)

**Key Adaptations from Original MEDUSA:**

| Dimension | MEDUSA (original) | MEDUSA-IEMOCAP |
|-----------|-------------------|----------------|
| Dataset | MSP-Podcast (~20k utts) | IEMOCAP (~5531 utts) |
| Classes | 8 categorical emotions | 4: ang/hap/neu/sad |
| Evaluation | 90/10 random split | Sessions 1-4 train / Session 5 test |
| Soft targets | MSP-Podcast annotator votes | IEMOCAP EmoEvaluation/*.txt per-annotator votes |
| AVD regression | Arousal/valence/dominance 1-7 | Activation/valence/dominance 1-5 |
| Text transcripts | Whisper ASR on podcast audio | Whisper ASR on IEMOCAP audio |
| hidden_dim | 1024 | 512 default (sweep: 256/512/1024) |
| Framework | Bare PyTorch | PyTorch Lightning |
| Experiment tracking | Custom CSV | Weights & Biases |

**What is NOT changed:**
- DeepSER architecture (DeepLeg, fusion legs, output heads)
- 4-stage pipeline (Stage 1 full → Stage 2 balanced → Stage 3 meta-cls → Stage 4 model soup)
- 14-model ensemble (Table 1 SSL combos, adapted to 4-class head)
- Manifold MixUp, soft targets, AdamW optimizer, balanced sampling
- Feature extraction: offline pre-extraction with frozen SSL encoders

---

## 2. High-Level Pipeline

```
IEMOCAP Audio + EmoEvaluation labels
    │
    ├─ [PHASE 1] Data Preparation
    │     parse_iemocap.py → data/labels/{train,test}.csv
    │     columns: utterance_id, wav_path, hard_label,
    │              soft_ang/hap/neu/sad, activation, valence, dominance, session, split
    │
    ├─ [PHASE 2] ASR Transcription  (Whisper-large-v3, GPU 0)
    │     audio/*.wav → transcriptions/{utt_id}.txt
    │
    ├─ [PHASE 3] SSL Feature Extraction  (frozen, run ONCE)
    │     ├─ WavLM-Large      → features/audio_feats/wavlm-large/{utt_id}.npy    [T, 1024]
    │     ├─ HuBERT-Large     → features/audio_feats/hubert-large/{utt_id}.npy   [T, 1024]
    │     ├─ Whisper-v3 enc   → features/audio_feats/whisper-large-v3/{utt_id}.npy [T, 1280]
    │     ├─ RoBERTa-Large    → features/text_feats/roberta-large/{utt_id}.npy   [T_tok, 1024]
    │     └─ ModernBERT-Large → features/text_feats/modernbert-large/{utt_id}.npy [T_tok, 1024]
    │
    ├─ [PHASE 4] Stage 1+2: Train 14 DeepSER models  (2 GPUs in parallel)
    │     train_deepser.py configs/model_XX.yaml --gpu N
    │     Stage 1: full dataset, epochs 0-3
    │     Stage 2: balanced sampling, epochs 4+, lr drops to 1e-6
    │     Output: checkpoints/model_XX/best.ckpt
    │
    ├─ [PHASE 4b] Generate per-model prediction CSVs (both splits)
    │     eval_deepser.py --split train → results/model_XX_train_preds.csv  [sessions 1-4]
    │     eval_deepser.py --split test  → results/model_XX_test_preds.csv   [session 5]
    │     *** CRITICAL: meta-cls TRAINS on _train_preds.csv, EVALUATES on _test_preds.csv ***
    │
    ├─ [PHASE 5] Stage 3: Meta-Classifier  (single GPU)
    │     train_metacls.py configs/metacls.yaml
    │     Training input:   14 × _train_preds.csv → 98-dim feature vector (sessions 1-4)
    │     Validation input: 14 × _test_preds.csv  → 98-dim feature vector (session 5)
    │     Output: checkpoints/metacls_{seed}/best.ckpt
    │
    ├─ [PHASE 6] Stage 4: Model Soup
    │     model_soup.py --seeds 0 1 2 3 4 5
    │     Averages 6 meta-classifier checkpoints element-wise
    │     Output: checkpoints/metacls_soup.ckpt
    │
    └─ [PHASE 7] Final Evaluation
          eval_metacls.py → results/final_predictions.csv
          Metrics: macro-F1, WA, UA per class
```

---

## 3. Project File Structure

```
medusa_iemocap/
├── configs/
│   ├── model_01.yaml   # HuBERT + RoBERTa
│   ├── model_02.yaml   # WavLM + HuBERT + RoBERTa  (3-way)
│   ├── model_03.yaml   # WavLM + Whisper-audio + HuBERT  (3-way audio)
│   ├── model_04.yaml   # WavLM + ModernBERT
│   ├── model_05.yaml   # WavLM + RoBERTa  (seed 1)
│   ├── model_06.yaml   # WavLM + RoBERTa  (seed 2)
│   ├── model_07.yaml   # WavLM + RoBERTa  (seed 3)
│   ├── model_08.yaml   # WavLM + RoBERTa  (seed 4, best in paper)
│   ├── model_09.yaml   # Whisper-audio + ModernBERT  (seed 1)
│   ├── model_10.yaml   # Whisper-audio + ModernBERT  (seed 2)
│   ├── model_11.yaml   # Whisper-audio + RoBERTa  (seed 1)
│   ├── model_12.yaml   # Whisper-audio + RoBERTa  (seed 2)
│   ├── model_13.yaml   # Whisper-audio + WavLM  (audio-audio)
│   ├── model_14.yaml   # Whisper-audio + WavLM + ModernBERT  (3-way)
│   └── metacls.yaml    # Meta-classifier config
│
├── data/
│   ├── prepare_iemocap.py  # IEMOCAP parser → CSV labels
│   └── labels/
│       ├── train.csv       # ~4400 rows (sessions 1-4)
│       └── test.csv        # ~1100 rows (session 5)
│
├── features/
│   ├── audio_feats/
│   │   ├── wavlm-large/         # {utt_id}.npy  [T, 1024]
│   │   ├── hubert-large/        # {utt_id}.npy  [T, 1024]
│   │   └── whisper-large-v3/    # {utt_id}.npy  [T, 1280]
│   └── text_feats/
│       ├── roberta-large/       # {utt_id}.npy  [T_tok, 1024]
│       └── modernbert-large/    # {utt_id}.npy  [T_tok, 1024]
│
├── transcriptions/
│   └── {utt_id}.txt             # Whisper ASR output, one per utterance
│
├── net/
│   ├── __init__.py
│   ├── skeleton.py              # DeepSER nn.Module
│   ├── leg.py                   # DeepLeg nn.Module
│   └── pooling.py               # MaskedMeanPooling
│
├── utils/
│   ├── __init__.py
│   ├── dataset.py               # IEMOCAPDeepSERDataset, IEMOCAPMetaclsDataset
│   ├── collate.py               # collate_deepser, collate_metacls
│   ├── loss.py                  # ce_soft_loss, avd_mse_loss, manifold_mixup, compute_class_weights
│   └── metrics.py               # macro_f1, WA, UA, classification_report_iemocap
│
├── extract_audio_feats.py       # SSL audio feature extraction
├── extract_text_feats.py        # SSL text feature extraction
├── train_deepser.py             # PyTorch Lightning training (Stages 1+2)
├── eval_deepser.py              # DeepSER evaluation → prediction CSV
├── train_metacls.py             # Meta-classifier training (Stage 3)
├── eval_metacls.py              # Meta-classifier evaluation
├── model_soup.py                # Stage 4: average N meta-cls checkpoints
│
├── run_extraction.sh            # Full feature extraction pipeline
├── run_all_models.sh            # Train 14 models, 2 per GPU in parallel
│
├── results/
│   ├── {model_name}_train_preds.csv  # sessions 1-4 predictions → meta-cls TRAINING input
│   └── {model_name}_test_preds.csv   # session 5 predictions  → meta-cls VAL/EVAL input
│
├── checkpoints/
│   ├── model_01/ ... model_14/  # Lightning checkpoints
│   ├── metacls_seed0/ ... seed5/
│   └── metacls_soup.ckpt
│
├── requirements.txt
└── README.md
```

---

## 4. Component Specifications

---

### COMPONENT 1: IEMOCAP Data Preparation

**File:** `data/prepare_iemocap.py`

#### IEMOCAP Release Directory Structure (expected input)
```
IEMOCAP_full_release/
├── Session1/
│   ├── sentences/wav/
│   │   └── Ses01F_impro01/
│   │       ├── Ses01F_impro01_F000.wav
│   │       └── Ses01F_impro01_M001.wav ...
│   └── dialog/EmoEvaluation/
│       └── Ses01F_impro01.txt   ← per-evaluator annotation file
├── Session2/ ... Session5/
```

#### EmoEvaluation File Format
```
[START - END]  Ses01F_impro01_F000  neu  [2.5, 2.5, 2.5]
C-F1:   neu
C-F2:   ang
C-M1:   neu
A-F1:   neu;  2.5 2.5 2.5
A-F2:   ang;  4.0 1.5 3.5
```
Each utterance block: hard majority label + per-annotator categorical votes + per-annotator AVD ratings.

#### Output CSV Schema

**`data/labels/train.csv`** and **`data/labels/test.csv`**:

| Column | Type | Description |
|--------|------|-------------|
| utterance_id | str | e.g. `Ses01F_impro01_F000` |
| wav_path | str | Absolute path to .wav file |
| hard_label | int | 0=ang, 1=hap, 2=neu, 3=sad |
| soft_ang | float | Fraction of annotators who voted angry |
| soft_hap | float | Fraction voted happy |
| soft_neu | float | Fraction voted neutral |
| soft_sad | float | Fraction voted sad |
| activation | float | Mean activation rating across annotators |
| valence | float | Mean valence rating across annotators |
| dominance | float | Mean dominance rating across annotators |
| session | int | 1–5 |
| split | str | "train" (sessions 1-4) or "test" (session 5) |

#### Filtering Rules
- Keep utterances where majority hard label ∈ {ang, hap, neu, sad}
- Excited ("exc") merged with happy ("hap") if `--merge_excited` flag set (standard IEMOCAP practice)
- Discard: disgust, fear, surprise, frustration, other
- Soft label vectors must sum to 1.0 (renormalize after filtering invalid votes)

#### Function Signatures

```python
def parse_session(session_dir: str, valid_classes: list[str]) -> list[dict]:
    """Parse EmoEvaluation/*.txt for one session.
    Returns list of utterance dicts with all label fields."""

def build_soft_labels(
    evaluator_votes: list[str],
    valid_classes: list[str]
) -> dict[str, float]:
    """Convert per-annotator votes to soft probability vector.
    Ignores 'xxx', 'oth', and out-of-scope votes.
    Renormalizes over valid_classes only."""

def main(
    iemocap_root: str,
    output_dir: str,
    merge_excited: bool = True,
    test_session: int = 5,
) -> None:
    """Parse all sessions, write train.csv and test.csv."""
```

#### CLI
```bash
python data/prepare_iemocap.py \
  --iemocap_root /path/to/IEMOCAP_full_release \
  --output_dir data/labels/ \
  --merge_excited \
  --test_session 5
```

---

### COMPONENT 2: ASR Transcription

**File:** `utils/asr.py`

Runs `openai/whisper-large-v3` on all IEMOCAP .wav files. Produces one .txt per utterance.

#### Function Signatures

```python
def run_whisper_asr(
    wav_paths: list[str],
    output_dir: str,
    model_name: str = "openai/whisper-large-v3",
    device: str = "cuda:0",
    batch_size: int = 8,
    language: str = "english",
) -> None:
    """
    For each wav_path:
      1. Load audio at 16kHz → np.ndarray [T_samples]
      2. Run pipeline("automatic-speech-recognition", ...) via HuggingFace
      3. Write transcript string to output_dir/{utterance_id}.txt
    Note: This uses the DECODER for text generation.
          Audio ENCODER features are extracted separately in extract_audio_feats.py.
    """
```

#### CLI
```bash
python utils/asr.py \
  --wav_dir data/wavs/ \
  --output_dir transcriptions/ \
  --device cuda:0 \
  --batch_size 8
```

---

### COMPONENT 3: SSL Feature Extraction

#### Audio Feature Extraction — `extract_audio_feats.py`

**Supported models:**

| Model Key | HuggingFace ID | Layers | Frame Dim | Frame Rate | Output T |
|-----------|----------------|--------|-----------|------------|----------|
| `wavlm-large` | microsoft/wavlm-large | 25 | 1024 | 50Hz | variable (≈ duration × 50) |
| `hubert-large` | facebook/hubert-large-ls960-ft | 25 | 1024 | 50Hz | variable (≈ duration × 50) |
| `whisper-large-v3` | openai/whisper-large-v3 | 32 | 1280 | 50Hz | **fixed 1500 internally → truncate to T_real** |

> **Whisper encoder fixed-window constraint:** Whisper's encoder always processes a 30-second
> log-mel spectrogram window and produces exactly **1500 output frames** regardless of actual
> audio length (3000 mel frames ÷ 2-layer strided CNN). IEMOCAP utterances (avg ~3s) therefore
> produce ~150 real frames + ~1350 silence-encoded frames. These silence frames are **not zero**
> — the global transformer encoder has attended over the full 1500-position sequence — so a
> boolean padding mask would be only approximate.
>
> **Resolution: truncate at extraction time (Option 2).** After running the encoder, keep only
> the frames corresponding to real audio:
> ```
> n_real = min(1500, max(1, round(audio_samples / sr * 50) + 1))
> ```
> Save `features[:n_real, :]` as `[T_real, 1280]`. This gives Whisper the same variable-T
> interface as WavLM/HuBERT, requires no special handling in dataset/collator/DeepSER, and
> reduces storage ~10×. The truncated representations are still globally contextualized (the
> encoder already attended over all 1500 positions); we're only dropping the silence-derived
> positions from downstream pooling and fusion.
>
> The `+1` safety margin accounts for conv boundary rounding. Clamp at 1500.

**Layer strategy (--layers flag):**
- `last` → final hidden layer only → saves `[T, D]` per utterance (**default, recommended**)
- `last4` → sum of last 4 layers → saves `[T, D]`
- `all` → all layers stacked → saves `[num_layers, T, D]` (**~140GB for WavLM alone — avoid**)

**Disk estimates (IEMOCAP, avg T_real≈150 frames for Whisper, ~5531 utterances):**
- `last` mode: WavLM ~5.7 GB, HuBERT ~5.7 GB, Whisper-audio ~0.7 GB (not ~7.1 GB — truncation saves ~10×)
- `last4` mode: same size (layers summed before saving)
- `all` mode: WavLM ~143 GB — impractical

#### Function Signatures

```python
def load_ssl_model(
    model_name: str,
    device: str
) -> tuple:  # (model, feature_extractor)
    """Load pretrained model from HuggingFace. Enable output_hidden_states=True."""

def extract_audio_features(
    model_name: str,
    wav_dir: str,
    output_dir: str,
    device: str = "cuda:0",
    batch_size: int = 4,
    layers: str = "last",
    max_length_sec: float = 30.0,
) -> None:
    """
    For each .wav file:
      1. Load at 16kHz → torch.Tensor [T_samples], record n_samples
      2. For non-Whisper models: pad/truncate to max_length_sec if needed
         For whisper-large-v3:  always zero-pad to exactly 30s (fixed encoder contract)
      3. Run model(input_values, output_hidden_states=True)
      4. Extract per layers spec:
           last  → hidden_states[-1]         [T_enc, D]
           last4 → sum(hidden_states[-4:])   [T_enc, D]
           all   → stack(hidden_states)      [num_layers, T_enc, D]
      5. Whisper-only post-processing — truncate to real audio frames:
           n_real = min(1500, max(1, round(n_samples / sr * 50) + 1))
           features = features[:n_real, :]   # [T_real, 1280], typically 50-250 for IEMOCAP
           This removes silence-encoded frames so Whisper output has the same
           variable-T interface as WavLM/HuBERT. See Component 3 note for rationale.
      6. Save as np.float32 to output_dir/{utterance_id}.npy
         Final saved shape: [T_real, D]  (variable T for all models including Whisper)
    """

def split_long_audio(
    audio: torch.Tensor,
    sr: int,
    max_sec: float
) -> list[torch.Tensor]:
    """Chunk audio > max_sec to avoid OOM. Concatenate outputs after extraction.
    For Whisper: max_sec=30.0 means no chunking needed for IEMOCAP (all < 30s).
    Only applies to WavLM/HuBERT with very long audio."""
```

#### CLI
```bash
python extract_audio_feats.py \
  --model_name wavlm-large \
  --wav_dir data/wavs/ \
  --output_dir features/audio_feats/wavlm-large/ \
  --device cuda:0 \
  --layers last \
  --batch_size 4
```

---

#### Text Feature Extraction — `extract_text_feats.py`

**Supported models:**

| Model Key | HuggingFace ID | Layers | Token Dim |
|-----------|----------------|--------|-----------|
| `roberta-large` | FacebookAI/roberta-large | 25 | 1024 |
| `modernbert-large` | answerdotai/ModernBERT-large | 28 | 1024 |

**Input:** Directory of `.txt` files (one per utterance) from Whisper ASR
**Output:** `[T_tokens, 1024]` per utterance, saved as .npy

#### Function Signatures

```python
def extract_text_features(
    model_name: str,
    trans_dir: str,
    output_dir: str,
    device: str = "cuda:0",
    layers: str = "last",
    max_length: int = 512,
) -> None:
    """
    For each .txt file:
      1. Read transcript string
      2. Tokenize → input_ids [1, T_tokens]
      3. Run model(input_ids, output_hidden_states=True)
      4. Extract per layers spec (same as audio: last/last4/all)
      5. Remove [CLS] and [SEP] tokens
      6. Save as np.float32 to output_dir/{utterance_id}.npy
    """
```

#### CLI
```bash
python extract_text_feats.py \
  --model_name roberta-large \
  --trans_dir transcriptions/ \
  --output_dir features/text_feats/roberta-large/ \
  --device cuda:0 \
  --layers last
```

---

### COMPONENT 4: Dataset Classes

**File:** `utils/dataset.py`

#### `IEMOCAPDeepSERDataset(Dataset)`

```python
class IEMOCAPDeepSERDataset(Dataset):
    def __init__(
        self,
        csv_path: str,                  # data/labels/train.csv or test.csv
        feature_dirs: list[str],        # ["features/audio_feats/wavlm-large",
                                        #  "features/text_feats/roberta-large"]
        split: str = "train",           # filters rows where csv.split == split
        balance: bool = False,          # undersample majority classes
        num_classes: int = 4,
    ) -> None: ...

    def __getitem__(self, idx: int) -> tuple:
        """
        Returns:
          features:    list[torch.Tensor]  one per modality, shape [T_k, D_k]
          label_soft:  torch.Tensor [4]    soft probability vector
          label_avd:   torch.Tensor [3]    activation, valence, dominance (normalized 0-1)
          utt_id:      str
        """

    def __len__(self) -> int: ...

    def balance_dataset(self) -> None:
        """Undersample majority classes to match minority class count.
        Applied only when balance=True at init time."""
```

**Notes:**
- Utterance ID is the stem of the .npy filename (e.g. `Ses01F_impro01_F000`)
- AVD values normalized from [1,5] → [0,1] before returning
- If a feature .npy file is missing for an utterance, skip with warning

#### `IEMOCAPMetaclsDataset(Dataset)`

> **Leakage prevention:** The meta-classifier must be trained on sessions 1-4 predictions
> and validated/evaluated on session 5 predictions. These are distinct CSV sets:
> - Training:   `*_train_preds.csv` (generated by `eval_deepser.py --split train`)
> - Evaluation: `*_test_preds.csv`  (generated by `eval_deepser.py --split test`)
>
> Never mix `_train_preds.csv` with `data/labels/test.csv`, or `_test_preds.csv` with
> `data/labels/train.csv` — utterance IDs must align between gt_csv and pred_csvs.

```python
class IEMOCAPMetaclsDataset(Dataset):
    def __init__(
        self,
        gt_csv_path: str,               # MUST match split:
                                        #   split="train" → data/labels/train.csv
                                        #   split="test"  → data/labels/test.csv
        pred_csv_paths: list[str],      # 14 DeepSER prediction CSVs — MUST match split:
                                        #   split="train" → results/*_train_preds.csv × 14
                                        #   split="test"  → results/*_test_preds.csv  × 14
        balance: bool = False,
    ) -> None:
        """
        Loads gt_csv_path and aligns all pred_csv_paths by utterance_id.
        Raises ValueError if any pred CSV is missing utterance IDs that exist in gt_csv.
        Raises ValueError if any pred CSV is from the wrong split (detected by checking
          that utterance_id session numbers match the gt_csv session column).
        """

    def __getitem__(self, idx: int) -> tuple:
        """
        Returns:
          preds:       torch.Tensor [N_models * 7]  # 14 × (4 emo softmax + 3 avd) = 98 dims
          label_soft:  torch.Tensor [4]
          label_avd:   torch.Tensor [3]
          utt_id:      str

        Per model's contribution: softmax(p_ang, p_hap, p_neu, p_sad) + (pred_act, pred_val, pred_dom)
        """

    def softmax_emo_preds(self, row: pd.Series) -> np.ndarray:
        """Apply softmax to the 4 emotion logits, keep 3 AVD values raw. Returns [7]."""
```

**Prediction CSV schema** (output of eval_deepser.py):
```
utterance_id, p_ang, p_hap, p_neu, p_sad, pred_act, pred_val, pred_dom
Ses01F_impro01_F000, 0.12, 0.07, 0.74, 0.07, 0.41, 0.52, 0.48   ← _train_preds.csv
Ses05F_impro01_F000, 0.71, 0.03, 0.21, 0.05, 0.62, 0.38, 0.55   ← _test_preds.csv
```

**`train_metacls.py` DataLoader setup:**
```python
# ── Training: sessions 1-4 predictions ───────────────────────────────────────
train_dataset = IEMOCAPMetaclsDataset(
    gt_csv_path=config.data.train_csv,           # data/labels/train.csv
    pred_csv_paths=config.data.train_pred_csvs,  # results/*_train_preds.csv × 14
    balance=True,                                # oversample minority classes
)

# ── Validation: session 5 predictions ────────────────────────────────────────
val_dataset = IEMOCAPMetaclsDataset(
    gt_csv_path=config.data.test_csv,            # data/labels/test.csv
    pred_csv_paths=config.data.test_pred_csvs,   # results/*_test_preds.csv × 14
    balance=False,
)
```

---

### COMPONENT 5: Collate Functions

**File:** `utils/collate.py`

```python
def collate_deepser(
    batch: list[tuple],
    pad_value: float = 0.0,
) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor, list[torch.Tensor], list[str]]:
    """
    Pads variable-length feature sequences to batch maximum length.

    Input: list of (features_list, label_soft, label_avd, utt_id)
           features_list contains K tensors with potentially different T_k

    Output:
      collated_feats:  list[torch.Tensor], K tensors each [B, T_max_k, D_k]
      labels_soft:     [B, 4]
      labels_avd:      [B, 3]
      padding_masks:   list[torch.BoolTensor], K tensors each [B, T_max_k]
                       True = padding position (passed to TransformerEncoderLayer as src_key_padding_mask)
      utt_ids:         list[str]

    Uses torch.nn.utils.rnn.pad_sequence for each modality independently.
    """

def collate_metacls(
    batch: list[tuple],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[str]]:
    """
    Simple stack — prediction vectors are fixed size.

    Output:
      preds:       [B, 98]
      labels_soft: [B, 4]
      labels_avd:  [B, 3]
      utt_ids:     list[str]
    """
```

---

### COMPONENT 6: Neural Network Architecture

**Files:** `net/pooling.py`, `net/leg.py`, `net/skeleton.py`

**Source:** Adapted from MEDUSA GitHub. Minimal changes: 4-class head, configurable hidden_dim, masked mean pooling.

#### `MaskedMeanPooling(nn.Module)` — `net/pooling.py`

```python
class MaskedMeanPooling(nn.Module):
    def forward(
        self,
        x: torch.Tensor,              # [B, T, D]
        padding_mask: torch.Tensor = None,  # [B, T] bool, True = padded
    ) -> torch.Tensor:                # [B, D]
        """
        If padding_mask provided:
          valid_counts = (~padding_mask).sum(dim=1, keepdim=True)  [B, 1]
          x = x.masked_fill(padding_mask.unsqueeze(-1), 0.0)
          return x.sum(dim=1) / valid_counts.float()
        Else: return x.mean(dim=1)
        """
```

#### `DeepLeg(nn.Module)` — `net/leg.py`

*(Direct port from MEDUSA leg.py with padding mask support added)*

```python
class DeepLeg(nn.Module):
    def __init__(
        self,
        embed_dim: int,     # input feature dimension (D_k from SSL model)
        mlp_out: int = 512, # hidden/output dimension
        nhead: int = 1,     # transformer attention heads
        dropout: float = 0.1,
    ) -> None:
        """
        self.linear1 = Linear(embed_dim, mlp_out)
        self.relu = ReLU()
        self.linear2 = Linear(mlp_out, mlp_out)
        encoder_layer = TransformerEncoderLayer(d_model=mlp_out, nhead=nhead,
                                                 batch_first=True, dropout=dropout)
        self.transformer = TransformerEncoder(encoder_layer, num_layers=2)
        self.pooling = MaskedMeanPooling()
        """

    def forward(
        self,
        x: torch.Tensor,              # [B, T, embed_dim]
        padding_mask: torch.Tensor = None,  # [B, T] bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        x = relu(linear1(x))               [B, T, mlp_out]
        x = linear2(x)                     [B, T, mlp_out]
        h1 = transformer.layers[0](x,
               src_key_padding_mask=padding_mask)   [B, T, mlp_out]
        h2 = transformer.layers[1](h1,
               src_key_padding_mask=padding_mask)   [B, T, mlp_out]
        h3 = pooling(h2, padding_mask)              [B, mlp_out]
        return (h1, h2, h3)
        """
```

#### `DeepSER(nn.Module)` — `net/skeleton.py`

> **Architecture note:** Fusion follows Algorithm 2 exactly. The `||` operator in the
> paper concatenates along the **sequence (time) dimension** (dim=1), not the feature
> dimension. This means fusion legs see a longer sequence from all modalities jointly —
> the transformer inside each fusion leg performs **cross-modal attention** across all
> audio frames and text tokens simultaneously. As a result:
> - `fusion_leg1.embed_dim = mlp_out` (same D as unimodal legs, NOT K×mlp_out)
> - `fusion_leg2.embed_dim = mlp_out` (same)
> - `proj` input = **(K+1) × mlp_out** (K unimodal pooled + 1 fusion pooled)
>
> This matches the GitHub config `mlp_outs: [512, 512, 512, 512]` where all 4 DeepLegs
> (2 unimodal + 2 fusion) share the same mlp_out.

```python
class DeepSER(nn.Module):
    def __init__(
        self,
        embed_dims: list[int],  # input dims per modality, e.g. [1024, 1024]
        mlp_out: int = 512,     # hidden dim (configurable: 256/512/1024)
        num_classes: int = 4,   # IEMOCAP: 4
        num_avd: int = 3,       # activation, valence, dominance
        nhead: int = 1,
        dropout: float = 0.1,
        mixup_prob: float = 0.3,
    ) -> None:
        """
        K = len(embed_dims)

        self.legs = ModuleList([DeepLeg(d, mlp_out) for d in embed_dims])

        # Fusion legs: embed_dim = mlp_out (NOT K*mlp_out).
        # Input is T-concatenated sequences — D stays fixed at mlp_out.
        self.fusion_leg1 = DeepLeg(embed_dim=mlp_out, mlp_out=mlp_out)
        self.fusion_leg2 = DeepLeg(embed_dim=mlp_out, mlp_out=mlp_out)

        # Final W: takes K unimodal pooled outputs + 1 fusion pooled output
        self.proj     = Linear((K + 1) * mlp_out, mlp_out)
        self.head_cat = Linear(mlp_out, num_classes)
        self.head_avd = Linear(mlp_out, num_avd)
        """

    def forward(
        self,
        features: list[torch.Tensor],       # list of K tensors [B, T_k, D_k]
        padding_masks: list[torch.Tensor],  # list of K BoolTensors [B, T_k]
        labels_soft: torch.Tensor = None,   # [B, 4]  for MixUp
        labels_avd: torch.Tensor = None,    # [B, 3]  for MixUp
        dev: bool = False,                  # True = eval, no MixUp
    ) -> dict:
        """
        Step 1 — Unimodal encoding (K independent DeepLegs):
          (h1_k, h2_k, h3_k) = legs[k](features[k], padding_masks[k])
          h1_k: [B, T_k, mlp_out]   ← first transformer layer output  (sequence)
          h2_k: [B, T_k, mlp_out]   ← second transformer layer output (sequence)
          h3_k: [B, mlp_out]        ← masked mean pool                (pooled)

        Step 2 — First fusion (Algorithm 2: [_, f2^(1), _] ← ENCf^(1)(h1 ∥ g1 ∥ z1)):
          h1_cat   = cat([h1_0, h1_1, ..., h1_{K-1}], dim=1)   [B, ΣT_k, mlp_out]
          mask1_cat = cat([mask_0, ..., mask_{K-1}],  dim=1)    [B, ΣT_k]
          (f1_h1, f1_h2, f1_h3) = fusion_leg1(h1_cat, mask1_cat)
          f1_h2: [B, ΣT_k, mlp_out]   ← used as input to second fusion

        Step 3 — Second fusion (Algorithm 2: [_, _, f3^(2)] ← ENCf^(2)(h2 ∥ g2 ∥ f2^(1))):
          h2_cat   = cat([h2_0, h2_1, ..., h2_{K-1}, f1_h2], dim=1)  [B, 2·ΣT_k, mlp_out]
          mask2_cat = cat([mask_0, ..., mask_{K-1},  mask1_cat], dim=1) [B, 2·ΣT_k]
          (_, _, f2_h3) = fusion_leg2(h2_cat, mask2_cat)
          f2_h3: [B, mlp_out]   ← pooled output of second fusion

        Step 4 — Pooled combination (Algorithm 2: x = W(h3 ∥ g3 ∥ f3^(2))):
          pooled_cat = cat([h3_0, ..., h3_{K-1}, f2_h3], dim=-1)  [B, (K+1)·mlp_out]
          z = proj(pooled_cat)                                       [B, mlp_out]

        Step 5 — Manifold MixUp (training only, prob=mixup_prob):
          z, labels_soft, labels_avd = manifold_mixup(z, labels_soft, labels_avd)

        Step 6 — Output heads (Algorithm 2: Wc(σ(x)), Wr(σ(x))):
          emo_logits = head_cat(relu(z))   [B, num_classes]
          avd_pred   = head_avd(relu(z))   [B, num_avd]

        Returns dict:
          'emo_logits':        [B, num_classes]
          'avd_pred':          [B, num_avd]
          'mixed_labels_soft': [B, 4]
          'mixed_labels_avd':  [B, 3]
        """
```

**Shape flow — 2-modality (WavLM + RoBERTa, mlp_out=512, K=2):**
```
WavLM  [B, T_a, 1024] → DeepLeg_0 → h1_a[B,T_a,512]  h2_a[B,T_a,512]  h3_a[B,512]
RoBERTa[B, T_t, 1024] → DeepLeg_1 → h1_t[B,T_t,512]  h2_t[B,T_t,512]  h3_t[B,512]

1st fusion:
  cat(h1_a, h1_t, dim=1)       → [B, T_a+T_t, 512]
  fusion_leg1(...)              → f1_h2 [B, T_a+T_t, 512]   (sequence-level)
                                   f1_h3 [B, 512]            (pooled, discarded)

2nd fusion:
  cat(h2_a, h2_t, f1_h2, dim=1)→ [B, 2·(T_a+T_t), 512]
  fusion_leg2(...)              → f2_h3 [B, 512]             (pooled)

Final projection:
  cat(h3_a, h3_t, f2_h3, dim=-1)→ [B, 3·512] = [B, 1536]
  proj: Linear(1536, 512)       → z [B, 512]
  relu → head_cat               → [B, 4]
  relu → head_avd               → [B, 3]
```

**Shape flow — 3-modality (WavLM + HuBERT + RoBERTa, mlp_out=512, K=3):**
```
1st fusion input:  cat(h1_wavlm, h1_hubert, h1_roberta, dim=1) → [B, T_w+T_h+T_r, 512]
2nd fusion input:  cat(h2_wavlm, h2_hubert, h2_roberta, f1_h2, dim=1) → [B, 2·(T_w+T_h+T_r), 512]
Final proj input:  cat(h3_wavlm, h3_hubert, h3_roberta, f2_h3, dim=-1) → [B, 4·512] = [B, 2048]
proj:              Linear(2048, 512) → z [B, 512]
```

**proj input size per config:**
| Config | K | proj input | proj = Linear(?, 512) |
|--------|---|-----------|----------------------|
| model_01 | 2 | (2+1)×512 | Linear(1536, 512) |
| model_02 | 3 | (3+1)×512 | Linear(2048, 512) |
| model_03 | 3 | (3+1)×512 | Linear(2048, 512) |
| model_04–12 | 2 | (2+1)×512 | Linear(1536, 512) |
| model_13 | 2 | (2+1)×512 | Linear(1536, 512) |
| model_14 | 3 | (3+1)×512 | Linear(2048, 512) |

---

### COMPONENT 7: Loss Functions

**File:** `utils/loss.py`

```python
def ce_soft_loss(
    logits: torch.Tensor,          # [B, num_classes]
    soft_labels: torch.Tensor,     # [B, num_classes]  soft probability vectors
    class_weights: torch.Tensor = None,  # [num_classes]
) -> torch.Tensor:
    """
    KL divergence between model predictions and soft annotator distribution.
    Formula: -sum(soft_labels * log_softmax(logits), dim=-1).mean()
    If class_weights: weight per sample = sum(soft_labels * class_weights, dim=-1)
    """

def avd_mse_loss(
    pred: torch.Tensor,   # [B, 3]
    target: torch.Tensor, # [B, 3]  normalized to [0, 1]
) -> torch.Tensor:
    """Per-dimension MSE averaged across batch. Returns scalar."""

def manifold_mixup(
    z: torch.Tensor,             # [B, mlp_out]  fused representation before heads
    labels_soft: torch.Tensor,   # [B, 4]
    labels_avd: torch.Tensor,    # [B, 3]
    alpha: float = 0.3,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    lambda ~ Beta(alpha, alpha)
    Randomly permute batch to get (z_j, labels_soft_j, labels_avd_j)
    z_mixed = lambda * z + (1-lambda) * z_j
    y_soft_mixed = lambda * labels_soft + (1-lambda) * labels_soft_j
    y_avd_mixed  = lambda * labels_avd  + (1-lambda) * labels_avd_j
    Returns (z_mixed, y_soft_mixed, y_avd_mixed)
    """

def compute_class_weights(
    label_counts: dict[int, int],
    num_classes: int,
    alpha: float = 0.5,
) -> torch.Tensor:
    """
    MEDUSA formula: w_c = (N / (num_classes * freq_c)) ^ alpha
    N = total samples, freq_c = count of class c
    Returns [num_classes] float tensor
    """
```

**Combined training loss:**
```
total_loss = loss_l1 * ce_soft_loss(emo_logits, mixed_labels_soft, class_weights)
           + loss_l2 * avd_mse_loss(avd_pred, mixed_labels_avd)
```
Where `loss_l1=1.5`, `loss_l2=0.4` (from MEDUSA paper/config).

---

### COMPONENT 8: PyTorch Lightning Training Module

**File:** `train_deepser.py`

```python
class DeepSERModule(pl.LightningModule):
    def __init__(self, config: DictConfig) -> None:
        """
        Builds:
          self.model = DeepSER(**config.model)
          Computes class_weights from train CSV at init
          Initializes wandb logger via config.wandb
        """

    def configure_optimizers(self) -> dict:
        """
        Returns AdamW(lr=config.training.lr, weight_decay=1e-4)
        No LR scheduler in Stage 1. Stage 2 lr overridden in on_train_epoch_start.
        """

    def training_step(self, batch: tuple, batch_idx: int) -> torch.Tensor:
        """
        batch = (features, labels_soft, labels_avd, padding_masks, utt_ids)
        out = model(features, padding_masks, labels_soft, labels_avd, dev=False)
        loss = loss_l1 * ce_soft(out['emo_logits'], out['mixed_labels_soft'], class_weights)
             + loss_l2 * avd_mse(out['avd_pred'], out['mixed_labels_avd'])
        self.log('train/loss', loss, on_step=True, on_epoch=True)
        return loss
        """

    def validation_step(self, batch: tuple, batch_idx: int) -> None:
        """
        out = model(..., dev=True)  # no MixUp
        preds = out['emo_logits'].argmax(-1)          [B]
        self.val_preds.append(preds), self.val_labels.append(hard_labels)
        """

    def on_validation_epoch_end(self) -> None:
        """
        Compute macro_f1 across all accumulated val_preds/val_labels.
        self.log('val/macro_f1', f1, prog_bar=True)
        Save prediction CSV if current epoch improved best val_f1.
        Reset self.val_preds = [], self.val_labels = []
        """

    def on_train_epoch_start(self) -> None:
        """
        Handles the Stage 1 → Stage 2 transition at switch_epoch.
        DataLoader swap is NOT done here (trainer.train_dataloader is read-only in
        Lightning v2). Instead, reload_dataloaders_every_n_epochs=1 is set on the
        Trainer so Lightning calls train_dataloader() before every epoch; the method
        itself branches on self.current_epoch (see below).

        Only the LR update is done here:
          if self.current_epoch == self.config.training.switch_epoch:
              opt = self.optimizers()   # returns single optimizer in Lightning v2
              for pg in opt.param_groups:
                  pg['lr'] = self.config.training.lr_stage2
              self.log('train/lr', self.config.training.lr_stage2)
        """

    def train_dataloader(self) -> DataLoader:
        """
        Called by Lightning before every epoch because Trainer is initialized with
        reload_dataloaders_every_n_epochs=1.

        use_balanced = self.current_epoch >= self.config.training.switch_epoch
        dataset = IEMOCAPDeepSERDataset(
            csv_path=self.config.data.train_csv,
            feature_dirs=self.config.features,
            split='train',
            balance=use_balanced,   # False for epochs 0-3, True for epoch 4+
        )
        return DataLoader(dataset, batch_size=self.config.training.batch_size,
                          collate_fn=collate_deepser, num_workers=4,
                          pin_memory=True, shuffle=True)

        Note on re-undersampling: balance=True re-undersamples the majority classes to
        a DIFFERENT random subset each epoch. This is intentional — stochastic balanced
        sampling gives the model variety from the majority class across epochs, rather
        than overfitting to a fixed undersample. The rebuild cost for ~4400 samples is
        negligible.
        """

    def val_dataloader(self) -> DataLoader:
        """IEMOCAPDeepSERDataset(csv_path=config.data.test_csv, split='test', balance=False) — session 5"""
```

#### Early Stopping
```python
EarlyStopping(monitor='val/macro_f1', patience=8, mode='max')
```

#### Checkpoint Callback
```python
ModelCheckpoint(
    dirpath=f'checkpoints/{model_name}/',
    filename='best',
    monitor='val/macro_f1',
    mode='max',
    save_top_k=1,
)
```

#### Trainer Initialization
```python
trainer = pl.Trainer(
    max_epochs=config.training.max_epochs,
    accelerator='gpu',
    devices=1,
    reload_dataloaders_every_n_epochs=1,   # ← REQUIRED: lets train_dataloader()
                                            #   branch on self.current_epoch each epoch
    accumulate_grad_batches=config.training.accumulate_grad_batches,
    callbacks=[checkpoint_cb, early_stop_cb],
    logger=wandb_logger,
)
```

> **Why `reload_dataloaders_every_n_epochs=1` and not `reset_train_dataloader()`:**
> Lightning v2 makes `trainer.train_dataloader` read-only. The recommended documented
> approach for dynamic DataLoaders is `reload_dataloaders_every_n_epochs`. The alternative
> `trainer.reset_train_dataloader(self)` is public but semi-internal — it risks silent
> behavior changes across minor Lightning versions. The reload approach also gives
> stochastic re-undersampling each epoch (beneficial) with negligible rebuild overhead.

#### CLI
```bash
CUDA_VISIBLE_DEVICES=0 python train_deepser.py configs/model_08.yaml
```

Config loaded via OmegaConf/YAML. `--gpu` overrides `CUDA_VISIBLE_DEVICES`.

---

### COMPONENT 9: DeepSER Evaluation

**File:** `eval_deepser.py`

> **Data-split note:** `eval_deepser.py` must be run TWICE per model — once for `--split train`
> (sessions 1-4, used to train the meta-classifier) and once for `--split test` (session 5,
> used to evaluate the meta-classifier). Mixing these causes test-set leakage.

```python
def evaluate_deepser(
    config_path: str,
    checkpoint_path: str,
    split: str = "train",           # "train" (sessions 1-4) or "test" (session 5)
    output_csv: str = None,
) -> dict:
    """
    Loads best checkpoint, runs inference on the requested split.

    split="train":
      Loads IEMOCAPDeepSERDataset(csv_path=config.data.train_csv, split='train')
      → runs forward pass (dev=True, no MixUp)
      → writes results/model_XX_train_preds.csv  [~4400 rows]
      → returns train-split metrics (informational only — NOT used for model selection)

    split="test":
      Loads IEMOCAPDeepSERDataset(csv_path=config.data.test_csv, split='test')
      → runs forward pass (dev=True, no MixUp)
      → writes results/model_XX_test_preds.csv   [~1100 rows]
      → returns test-split metrics (macro_f1, wa, ua)

    Output CSV columns:
      utterance_id, p_ang, p_hap, p_neu, p_sad, pred_act, pred_val, pred_dom
      (p_* are raw logits; softmax is applied inside IEMOCAPMetaclsDataset)

    Returns: {'macro_f1': float, 'wa': float, 'ua': float}
    """
```

CLI (run BOTH after each model trains):
```bash
# Generate train-split predictions for meta-classifier training input
python eval_deepser.py \
  --config configs/model_08.yaml \
  --checkpoint checkpoints/model_08/best.ckpt \
  --split train \
  --output_csv results/model_08_train_preds.csv

# Generate test-split predictions for meta-classifier evaluation input
python eval_deepser.py \
  --config configs/model_08.yaml \
  --checkpoint checkpoints/model_08/best.ckpt \
  --split test \
  --output_csv results/model_08_test_preds.csv
```

**After all 14 models have been evaluated, you should have 28 CSVs:**
```
results/model_01_train_preds.csv  results/model_01_test_preds.csv
results/model_02_train_preds.csv  results/model_02_test_preds.csv
...
results/model_14_train_preds.csv  results/model_14_test_preds.csv
```

---

### COMPONENT 10: Meta-Classifier (Stage 3)

**File:** `train_metacls.py`

#### Architecture

```python
class MetaClassifier(pl.LightningModule):
    def __init__(
        self,
        n_models: int = 14,
        hidden_dim: int = 64,
        num_classes: int = 4,
        num_avd: int = 3,
        lr: float = 1e-3,
        # NO mixup_prob — paper Section 4 explicitly states:
        # "Stage 3 meta-classifier uses batch size 128 and learning rate
        #  1e-3 without M.MixUp." MixUp is only applied in Stages 1 & 2.
    ) -> None:
        """
        input_size = n_models * (num_classes + num_avd)  # 14 × 7 = 98

        self.net = Sequential(
            Linear(input_size, hidden_dim),
            ReLU(),
        )
        self.head_cat = Linear(hidden_dim, num_classes)
        self.head_avd = Linear(hidden_dim, num_avd)
        """

    def training_step(self, batch, batch_idx):
        """
        preds, labels_soft, labels_avd, utt_ids = batch
        # NO MixUp — plain forward pass, soft-label CE + AVD MSE only
        z = self.net(preds)                          # [B, hidden_dim]
        loss = loss_l1 * ce_soft(head_cat(z), labels_soft)
             + loss_l2 * avd_mse(head_avd(z), labels_avd)
        """
```

Run 6 times with different seeds (0–5) for model soup:
```bash
for seed in 0 1 2 3 4 5; do
  python train_metacls.py configs/metacls.yaml --seed $seed \
    --output_dir checkpoints/metacls_seed${seed}/
done
```

---

### COMPONENT 11: Model Soup (Stage 4)

**File:** `model_soup.py`

```python
def model_soup(
    checkpoint_paths: list[str],
    output_path: str,
    model_class: nn.Module = MetaClassifier,
    config: dict = None,
) -> None:
    """
    Load N checkpoints. For each parameter tensor:
      theta_soup[param_name] = mean([state_dict[param_name] for each ckpt])
    Save souped state_dict to output_path.
    Formula: theta_soup = (1/N) * Σ theta_i
    """
```

CLI:
```bash
python model_soup.py \
  --checkpoints checkpoints/metacls_seed0/best.ckpt \
                checkpoints/metacls_seed1/best.ckpt \
                checkpoints/metacls_seed2/best.ckpt \
                checkpoints/metacls_seed3/best.ckpt \
                checkpoints/metacls_seed4/best.ckpt \
                checkpoints/metacls_seed5/best.ckpt \
  --output checkpoints/metacls_soup.ckpt
```

---

## 5. Configuration Files

### `configs/model_08.yaml` — WavLM + RoBERTa, seed 4 (best single model in paper)

```yaml
seed: 42

model:
  embed_dims: [1024, 1024]   # WavLM-Large + RoBERTa-Large
  mlp_out: 512               # sweep: 256 / 512 / 1024
  num_classes: 4             # ang / hap / neu / sad
  num_avd: 3                 # activation, valence, dominance
  nhead: 1
  dropout: 0.1
  mixup_prob: 0.3

features:
  - features/audio_feats/wavlm-large
  - features/text_feats/roberta-large

training:
  lr: 1.0e-5
  lr_stage2: 1.0e-6
  switch_epoch: 4            # epochs 0-3 unbalanced, 4+ balanced
  batch_size: 32
  accumulate_grad_batches: 2
  max_epochs: 50
  patience: 8
  loss_l1: 1.5               # weight for CE soft loss
  loss_l2: 0.4               # weight for AVD MSE loss
  loss_alpha: 0.5            # class weight exponent

data:
  train_csv: data/labels/train.csv
  test_csv:  data/labels/test.csv

wandb:
  project: medusa-iemocap
  name: model_08_wavlm_roberta_seed42

checkpointing:
  dirpath: checkpoints/model_08/
  monitor: val/macro_f1
  mode: max

output:
  train_pred_csv: results/model_08_train_preds.csv  # for meta-cls training
  test_pred_csv:  results/model_08_test_preds.csv   # for meta-cls eval + final score
```

### `configs/metacls.yaml`

```yaml
seed: 0   # override per run with --seed flag

model:
  n_models: 14
  hidden_dim: 64
  num_classes: 4
  num_avd: 3
  # NO mixup_prob — paper explicitly: "Stage 3 without M.MixUp"

# Meta-cls TRAINING data: sessions 1-4 predictions (NO test-set leakage)
train_pred_csvs:
  - results/model_01_train_preds.csv
  - results/model_02_train_preds.csv
  - results/model_03_train_preds.csv
  - results/model_04_train_preds.csv
  - results/model_05_train_preds.csv
  - results/model_06_train_preds.csv
  - results/model_07_train_preds.csv
  - results/model_08_train_preds.csv
  - results/model_09_train_preds.csv
  - results/model_10_train_preds.csv
  - results/model_11_train_preds.csv
  - results/model_12_train_preds.csv
  - results/model_13_train_preds.csv
  - results/model_14_train_preds.csv

# Meta-cls VALIDATION/EVALUATION data: session 5 predictions
test_pred_csvs:
  - results/model_01_test_preds.csv
  - results/model_02_test_preds.csv
  - results/model_03_test_preds.csv
  - results/model_04_test_preds.csv
  - results/model_05_test_preds.csv
  - results/model_06_test_preds.csv
  - results/model_07_test_preds.csv
  - results/model_08_test_preds.csv
  - results/model_09_test_preds.csv
  - results/model_10_test_preds.csv
  - results/model_11_test_preds.csv
  - results/model_12_test_preds.csv
  - results/model_13_test_preds.csv
  - results/model_14_test_preds.csv

data:
  train_csv: data/labels/train.csv
  test_csv:  data/labels/test.csv

training:
  lr: 1.0e-3
  lr_stage2: 1.0e-4
  switch_epoch: 4
  batch_size: 128
  accumulate_grad_batches: 1
  max_epochs: 50
  patience: 8
  loss_l1: 1.5
  loss_l2: 0.4
  loss_alpha: 0.5

wandb:
  project: medusa-iemocap
  name: metacls_seed0

checkpointing:
  dirpath: checkpoints/metacls_seed0/
  monitor: val/macro_f1
  mode: max
```

---

## 6. 14-Model Configuration Table

| Config | Audio Model(s) | Text Model | embed_dims | Notes |
|--------|----------------|-----------|------------|-------|
| model_01 | HuBERT-Large | RoBERTa-Large | [1024, 1024] | — |
| model_02 | WavLM + HuBERT | RoBERTa-Large | [1024, 1024, 1024] | 3-way |
| model_03 | WavLM + Whisper-audio | HuBERT-Large | [1024, 1280, 1024] | 3-way audio |
| model_04 | WavLM-Large | ModernBERT-Large | [1024, 1024] | — |
| model_05 | WavLM-Large | RoBERTa-Large | [1024, 1024] | seed 1 |
| model_06 | WavLM-Large | RoBERTa-Large | [1024, 1024] | seed 2 |
| model_07 | WavLM-Large | RoBERTa-Large | [1024, 1024] | seed 3 |
| model_08 | WavLM-Large | RoBERTa-Large | [1024, 1024] | seed 4 (best) |
| model_09 | Whisper-audio | ModernBERT-Large | [1280, 1024] | seed 1 |
| model_10 | Whisper-audio | ModernBERT-Large | [1280, 1024] | seed 2 |
| model_11 | Whisper-audio | RoBERTa-Large | [1280, 1024] | seed 1 |
| model_12 | Whisper-audio | RoBERTa-Large | [1280, 1024] | seed 2 |
| model_13 | Whisper-audio + WavLM | — | [1280, 1024] | audio-only fusion |
| model_14 | Whisper-audio + WavLM | ModernBERT-Large | [1280, 1024, 1024] | 3-way |

**Seeds for models 05–08 and 09–12:** Use different `seed:` values in config (e.g. 0, 1, 2, 3). Same architecture, different weight initializations and data shuffles.

---

## 7. Training Orchestration — 2 GPUs in Parallel

### `run_all_models.sh` — Bash subprocess approach

```bash
#!/bin/bash
# Train 14 DeepSER models, 2 at a time (one per GPU).
# Each pair runs concurrently; script waits for both to finish before launching next pair.
# Usage: bash run_all_models.sh

CONFIGS=(
  configs/model_01.yaml
  configs/model_02.yaml
  configs/model_03.yaml
  configs/model_04.yaml
  configs/model_05.yaml
  configs/model_06.yaml
  configs/model_07.yaml
  configs/model_08.yaml
  configs/model_09.yaml
  configs/model_10.yaml
  configs/model_11.yaml
  configs/model_12.yaml
  configs/model_13.yaml
  configs/model_14.yaml
)

for ((i=0; i<${#CONFIGS[@]}; i+=2)); do
  CFG_A=${CONFIGS[$i]}
  CFG_B=${CONFIGS[$((i+1))]}
  NAME_A=$(basename $CFG_A .yaml)
  NAME_B=$(basename $CFG_B .yaml)

  # ── Train both models in parallel ────────────────────────────────────────────
  echo "Launching: GPU 0 <- ${CFG_A}"
  CUDA_VISIBLE_DEVICES=0 python train_deepser.py $CFG_A > logs/${NAME_A}.log 2>&1 &
  PID_A=$!

  if [ -n "$CFG_B" ]; then
    echo "Launching: GPU 1 <- ${CFG_B}"
    CUDA_VISIBLE_DEVICES=1 python train_deepser.py $CFG_B > logs/${NAME_B}.log 2>&1 &
    PID_B=$!
    wait $PID_B
  fi

  wait $PID_A
  echo "Training done for pair. Generating prediction CSVs..."

  # ── Generate train-split predictions (for meta-cls TRAINING, sessions 1-4) ──
  # NOTE: Both eval runs use GPU 0 sequentially (fast — just inference, no grad)
  python eval_deepser.py --config $CFG_A \
    --checkpoint checkpoints/${NAME_A}/best.ckpt \
    --split train --output_csv results/${NAME_A}_train_preds.csv
  python eval_deepser.py --config $CFG_A \
    --checkpoint checkpoints/${NAME_A}/best.ckpt \
    --split test  --output_csv results/${NAME_A}_test_preds.csv

  if [ -n "$CFG_B" ]; then
    python eval_deepser.py --config $CFG_B \
      --checkpoint checkpoints/${NAME_B}/best.ckpt \
      --split train --output_csv results/${NAME_B}_train_preds.csv
    python eval_deepser.py --config $CFG_B \
      --checkpoint checkpoints/${NAME_B}/best.ckpt \
      --split test  --output_csv results/${NAME_B}_test_preds.csv
  fi

  echo "Pair done. Logs in logs/"
done

echo "All 14 models trained and evaluated."
echo "Verify: ls results/ | wc -l should be 28 (14 train + 14 test CSVs)"
```

### Manual tmux approach (recommended for interactive monitoring)

```bash
# Create two tmux sessions, one per GPU

# GPU 0 — models 01-07
tmux new-session -d -s gpu0 -x 220 -y 50
tmux send-keys -t gpu0 "conda activate medusa_iemocap" Enter
tmux send-keys -t gpu0 "CUDA_VISIBLE_DEVICES=0 python train_deepser.py configs/model_01.yaml" Enter
# After model_01 finishes, run 02, 03, 04, 05, 06, 07 sequentially

# GPU 1 — models 08-14
tmux new-session -d -s gpu1 -x 220 -y 50
tmux send-keys -t gpu1 "conda activate medusa_iemocap" Enter
tmux send-keys -t gpu1 "CUDA_VISIBLE_DEVICES=1 python train_deepser.py configs/model_08.yaml" Enter

# Attach to monitor
tmux attach -t gpu0    # Ctrl+B d to detach without killing

# Check wandb for all runs simultaneously at: https://wandb.ai/{your-entity}/medusa-iemocap
```

### `run_extraction.sh` — Feature extraction pipeline

```bash
#!/bin/bash
# Full feature extraction. GPU 0 and GPU 1 used in parallel where possible.

echo "=== Step 1: Whisper ASR (GPU 0) ==="
CUDA_VISIBLE_DEVICES=0 python utils/asr.py \
  --wav_dir data/wavs/ \
  --output_dir transcriptions/ \
  --batch_size 8 &
ASR_PID=$!

echo "=== Step 2a: HuBERT-Large audio features (GPU 1) ==="
CUDA_VISIBLE_DEVICES=1 python extract_audio_feats.py \
  --model_name hubert-large \
  --wav_dir data/wavs/ \
  --output_dir features/audio_feats/hubert-large/ \
  --layers last --batch_size 4 &
HUBERT_PID=$!

wait $ASR_PID
echo "ASR done."

echo "=== Step 2b: WavLM-Large audio features (GPU 0) ==="
CUDA_VISIBLE_DEVICES=0 python extract_audio_feats.py \
  --model_name wavlm-large \
  --wav_dir data/wavs/ \
  --output_dir features/audio_feats/wavlm-large/ \
  --layers last --batch_size 4

echo "=== Step 2c: Whisper-v3 AUDIO encoder features (GPU 0) ==="
CUDA_VISIBLE_DEVICES=0 python extract_audio_feats.py \
  --model_name whisper-large-v3 \
  --wav_dir data/wavs/ \
  --output_dir features/audio_feats/whisper-large-v3/ \
  --layers last --batch_size 4

wait $HUBERT_PID
echo "HuBERT done."

echo "=== Step 3a: RoBERTa-Large text features (GPU 0) ==="
CUDA_VISIBLE_DEVICES=0 python extract_text_feats.py \
  --model_name roberta-large \
  --trans_dir transcriptions/ \
  --output_dir features/text_feats/roberta-large/ \
  --layers last &

echo "=== Step 3b: ModernBERT-Large text features (GPU 1) ==="
CUDA_VISIBLE_DEVICES=1 python extract_text_feats.py \
  --model_name modernbert-large \
  --trans_dir transcriptions/ \
  --output_dir features/text_feats/modernbert-large/ \
  --layers last &

wait
echo "=== All features extracted ==="
```

---

## 8. Metrics

**File:** `utils/metrics.py`

```python
def macro_f1(preds: np.ndarray, labels: np.ndarray, num_classes: int = 4) -> float:
    """Macro-averaged F1. Average of per-class F1 regardless of class frequency.
    This is the primary metric (same as MEDUSA paper)."""

def weighted_accuracy(preds: np.ndarray, labels: np.ndarray) -> float:
    """Overall accuracy = sum(correct) / total."""

def unweighted_accuracy(preds: np.ndarray, labels: np.ndarray, num_classes: int = 4) -> float:
    """Mean per-class recall (UA). Equal weight per class regardless of support."""

def classification_report_iemocap(
    preds: np.ndarray,
    labels: np.ndarray,
    class_names: list[str] = ["angry", "happy", "neutral", "sad"],
) -> str:
    """Full sklearn-style classification report + macro F1 summary."""
```

---

## 9. Environment Setup

```bash
# Create environment (Python 3.10 recommended)
conda create -n medusa_iemocap python=3.10 -y
conda activate medusa_iemocap

# PyTorch for NVIDIA Blackwell (RTX Pro 6000 Max Q = compute capability 10.0)
# Requires torch >= 2.7 with CUDA 12.8
pip install torch==2.7.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128

# Core ML stack
pip install pytorch-lightning transformers accelerate
pip install scikit-learn pandas numpy soundfile librosa

# Experiment tracking
pip install wandb
wandb login

# Config and utilities
pip install omegaconf tqdm pyyaml

# Verify GPU visibility
python -c "import torch; print(torch.cuda.device_count(), torch.cuda.get_device_name(0))"
```

**Note on Blackwell:** RTX Pro 6000 Max Q uses CUDA compute capability 10.0. Torch 2.7+ with CUDA 12.8 is required for full support. Confirm with `nvidia-smi` and `nvcc --version`.

---

## 10. Verification Checklist (Phase-by-Phase)

### Phase 1 — Data Preparation ✓
- [ ] `python data/prepare_iemocap.py --iemocap_root /path/to/IEMOCAP_full_release`
- [ ] `wc -l data/labels/train.csv` ≈ 4401 (includes header)
- [ ] `wc -l data/labels/test.csv` ≈ 1101 (session 5 only)
- [ ] All rows have soft labels summing to 1.0: `python -c "import pandas as pd; df=pd.read_csv('data/labels/train.csv'); assert (df[['soft_ang','soft_hap','soft_neu','soft_sad']].sum(axis=1) - 1.0).abs().max() < 1e-5"`
- [ ] AVD values in [1, 5]: check activation, valence, dominance columns

### Phase 2 — ASR Transcription ✓
- [ ] `ls transcriptions/ | wc -l` = total utterance count
- [ ] `cat transcriptions/Ses01F_impro01_F000.txt` shows readable English text
- [ ] No empty .txt files: `find transcriptions/ -empty | wc -l` = 0

### Phase 3 — Feature Extraction ✓
- [ ] `ls features/audio_feats/wavlm-large/ | wc -l` = total utterance count
- [ ] WavLM shape check: `python -c "import numpy as np; x=np.load('features/audio_feats/wavlm-large/Ses01F_impro01_F000.npy'); print(x.shape)"` → `(T, 1024)` where T ≈ 50*audio_duration
- [ ] HuBERT shape check: same as WavLM → `(T, 1024)` variable T
- [ ] Whisper shape check: `python -c "import numpy as np; x=np.load('features/audio_feats/whisper-large-v3/Ses01F_impro01_F000.npy'); print(x.shape)"` → `(T_real, 1280)` where T_real **< 1500** (confirms truncation worked). For a ~3s utterance, T_real ≈ 150. If you see T=1500, truncation is broken.
- [ ] Whisper truncation sanity: `python -c "import numpy as np, glob; shapes=[np.load(f).shape[0] for f in glob.glob('features/audio_feats/whisper-large-v3/*.npy')]; print(max(shapes), min(shapes), sum(shapes)/len(shapes))"` → max < 1500, avg ≈ 150
- [ ] Text features: roberta-large → `(T_tok, 1024)`, modernbert-large → `(T_tok, 1024)`
- [ ] Total disk usage: `du -sh features/` ≈ 13-15 GB (WavLM ~5.7 GB + HuBERT ~5.7 GB + Whisper ~0.7 GB + text ~1-2 GB)

### Phase 4 — Single DeepSER Training ✓
- [ ] `CUDA_VISIBLE_DEVICES=0 python train_deepser.py configs/model_08.yaml` runs without error
- [ ] wandb dashboard shows `train/loss` decreasing, `val/macro_f1` logged each epoch
- [ ] At epoch 4: training switches to balanced DataLoader, lr drops to 1e-6
- [ ] `ls checkpoints/model_08/` shows `best.ckpt`

### Phase 4b — DeepSER Prediction CSVs (leakage check) ✓
- [ ] Generate train-split predictions: `python eval_deepser.py --config configs/model_08.yaml --checkpoint checkpoints/model_08/best.ckpt --split train --output_csv results/model_08_train_preds.csv`
- [ ] `wc -l results/model_08_train_preds.csv` ≈ 4401 rows (sessions 1-4 + header)
- [ ] Generate test-split predictions: `python eval_deepser.py --config configs/model_08.yaml --checkpoint checkpoints/model_08/best.ckpt --split test --output_csv results/model_08_test_preds.csv`
- [ ] `wc -l results/model_08_test_preds.csv` ≈ 1101 rows (session 5 + header)
- [ ] **Leakage sanity check:** `python -c "import pandas as pd; tr=pd.read_csv('results/model_08_train_preds.csv'); te=pd.read_csv('results/model_08_test_preds.csv'); overlap=set(tr.utterance_id)&set(te.utterance_id); assert len(overlap)==0, f'LEAKAGE: {overlap}'"`

### Phase 5 — All 14 Models ✓
- [ ] `bash run_all_models.sh` completes with no errors
- [ ] `ls results/*.csv | wc -l` = **28** (14 `_train_preds.csv` + 14 `_test_preds.csv`)
- [ ] wandb shows 14 separate runs under `medusa-iemocap` project
- [ ] All train CSVs have ≈4400 rows, all test CSVs have ≈1100 rows

### Phase 6 — Meta-Classifier ✓
- [ ] `python train_metacls.py configs/metacls.yaml --seed 0` through `--seed 5` all complete
- [ ] Confirm config uses `train_pred_csvs` (14 `_train_preds.csv`) for training DataLoader
- [ ] Confirm config uses `test_pred_csvs` (14 `_test_preds.csv`) for validation DataLoader
- [ ] `ls checkpoints/metacls_seed*/best.ckpt | wc -l` = 6
- [ ] val_macro_f1 of meta-cls > best single DeepSER val_macro_f1

### Phase 7 — Model Soup ✓
- [ ] `python model_soup.py --checkpoints checkpoints/metacls_seed*/best.ckpt --output checkpoints/metacls_soup.ckpt`
- [ ] Final macro-F1 on test set ≥ single-run meta-classifier macro-F1

### Sanity Bars (IEMOCAP 4-class, sessions 1-4 train / session 5 test)
- Single best DeepSER (model_08): WA ≈ 65-72%, UA ≈ 63-70%, macro-F1 ≈ 0.60-0.68
- Meta-classifier: expect +3-7% relative improvement over best single model
- These are rough estimates — exact numbers depend on mlp_out and data preprocessing choices

---

## 11. Key Implementation Notes

1. **Whisper dual role:** Whisper-v3 is used TWICE — once as ASR decoder (generates .txt) and once as audio encoder (generates frame features). These are separate extraction steps. The decoder path uses `pipeline("automatic-speech-recognition")`. The encoder path uses `WhisperModel.encoder(input_features)`.

2. **HuBERT in model_02 and model_03 as AUDIO feature (not text):** In configs 02 and 03, HuBERT provides acoustic features alongside WavLM. HuBERT features come from `features/audio_feats/hubert-large/`, not the text branch.

3. **Padding masks in TransformerEncoderLayer:** PyTorch's `TransformerEncoderLayer` uses `src_key_padding_mask` where `True` = ignore (padding). Pass `padding_masks[k]` from collate_fn directly.

4. **AVD normalization:** IEMOCAP rates activation/valence/dominance on a 1-5 scale. Normalize to [0,1] via `(x - 1) / 4` before training. MSE loss is then in [0,1] range matching MEDUSA's [0,1] normalized targets.

5. **Soft label construction from IEMOCAP:** For an utterance with 3 annotators voting [ang, ang, neu], soft_labels = [0.67, 0.0, 0.33, 0.0]. Only votes for the 4 valid classes count toward denominator. If no valid votes exist, fall back to one-hot from majority label.

6. **Models 05-08 (same arch, 4 seeds):** These are MEDUSA's way of getting diversity within the same model family. Use different `seed:` values in the config (e.g. 0, 1, 2, 3). PyTorch Lightning's `seed_everything(config.seed)` ensures full reproducibility per seed.

7. **Disk layout for wavs:** Create a flat `data/wavs/` directory with all IEMOCAP .wav files (all sessions, all dialogs) renamed to their utterance_id: `Ses01F_impro01_F000.wav`. This simplifies all downstream lookups.

8. **MixUp with soft targets:** Standard MixUp uses `lambda * y_i + (1-lambda) * y_j`. With soft targets, this interpolates two probability distributions — both must already sum to 1.0. After mixing, the combined vector still sums to 1.0. No re-normalization needed.

9. **Whisper encoder outputs fixed 1500 frames — truncate at extraction time:** Whisper's encoder always operates on a 30-second log-mel window (3000 mel frames → 1500 encoder frames at 50 Hz). IEMOCAP utterances average ~3 seconds, so ~1350 of the 1500 frames encode silence. These silence frames are non-zero (the global transformer attended over them), so a boolean padding mask would only be approximate. **Resolution:** at extraction time, truncate to `n_real = min(1500, max(1, round(n_samples / sr * 50) + 1))` and save `[T_real, 1280]` where T_real ≈ 50–250 for typical IEMOCAP utterances. This gives Whisper the same variable-T interface as WavLM/HuBERT, requires zero special-casing downstream, and reduces storage ~10× (from ~7.1 GB to ~0.7 GB). Verify: no saved `.npy` should have shape `(1500, 1280)`.

10. **Meta-classifier has NO MixUp (paper-explicit):** Section 4 of the paper states exactly: *"Stage 3 meta-classifier uses batch size 128 and learning rate 1e-3 without M.MixUp."* MixUp (`manifold_mixup`) is used only in Stages 1 & 2 for the DeepSER models (`p=0.3`). Do not add `mixup_prob` to `MetaClassifier` or apply it in `training_step` — this would be a non-replicable deviation from the paper and is not in the GitHub code.

10. **Lightning v2 DataLoader swap — use `reload_dataloaders_every_n_epochs=1`:** In Lightning v2, `trainer.train_dataloader` is read-only. Do NOT attempt to assign to it in `on_train_epoch_start`. Instead: (1) initialize `Trainer(reload_dataloaders_every_n_epochs=1)` so Lightning calls `train_dataloader()` before every epoch, and (2) have `train_dataloader()` branch on `self.current_epoch >= switch_epoch` to return balanced vs. unbalanced DataLoader. The LR change at `switch_epoch` is still done in `on_train_epoch_start` via `self.optimizers().param_groups`. Do NOT use `trainer.reset_train_dataloader(self)` — it is semi-internal and may change behavior across minor Lightning releases.

11. **Meta-classifier train/test split discipline (Critical — prevents leakage):** Each of the 14 DeepSER models must be evaluated on BOTH splits after training:
   - `eval_deepser.py --split train` → `results/{name}_train_preds.csv` (sessions 1-4, ~4400 rows)
   - `eval_deepser.py --split test`  → `results/{name}_test_preds.csv`  (session 5, ~1100 rows)

   The meta-classifier is then trained using the 14 `_train_preds.csv` files as input features, with `data/labels/train.csv` as ground truth. The 14 `_test_preds.csv` files are used exclusively for validation and final reporting. This mirrors MEDUSA's original design where the meta-classifier learns to combine base-model predictions on held-out data it has never influenced. Utterance IDs in `_train_preds.csv` and `_test_preds.csv` must be disjoint — verify with the sanity check in the Phase 4b checklist above.

#!/usr/bin/env python3
"""Extract emotion2vec frame-level features from SER dataset CSVs.

Produces 3 files per split compatible with iemocap_downstream/data.py:load_ssl_features():
  {split}.npy      - concatenated [total_frames, 768] feature array
  {split}.lengths  - one integer per line (frame count per utterance)
  {split}.emo      - tab-separated utterance_id<TAB>emo_name per line

Usage:
    python ser_prepare_data.py \
        --csv_dir /home/exx/SER/data/labels \
        --output_dir /home/exx/SER/features \
        --model_dir /home/exx/emotion2vec/upstream \
        --checkpoint /home/exx/emotion2vec/checkpoints/emotion2vec_base.pt \
        --device cuda
"""

import argparse
import csv
import os
import os.path as osp
from dataclasses import dataclass

import torch
import torch.nn.functional as F
import soundfile as sf
import tqdm
import fairseq
from npy_append_array import NpyAppendArray

INT_TO_EMO = {0: 'ang', 1: 'hap', 2: 'neu', 3: 'sad'}
SPLITS = ['train', 'validation', 'test']


def get_parser():
    parser = argparse.ArgumentParser(
        description="Extract emotion2vec frame-level features for SER dataset"
    )
    parser.add_argument('--csv_dir', required=True,
                        help='Directory containing train.csv, validation.csv, test.csv')
    parser.add_argument('--output_dir', required=True,
                        help='Directory to write extracted feature files')
    parser.add_argument('--model_dir', required=True,
                        help='Path to upstream/ directory (emotion2vec model code)')
    parser.add_argument('--checkpoint', required=True,
                        help='Path to emotion2vec_base.pt checkpoint')
    parser.add_argument('--device', default='cuda',
                        help='Device to run inference on (cuda or cpu)')
    return parser


@dataclass
class UserDirModule:
    user_dir: str


class Emotion2vecFeatureReader:
    def __init__(self, model_dir, checkpoint, device):
        model_path = UserDirModule(model_dir)
        fairseq.utils.import_user_module(model_path)
        model, cfg, task = fairseq.checkpoint_utils.load_model_ensemble_and_task([checkpoint])
        self.model = model[0]
        self.model.eval()
        self.model.to(device)
        self.task = task
        self.device = device

    def get_feats(self, wav_path):
        """Return frame-level features as CPU tensor of shape [T_frames, 768]."""
        wav, sr = sf.read(wav_path)
        assert sr == 16000, f"Expected 16kHz, got {sr} in {wav_path}"
        assert sf.info(wav_path).channels == 1, (
            f"Expected mono audio, got multi-channel in {wav_path}"
        )
        with torch.no_grad():
            source = torch.from_numpy(wav).float().to(self.device)
            if self.task.cfg.normalize:
                source = F.layer_norm(source, source.shape)
            source = source.view(1, -1)
            res = self.model.extract_features(
                source, padding_mask=None, remove_extra_tokens=True
            )
            return res['x'].squeeze(0).cpu()


def process_split(split_name, csv_path, reader, output_dir):
    """Extract features for one split and write the 3 output files."""
    save_path = osp.join(output_dir, split_name)

    # Remove stale .npy if re-running
    if osp.exists(save_path + ".npy"):
        os.remove(save_path + ".npy")

    rows = []
    with open(csv_path, 'r') as f:
        for row in csv.DictReader(f):
            rows.append((row['utterance_id'], row['wav_path'], int(row['hard_label'])))

    npaa = NpyAppendArray(save_path + ".npy")

    with open(save_path + ".lengths", "w") as len_f, \
         open(save_path + ".emo", "w") as emo_f:

        for uid, wav_path, hard_label in tqdm.tqdm(rows, desc=split_name):
            feats = reader.get_feats(wav_path)
            print(len(feats), file=len_f)
            if len(feats) > 0:
                npaa.append(feats.numpy())
            print(f"{uid}\t{INT_TO_EMO[hard_label]}", file=emo_f)

    print(f"[{split_name}] {len(rows)} utterances written to {save_path}{{.npy,.lengths,.emo}}")


def main():
    parser = get_parser()
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print("Loading emotion2vec model...")
    reader = Emotion2vecFeatureReader(args.model_dir, args.checkpoint, args.device)

    for split in SPLITS:
        csv_path = osp.join(args.csv_dir, f"{split}.csv")
        if not osp.exists(csv_path):
            print(f"Skipping {split}: {csv_path} not found")
            continue
        process_split(split, csv_path, reader, args.output_dir)

    print("Feature extraction complete.")


if __name__ == '__main__':
    main()

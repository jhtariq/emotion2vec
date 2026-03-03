import os
from pathlib import Path

import hydra
from omegaconf import DictConfig

import torch
from torch import nn, optim
from torch.utils.data import DataLoader

from data import load_ssl_features, SpeechDataset
from model import BaseModel
from utils import train_one_epoch, validate_and_test

import logging

logger = logging.getLogger('SER_Downstream')


@hydra.main(config_path='config', config_name='ser_default.yaml')
def train_ser(cfg: DictConfig):
    torch.manual_seed(cfg.common.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    label_dict = {'ang': 0, 'hap': 1, 'neu': 2, 'sad': 3}

    # Load pre-extracted features for each split
    train_data = load_ssl_features(cfg.dataset.train_feat_path, label_dict)
    val_data   = load_ssl_features(cfg.dataset.val_feat_path,   label_dict)
    test_data  = load_ssl_features(cfg.dataset.test_feat_path,  label_dict)

    logger.info(f"Train: {train_data['num']} | Val: {val_data['num']} | Test: {test_data['num']}")

    train_dataset = SpeechDataset(
        feats=train_data['feats'], sizes=train_data['sizes'],
        offsets=train_data['offsets'], labels=train_data['labels'],
    )
    val_dataset = SpeechDataset(
        feats=val_data['feats'], sizes=val_data['sizes'],
        offsets=val_data['offsets'], labels=val_data['labels'],
    )
    test_dataset = SpeechDataset(
        feats=test_data['feats'], sizes=test_data['sizes'],
        offsets=test_data['offsets'], labels=test_data['labels'],
    )

    train_loader = DataLoader(
        train_dataset, batch_size=cfg.dataset.batch_size,
        collate_fn=train_dataset.collator, num_workers=4,
        pin_memory=True, shuffle=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=cfg.dataset.batch_size,
        collate_fn=val_dataset.collator, num_workers=4,
        pin_memory=True, shuffle=False,
    )
    test_loader = DataLoader(
        test_dataset, batch_size=cfg.dataset.batch_size,
        collate_fn=test_dataset.collator, num_workers=4,
        pin_memory=True, shuffle=False,
    )

    model = BaseModel(input_dim=768, output_dim=len(label_dict)).to(device)
    optimizer = optim.RMSprop(
        model.parameters(), lr=cfg.optimization.lr,
        momentum=0.9, weight_decay=cfg.optimization.weight_decay,
    )
    scheduler = optim.lr_scheduler.CyclicLR(
        optimizer, base_lr=cfg.optimization.lr,
        max_lr=cfg.optimization.lr * 2, step_size_up=10,
    )
    criterion = nn.CrossEntropyLoss()

    save_dir = os.path.join(str(Path.cwd()), "best_model.pth")
    best_val_wa = 0
    best_epoch = 0

    for epoch in range(cfg.optimization.epoch):
        train_loss = train_one_epoch(model, optimizer, criterion, train_loader, device)
        scheduler.step()
        val_wa, val_ua, val_f1 = validate_and_test(
            model, val_loader, device, num_classes=len(label_dict)
        )
        if val_wa > best_val_wa:
            best_val_wa = val_wa
            best_epoch = epoch
            torch.save(model.state_dict(), save_dir)

        logger.info(
            f"Epoch {epoch+1:3d} | Loss: {train_loss/len(train_loader):.4f} | "
            f"Val WA: {val_wa:.2f}%  UA: {val_ua:.2f}%  F1: {val_f1:.2f}%"
        )

    # Final evaluation on held-out test set
    model.load_state_dict(torch.load(save_dir))
    test_wa, test_ua, test_f1 = validate_and_test(
        model, test_loader, device, num_classes=len(label_dict)
    )
    logger.info(f"Best checkpoint: epoch {best_epoch+1}  Val WA: {best_val_wa:.2f}%")
    logger.info(f"Test  WA: {test_wa:.2f}%  UA: {test_ua:.2f}%  F1: {test_f1:.2f}%")


if __name__ == '__main__':
    train_ser()

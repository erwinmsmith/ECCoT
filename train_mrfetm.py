from copy import deepcopy

import torch

from utils import calc_weight


def _epoch(loader, step, device, weight, edges):
    total = 0.0
    count = 0
    for features, indices in loader:
        loss, *_ = step(features.to(device), indices.to(device), weight, edges)
        total += loss * len(features)
        count += len(features)
    if not count:
        raise ValueError("Empty train or validation split")
    return total / count


def Train_MRF_ETM(trainer, dataloader_train, dataloader_val, Total_epoch, edge_links):
    device = next(trainer.encoder.parameters()).device
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        trainer.optimizer, T_max=Total_epoch, eta_min=1e-6)
    best_loss = float("inf")
    best_decoder = None
    for epoch in range(Total_epoch):
        kl_weight = calc_weight(epoch, Total_epoch)
        train_loss = _epoch(dataloader_train, trainer.train, device, kl_weight, edge_links)
        val_loss = _epoch(dataloader_val, trainer.validate, device, kl_weight, edge_links)
        scheduler.step()
        print(f"Epoch {epoch + 1} train loss {train_loss:.4f} val loss {val_loss:.4f}")
        if val_loss < best_loss:
            best_loss = val_loss
            # A shallow state_dict copy would change with subsequent optimizer steps.
            trainer.best_encoder = deepcopy(trainer.encoder).eval()
            best_decoder = deepcopy(trainer.decoder.state_dict())
            best_epoch = epoch
        elif best_decoder is not None and epoch - best_epoch >= 20:
            break
    if best_decoder is None:
        raise ValueError("No finite validation loss. Check the data and optimizer.")
    trainer.encoder.load_state_dict(trainer.best_encoder.state_dict())
    trainer.decoder.load_state_dict(best_decoder)
    return trainer

"""
finetune/sft_dataset.py

SFT Dataset — loads pre-tokenized ChatML sequences from .pt shards
produced by prepare_data.py.

Each item returns (input_ids, labels) where labels has -100 for all
non-assistant tokens so CrossEntropy only trains on assistant responses.
"""

from functools import partial

import torch
from torch.utils.data import Dataset, DataLoader


class SFTDataset(Dataset):
    """
    Dataset for Supervised Fine-Tuning.

    Loads a .pt shard containing:
        {
          "input_ids": list of LongTensors  (variable length),
          "labels":    list of LongTensors  (same shapes, -100 for masked)
        }

    Each __getitem__ returns:
        input_ids : (seq_len,) LongTensor
        labels    : (seq_len,) LongTensor  — -100 for user/system tokens
    """

    def __init__(self, data_path: str, context_length: int = 1024):
        data = torch.load(data_path, weights_only=False)
        self.input_ids      = data["input_ids"]
        self.labels         = data["labels"]
        self.context_length = context_length

        assert len(self.input_ids) == len(self.labels), "input_ids / labels length mismatch"
        print(f"[SFTDataset] Loaded {len(self.input_ids):,} examples from {data_path}")

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, idx):
        ids = self.input_ids[idx]
        lbl = self.labels[idx]

        # Hard-truncate to model context length
        if len(ids) > self.context_length:
            ids = ids[: self.context_length]
            lbl = lbl[: self.context_length]

        return ids, lbl


# ------------------------------------------------------------------ #
#  COLLATE
# ------------------------------------------------------------------ #

def sft_collate_fn(batch, pad_token_id: int):
    """
    Pads a batch of variable-length sequences to the same length.
        input_ids → padded with pad_token_id
        labels    → padded with -100  (ignored by CrossEntropy)
    """
    input_ids_list, labels_list = zip(*batch)

    max_len = max(x.size(0) for x in input_ids_list)

    input_ids_padded = torch.full((len(batch), max_len), pad_token_id, dtype=torch.long)
    labels_padded    = torch.full((len(batch), max_len), -100,         dtype=torch.long)

    for i, (ids, lbl) in enumerate(zip(input_ids_list, labels_list)):
        n = ids.size(0)
        input_ids_padded[i, :n] = ids
        labels_padded[i, :n]    = lbl

    return input_ids_padded, labels_padded


# ------------------------------------------------------------------ #
#  FACTORY
# ------------------------------------------------------------------ #

def build_sft_dataloader(
    data_path:      str,
    batch_size:     int,
    pad_token_id:   int,
    context_length: int  = 1024,
    num_workers:    int  = 0,
    shuffle:        bool = True,
) -> DataLoader:
    dataset    = SFTDataset(data_path, context_length=context_length)
    collate_fn = partial(sft_collate_fn, pad_token_id=pad_token_id)

    return DataLoader(
        dataset,
        batch_size  = batch_size,
        shuffle     = shuffle,
        num_workers = num_workers,
        collate_fn  = collate_fn,
        pin_memory  = True,
    )

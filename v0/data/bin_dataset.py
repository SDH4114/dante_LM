"""
BinDataset — читает токены из .bin-файла, который сделал prepare_data.py.

np.memmap «отображает» файл в память: выглядит как обычный массив numpy,
но данные читаются с диска только тогда, когда к ним обращаешься.
Поэтому файл может быть хоть 100 ГБ — в RAM попадает только нужный кусок.
"""
import numpy as np
import torch
from torch.utils.data import Dataset


class BinDataset(Dataset):
    def __init__(self, path, context_size):
        self.tokens = np.memmap(path, dtype=np.uint16, mode="r")
        self.context_size = context_size

    def __len__(self):
        # Сколько кусков длины context_size+1 помещается в ленту (без перекрытия)
        return (len(self.tokens) - 1) // self.context_size

    def __getitem__(self, index):
        start = index * self.context_size
        # .astype(np.int64): uint16 -> int64, потому что nn.Embedding ждёт long
        chunk = torch.from_numpy(self.tokens[start:start + self.context_size + 1].astype(np.int64))
        return chunk[:-1], chunk[1:]  # x и y со сдвигом на 1, как в LMDataset

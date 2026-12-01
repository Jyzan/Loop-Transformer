"""Collate complete, pre-tokenized SFT conversations into document-isolated packs."""

from dataclasses import dataclass

import torch


@dataclass
class Document:
    input_ids: torch.Tensor
    assistant_start: int
    assistant_stop: int


def collate_packs(packs, *, sequence_length, pad_token_id):
    """Build native unshifted HF labels and FA2 varlen offsets over all rows."""
    if not packs or sequence_length < 1:
        raise ValueError("Expected a nonempty packed batch")
    shape = (len(packs), sequence_length)
    ids = torch.full(shape, pad_token_id, dtype=torch.long)
    labels = torch.full(shape, -100, dtype=torch.long)
    positions = torch.empty(shape, dtype=torch.long)
    boundaries = [0]
    for row, documents in enumerate(packs):
        if not documents:
            raise ValueError("A pack needs at least one conversation")
        offset = 0
        for doc in documents:
            tokens = torch.as_tensor(doc.input_ids, dtype=torch.long)
            length = tokens.numel()
            if tokens.ndim != 1 or not 0 < doc.assistant_start < doc.assistant_stop <= length:
                raise ValueError("Invalid token sequence or assistant span")
            end = offset + length
            if end > sequence_length:
                raise ValueError("Complete conversation does not fit the pack")
            ids[row, offset:end] = tokens
            positions[row, offset:end] = torch.arange(length)
            labels[row, offset + doc.assistant_start:offset + doc.assistant_stop] = (
                tokens[doc.assistant_start:doc.assistant_stop]
            )
            boundaries.append(boundaries[-1] + length)
            offset = end
        if offset < sequence_length:
            padding = sequence_length - offset
            positions[row, offset:] = torch.arange(padding)
            boundaries.append(boundaries[-1] + padding)
    lengths = [end - start for start, end in zip(boundaries, boundaries[1:])]
    cu = torch.tensor(boundaries, dtype=torch.int32)
    return dict(input_ids=ids, position_ids=positions, labels=labels, cu_seq_lens_q=cu,
                cu_seq_lens_k=cu, max_length_q=max(lengths), max_length_k=max(lengths))

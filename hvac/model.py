import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from transformers import BertConfig, BertModel

from .data import LABELS


def collate(rows, vocab):
    sequences, targets = zip(*rows)
    width = min(64, max(len(t) for seq in sequences for t in seq))

    def encode(token):
        ids = [2] + [vocab.get(c, 1) for c in token[:width]]
        return ids + [0] * (width + 1 - len(ids))

    chars = pad_sequence(
        [torch.tensor([encode(t) for t in seq]) for seq in sequences], batch_first=True
    )
    labels = pad_sequence(
        [torch.tensor(y) for y in targets], batch_first=True, padding_value=-100
    )
    return chars, labels


class CharacterEncoder(nn.Module):
    def __init__(self, size, hidden):
        super().__init__()
        self.emb = nn.Embedding(size, 128, padding_idx=0)
        self.pos = nn.Embedding(65, 128)
        self.layers = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(128, 4, 512, 0.1, "gelu", batch_first=True),
            2,
            enable_nested_tensor=False,
        )
        for param in self.layers.parameters():
            if param.ndim > 1:
                nn.init.xavier_uniform_(param)
        self.project = nn.Linear(128, hidden)

    def forward(self, x):
        h = self.emb(x) + self.pos(torch.arange(x.size(1), device=x.device))
        return self.project(self.layers(h, src_key_padding_mask=x.eq(0))[:, 0])


class HVACModel(nn.Module):
    def __init__(self, size, config=None):
        super().__init__()
        self.bert = (
            BertModel.from_pretrained(
                "google-bert/bert-base-cased", add_pooling_layer=False
            )
            if config is None
            else BertModel(config, add_pooling_layer=False)
        )
        hidden = self.bert.config.hidden_size
        self.cte = CharacterEncoder(size, hidden)
        self.head = nn.Linear(hidden, len(LABELS))

    def forward(self, chars):
        mask = chars[:, :, 0].ne(0)
        batch, length = mask.shape
        enc = self.cte(chars[mask])
        x = enc.new_zeros(batch, length + 2, enc.shape[-1])
        x[:, 1:-1][mask] = enc
        # CLS and SEP IDs in the cased BERT vocabulary.
        emb = self.bert.get_input_embeddings().weight
        x[:, 0] = emb[101]
        ends = mask.sum(1) + 1
        x[torch.arange(batch, device=x.device), ends] = emb[102].to(x.dtype)
        attention = torch.arange(length + 2, device=x.device)[None, :] <= ends[:, None]
        h = self.bert(
            inputs_embeds=x, attention_mask=attention.long()
        ).last_hidden_state
        return self.head(h[:, 1:-1])


def restore(path, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["labels"] != LABELS:
        raise ValueError("Incompatible labels")
    model = HVACModel(len(state["vocab"]), BertConfig.from_dict(state["config"]))
    model.load_state_dict(state["model"])
    return model.to(device).eval(), state["vocab"]


def precision(device):
    return torch.autocast(
        device.type,
        dtype=torch.bfloat16,
        enabled=device.type == "cuda" and torch.cuda.is_bf16_supported(),
    )

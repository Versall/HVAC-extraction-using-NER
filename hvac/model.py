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


CTE_NORM = "rmsnorm-post-v1"


class RMSCharacterLayer(nn.TransformerEncoderLayer):
    def __init__(self):
        super().__init__(128, 4, 512, 0.1, "gelu", batch_first=True)
        self.norm1 = nn.RMSNorm(128, eps=1e-6)
        self.norm2 = nn.RMSNorm(128, eps=1e-6)

    def forward(self, src, src_mask=None, src_key_padding_mask=None, is_causal=False):
        # The fused TransformerEncoderLayer inference path assumes LayerNorm.
        attention = self.self_attn(
            src,
            src,
            src,
            attn_mask=src_mask,
            key_padding_mask=src_key_padding_mask,
            need_weights=False,
            is_causal=is_causal,
        )[0]
        x = self.norm1(src + self.dropout1(attention))
        ff = self.linear2(self.dropout(self.activation(self.linear1(x))))
        return self.norm2(x + self.dropout2(ff))


class CharacterEncoder(nn.Module):
    def __init__(self, size, hidden, legacy=False):
        super().__init__()
        self.emb = nn.Embedding(size, 128, padding_idx=0)
        self.pos = nn.Embedding(65, 128)
        self.layers = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(128, 4, 512, 0.1, "gelu", batch_first=True)
            if legacy
            else RMSCharacterLayer(),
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
    def __init__(self, size, config=None, *, legacy=False):
        super().__init__()
        self.bert = (
            BertModel.from_pretrained(
                "google-bert/bert-base-cased", add_pooling_layer=False
            )
            if config is None
            else BertModel(config, add_pooling_layer=False)
        )
        hidden = self.bert.config.hidden_size
        self.cte = CharacterEncoder(size, hidden, legacy)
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
    return restore_state(state, device)


def restore_state(state, device):
    if state["labels"] != LABELS:
        raise ValueError("Incompatible labels")
    legacy = "cte.layers.layers.0.norm1.bias" in state["model"]
    expected = "layernorm" if legacy else CTE_NORM
    if state.get("cte_norm", expected) != expected:
        raise ValueError("Incompatible CTE normalization")
    model = HVACModel(
        len(state["vocab"]), BertConfig.from_dict(state["config"]), legacy=legacy
    )
    model.load_state_dict(state["model"])
    return model.to(device).eval(), state["vocab"]


def precision(device):
    return torch.autocast(
        device.type,
        dtype=torch.bfloat16,
        enabled=device.type == "cuda" and torch.cuda.is_bf16_supported(),
    )

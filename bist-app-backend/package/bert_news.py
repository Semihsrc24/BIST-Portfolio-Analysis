"""BERTurk sentence encoder, then a supervised finance classifier on pooled tokens."""
from pathlib import Path
from threading import Lock

import numpy as np
import torch
from torch import nn
from transformers import BertModel, BertTokenizerFast
from safetensors.torch import load_file
from .hybrid import SENTIMENT

DIR = Path(__file__).resolve().parents[1] / "saved_models/bert"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def classifier():
    return nn.Sequential(nn.LayerNorm(768), nn.Dropout(.15), nn.Linear(768, 192),
                         nn.GELU(), nn.Dropout(.25), nn.Linear(192, len(SENTIMENT)))


class Encoder:
    def __init__(self):
        self.tokenizer = BertTokenizerFast(vocab_file=str(DIR / "vocab.txt"), do_lower_case=False)
        self.model = BertModel.from_pretrained(DIR, local_files_only=True, use_safetensors=True,
                                               add_pooling_layer=False).eval().to(DEVICE)
        if DEVICE == "cuda":
            self.model.half()

    @torch.inference_mode()
    def embed(self, titles, progress=False):
        texts = list(titles)
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        result = np.empty((len(order), 768), dtype="float32")
        batch = 128 if DEVICE == "cuda" else 32
        for i in range(0, len(order), batch):
            idx = order[i:i+batch]
            tokens = self.tokenizer([texts[j] for j in idx], max_length=64, truncation=True,
                                    padding=True, pad_to_multiple_of=8, return_tensors="pt").to(DEVICE)
            output = self.model(**tokens).last_hidden_state.float()
            mask = tokens.attention_mask.unsqueeze(-1)
            result[idx] = ((output * mask).sum(1) / mask.sum(1)).cpu().numpy()
            if progress and i % 8192 == 0:
                print(f"Encoded {i}/{len(order)}", flush=True)
        return result


class BertNews:
    def __init__(self):
        self.encoder = Encoder()
        self.inference_lock = Lock()
        self.head = classifier()
        self.head.load_state_dict(load_file(DIR / "classifier.safetensors"))
        self.head.eval()

    @torch.inference_mode()
    def predict(self, titles):
        # The fast tokenizer mutates padding settings. Serialize watchlist calls.
        with self.inference_lock:
            vectors = self.encoder.embed(titles, progress=len(titles) > 5000)
        return self.head(torch.from_numpy(vectors)).softmax(1).numpy()

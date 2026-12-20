"""Finance transfer learning with a frozen Turkish encoder. No 2021 labels in training."""
import json
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from safetensors.torch import save_file, load_file

from package.bert_news import DIR, DEVICE, Encoder, classifier
from package.hybrid import SENTIMENT
from .train_sentiment import read_archive


def train():
    torch.set_num_threads(4)
    torch.manual_seed(42)
    data = read_archive().drop_duplicates("key")
    data = data[data.tarih < "2022-01-01"]
    split = int((data.tarih < "2021-01-01").sum())
    print("BERT", DEVICE, len(data), split, flush=True)
    vectors = Encoder().embed(data.title, progress=True)
    x = torch.from_numpy(vectors).to(DEVICE)
    y = torch.tensor(data.label.map({label: i for i, label in enumerate(SENTIMENT)}).to_numpy(), dtype=torch.long, device=DEVICE)
    head = classifier().to(DEVICE)
    opt = torch.optim.AdamW(head.parameters(), lr=.002, weight_decay=.01)
    weights = (split / (3 * y[:split].bincount())).sqrt()
    for epoch in range(8):
        head.train()
        for indices in torch.randperm(split, device=DEVICE).split(512):
            loss = torch.nn.functional.cross_entropy(head(x[indices]), y[indices], weight=weights)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        print("epoch", epoch + 1, flush=True)
    path = DIR / "classifier.safetensors"
    save_file(head.cpu().state_dict(), path)
    head.load_state_dict(load_file(path))
    head.eval()
    with torch.inference_mode():
        pred = head(x[split:].cpu()).argmax(1).numpy()
    truth = y[split:].cpu().numpy()
    result = dict(encoder="dbmdz/bert-base-turkish-cased", revision=(DIR / "revision.txt").read_text(),
                  training=split, validation=len(truth), labels=SENTIMENT, epochs=8,
                  accuracy=accuracy_score(truth, pred), macro_f1=f1_score(truth, pred, average="macro"),
                  confusion_matrix=confusion_matrix(truth, pred).tolist(),
                  majority_accuracy=float(np.mean(truth == y[:split].bincount().argmax().item())))
    Path("reports/bert.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    train()

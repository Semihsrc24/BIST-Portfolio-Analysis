"""Train two small attention models with the final ten available days reserved."""
import numpy as np
import torch
from safetensors.torch import save_file
from package.forward_net import NETWORKS
from .forward_data import WEIGHTS, CACHE, history, study_weights
from .intraday_train import DEVICE, windows


def split(date):
    cutoff = np.unique(date)[-10]
    return np.flatnonzero(date < cutoff), np.flatnonzero(date >= cutoff)


@torch.no_grad()
def predict(net, seq, ends):
    net.eval()
    return torch.cat([net(windows(seq, part)).softmax(1).cpu()
                      for part in ends.split(1024)]).numpy()


def train():
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    d = history()
    torch.set_num_threads(3)
    seq = torch.tensor(d["seq"], device=DEVICE)
    positions = torch.tensor(d["idx"], dtype=torch.long, device=DEVICE)
    y = torch.tensor(d["y"], dtype=torch.long, device=DEVICE)
    train, valid = split(d["date"])
    weights = torch.tensor(study_weights(d, train, "forward_sequence"), device=DEVICE)
    print(DEVICE, len(train), len(valid), flush=True)
    for name, cls in NETWORKS.items():
        torch.manual_seed(812)
        rng = np.random.default_rng(812)
        net = cls().to(DEVICE)
        optimizer = torch.optim.AdamW(net.parameters(), lr=.002)
        for epoch in range(5):
            net.train()
            order = rng.permutation(train)
            total = torch.zeros(1, device=DEVICE)
            for start in range(0, len(order), 1024):
                rows = torch.tensor(order[start:start+1024], device=DEVICE)
                x = windows(seq, positions[rows])
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE=="cuda" and torch.cuda.is_bf16_supported()):
                    logits = net(x)
                    loss = torch.nn.functional.cross_entropy(logits, y[rows], reduction="none")
                    loss = (loss * weights[rows]).sum() / weights[rows].sum()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                total += loss.detach() * len(rows)
            print(name, epoch, total.item()/len(train), flush=True)
        prob = predict(net, seq, positions[valid])
        np.save(CACHE / f"{name}.npy", prob)
        save_file(net.cpu().state_dict(), WEIGHTS / f"{name}.safetensors")


if __name__ == "__main__":
    train()

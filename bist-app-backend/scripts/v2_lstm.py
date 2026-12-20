"""Train the recurrent candidate and generate predictions without reading holdout labels."""
import json
import numpy as np
import torch
from safetensors.torch import save_file

from package.v2 import DATA, MODEL, LENGTH, SEQ, COLUMNS
from package.adversarial import indexed_weights
from package.v2_net import SequenceModel

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def main(live=False):
    torch.manual_seed(87)
    torch.set_num_threads(3)
    rng = np.random.default_rng(87)
    load = lambda name: np.load(DATA / "matrix" / (name+".npy"), mmap_mode="r")
    dates = load("target_date")
    cutoff = np.datetime64("2023-01-01","D").astype(int)
    train = np.arange(len(dates)) if live else np.flatnonzero(dates < cutoff)
    folder = MODEL / "live" if live else MODEL
    if not len(train):
        raise ValueError("No training examples")
    chosen = rng.choice(train, min(len(train), 240000), replace=False)
    weights = indexed_weights(load("x"), load("date"), COLUMNS, train, "daily_live" if live else "daily")
    weights = torch.as_tensor(weights, device=DEVICE)
    y = torch.as_tensor(load("y").copy(), device=DEVICE, dtype=torch.long)
    nxt = torch.as_tensor(load("next_return").copy(), device=DEVICE)
    idx = torch.as_tensor(load("idx").copy(), device=DEVICE, dtype=torch.long)
    seq = torch.as_tensor(load("seq").copy(), device=DEVICE)
    stats = seq[idx[chosen]]
    mu = stats.mean(dim=0)
    sd = stats.std(dim=0).clamp(min=.0001)
    seq = ((seq - mu) / sd).clamp(-6,6)
    steps = torch.arange(1-LENGTH, 1, device=DEVICE)
    def window(rows):
        return seq[idx[rows, None] + steps]
    model = SequenceModel(len(SEQ)).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=.002)
    print("LSTM", DEVICE, len(chosen), flush=True)
    losses = []
    for epoch in range(6):
        model.train()
        total = torch.zeros(1, device=DEVICE)
        rng.shuffle(chosen)
        for offset in range(0, len(chosen), 768):
            rows = torch.as_tensor(chosen[offset:offset+768], device=DEVICE)
            opt.zero_grad(set_to_none=True)
            pred = model(window(rows))
            loss = torch.nn.functional.cross_entropy(pred[:, :3], y[rows], reduction="none")
            loss += .1 * torch.nn.functional.mse_loss(pred[:, 3], nxt[rows] * 30., reduction="none")
            loss = (loss * weights[rows]).sum() / weights[rows].sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            total += loss.detach() * len(rows)
        losses.append(float(total.item()/len(chosen)))
        if not np.isfinite(losses[-1]):
            raise ValueError("Training diverged")
        print(epoch+1, losses[-1], flush=True)
    folder.mkdir(exist_ok=True, parents=True)
    save_file(model.cpu().state_dict(), folder / "lstm.safetensors")
    config = dict(steps=LENGTH, columns=SEQ, mean=mu.tolist(), std=sd.tolist(), rows=len(chosen),
                  losses=losses, device=DEVICE, layers=4, hidden=50)
    (folder/"lstm.json").write_text(json.dumps(config,indent=2))
    if live:
        return
    model.to(DEVICE).eval()
    arrays = np.full((len(idx), 4), np.nan, dtype=np.float32)
    evaluate = np.flatnonzero(load("date") >= cutoff)
    with torch.inference_mode():
        for offset in range(0, len(evaluate), 1024):
            rows = evaluate[offset:offset+1024]
            pred = model(window(torch.as_tensor(rows,device=DEVICE)))
            arrays[rows,:3] = pred[:,:3].softmax(dim=1).cpu().numpy()
            arrays[rows,3] = pred[:,3].cpu().numpy()/30
    np.save(DATA / "lstm.npy",arrays,allow_pickle=False)
    print("LSTM ready", len(evaluate),flush=True)


if __name__ == "__main__":
    main()

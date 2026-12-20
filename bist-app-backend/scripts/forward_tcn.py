"""Post-hoc architecture experiment. Select weights on development data only."""
import json
import torch
import numpy as np
from safetensors.torch import save_file
from package.temporal_hybrid import TemporalHybrid
from .forward_data import history, enrich, CACHE, OUT, WEIGHTS, study_weights
from .forward_deep import split
from .intraday_train import windows, DEVICE
from .v2_evaluate import metrics

ROOT = WEIGHTS / "tcn"


def tensors(d):
    return (torch.tensor(d["seq"], device=DEVICE),
            torch.tensor(d["idx"], device=DEVICE, dtype=torch.long),
            torch.tensor(d["full"][:,-7:], device=DEVICE))


@torch.no_grad()
def predict(net, inputs, rows):
    net.eval()
    seq, positions, context = inputs
    return torch.cat([net(windows(seq, positions[idx]),context[idx]).softmax(1).cpu()
                      for idx in torch.tensor(rows, device=DEVICE).split(1024)]).numpy()


def select(y, prob, tree):
    candidates = []
    for share in (1., .75, .5):
        p = prob * share + tree * (1-share)
        for sell in (.85, 1., 1.15):
            for buy in (1.,1.1,1.2,1.3,1.4,1.5):
                weights = [sell,1.,buy]
                m = metrics(y,(p*weights).argmax(1))
                score = .4*m["accuracy"]+.4*m["classes"]["AL"]["f1"]+.2*m["macro_f1"]
                candidates.append(dict(share=share, weights=weights, validation=m, score=score))
    eligible = [c for c in candidates if c["validation"]["classes"]["AL"]["recall"]>=.60
                and min(m["recall"] for m in c["validation"]["classes"].values())>=.20]
    return dict(accuracy=max(candidates,key=lambda c:c["validation"]["accuracy"]),
                balanced=max(eligible,key=lambda c:c["score"]))


def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(3)
    torch.manual_seed(924)
    rng = np.random.default_rng(924)
    d = enrich(history())
    train, valid = split(d["date"])
    weights = torch.tensor(study_weights(d, train, "forward_tcn", "full"), device=DEVICE)
    inputs = tensors(d)
    seq, pos, context = inputs
    y = torch.tensor(d["y"], device=DEVICE, dtype=torch.long)
    net = TemporalHybrid().to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(),lr=.002)
    scores = []
    print(DEVICE,len(train),len(valid), flush=True)
    for epoch in range(5):
        net.train()
        order = rng.permutation(train)
        for j in range(0,len(order),1024):
            rows = torch.tensor(order[j:j+1024],device=DEVICE)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16,enabled=DEVICE=="cuda" and torch.cuda.is_bf16_supported()):
                output = net(windows(seq,pos[rows]),context[rows])
                loss = torch.nn.functional.cross_entropy(output,y[rows],reduction="none")
                loss = (loss*weights[rows]).sum()/weights[rows].sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        p = predict(net,inputs,valid)
        nll = float(-np.log(np.clip(p[np.arange(len(valid)),d["y"][valid]],1e-8,1.)).mean())
        print(epoch+1,nll,flush=True)
        if not scores or nll<min(scores):
            save_file(net.state_dict(),ROOT/"model.safetensors")
            np.save(CACHE/"tcn.npy",p)
        scores.append(nll)
    policy = select(d["y"][valid],np.load(CACHE/"tcn.npy"),np.load(CACHE/"full.npy"))
    report = dict(loss=scores,epoch=int(np.argmin(scores))+1,choices=policy)
    (OUT/"tcn_policy.json").write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    main()

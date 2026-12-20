"""Warm-start a temporal model and let a gated macro branch adjust its logits."""
import json
import numpy as np
import torch
from torch import nn
from safetensors.torch import load_file, save_file
from .global_regime import WEIGHTS, OUT
from .global_prices import RUN as BASE
from .forward_tcn import TemporalHybrid, ROOT, predict, DEVICE, windows
from .global_boost import dataset
from package.intraday import DATA


class MacroNetwork(nn.Module):
    def __init__(self, count):
        super().__init__()
        self.core=TemporalHybrid()
        self.effects=nn.Sequential(nn.Linear(2*count,48),nn.SiLU(),nn.Dropout(.25),
                                   nn.Linear(48,16),nn.SiLU(),nn.Linear(16,3))
        nn.init.zeros_(self.effects[-1].weight)
        nn.init.zeros_(self.effects[-1].bias)

    def forward(self,seq,context):
        base=self.core(seq,context[:,:7])
        extra=context[:,7:]
        values=torch.nan_to_num(extra,nan=0.).clamp(-4,4)
        available=torch.isfinite(extra).float()
        return base+self.effects(torch.cat([values,available],dim=1))


def inputs(part,x,center,scale):
    if part=="study":
        seq=np.load(DATA/"matrix/seq.npy")
        idx=np.load(DATA/"matrix/minute_idx.npy")
    else:
        data=np.load(BASE/(part+"_sequence.npz"))
        seq,idx=data["seq"],data["idx"]
    ctx=x[:,55:].copy()
    ctx[:,7:]=(ctx[:,7:]-center)/scale
    return (torch.tensor(seq,device=DEVICE),torch.tensor(idx,dtype=torch.long,device=DEVICE),
            torch.tensor(ctx,device=DEVICE))


def main():
    torch.set_num_threads(3)
    torch.manual_seed(230)
    rng=np.random.default_rng(230)
    x,y,train,valid,weights=dataset()
    weights=torch.tensor(weights,device=DEVICE)
    sample=x[train[::4],62:]
    center=np.nan_to_num(np.nanmean(sample,axis=0))
    scale=np.maximum(np.nan_to_num(np.nanstd(sample,axis=0)),.00001)
    np.savez(WEIGHTS/"norm.npz",center=center,scale=scale)
    data=inputs("study",x,center,scale)
    seq,ends,context=data
    model=MacroNetwork(len(center)).to(DEVICE)
    model.core.load_state_dict(load_file(str(ROOT/"model.safetensors")))
    optimizer=torch.optim.AdamW([dict(params=model.core.parameters(),lr=.00045),
                                 dict(params=model.effects.parameters(),lr=.001)])
    labels=torch.tensor(y,device=DEVICE,dtype=torch.long)
    losses=[]
    for epoch in range(4):
        order=rng.permutation(train)
        model.train()
        for start in range(0,len(order),1024):
            rows=torch.tensor(order[start:start+1024],device=DEVICE)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16,enabled=DEVICE=="cuda" and torch.cuda.is_bf16_supported()):
                logits=model(windows(seq,ends[rows]),context[rows])
                loss=nn.functional.cross_entropy(logits,labels[rows],reduction="none")
                loss=(loss*weights[rows]).sum()/weights[rows].sum()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
        p=predict(model,data,valid)
        value=float(-np.log(p[np.arange(len(valid)),y[valid]].clip(1e-8)).mean())
        print(epoch,value,flush=True)
        if not losses or value<min(losses):
            save_file(model.state_dict(),WEIGHTS/"net.safetensors")
            np.save(BASE/"net.npy",p)
        losses.append(value)
    (OUT/"neural.json").write_text(json.dumps(dict(validation_loss=losses,epoch=int(np.argmin(losses))+1)))


if __name__=="__main__":
    main()

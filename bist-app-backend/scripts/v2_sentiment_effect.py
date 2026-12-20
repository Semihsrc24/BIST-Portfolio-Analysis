"""Post-hoc diagnostic, separate from model selection. Fit only on pre-2025 forecasts."""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax

from package.v2 import DATA, MODEL
from .v2_trees import load, splits, day
from .v2_evaluate import metrics


def fit(p, y, tone):
    center = float(np.mean(tone))
    x = (tone-center)[:,None]
    logp = np.log(p)
    actual = np.eye(3)[y]
    def objective(w):
        lp = log_softmax(logp+x*w,axis=1)
        return -(actual*lp).sum()+500*(w@w), (x*(np.exp(lp)-actual)).sum(0)+1000*w
    result = minimize(objective,np.zeros(3),jac=True,method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(result.message)
    return dict(center=center, weights=result.x.tolist(), examples=len(y))


def apply(p,tone,params):
    shift = (tone-params["center"])[:,None] * np.asarray(params["weights"])
    return softmax(np.log(p)+shift.clip(-.1,.1),axis=1)


def loss(p,y):
    return float(-np.log(p[np.arange(len(y)),y]).mean())


def main():
    policy = json.loads((MODEL / "policy.json").read_text())
    _,valid,test=splits()
    x,y=load("x"),load("y")
    forecasts = [np.load(DATA/(name+".npy"),mmap_mode="r") for name in ("xgb","lgb","lstm")]
    def predict(rows):
        return sum(w*p[rows,:3].astype(float) for w,p in zip(policy["mix"], forecasts))
    dates,ends = load("date"),load("target_date")
    sample = valid[x[valid,-1]>0]
    start = day("2024-01-01")
    fit_rows, check = sample[ends[sample]<start], sample[dates[sample]>=start]
    initial=fit(predict(fit_rows),y[fit_rows],x[fit_rows,-3])
    pred=predict(check)
    baseline=loss(pred,y[check])
    changed=loss(apply(pred,x[check,-3],initial),y[check])
    params=fit(predict(sample),y[sample],x[sample,-3])
    params.update(validation_rows=len(check),log_loss_before=baseline,log_loss_after=changed,
                  default_enabled=changed<baseline,fit_end="2024-12-31")
    (MODEL / "sentiment.json").write_text(json.dumps(params,indent=2))
    base=predict(test)
    corrected=base.copy()
    observed=x[test,-1]>0
    corrected[observed]=apply(base[observed],x[test[observed],-3],params)
    bias=[1,1,policy["buy_weight"]]
    a,b=(base*bias).argmax(1),(corrected*bias).argmax(1)
    report=dict(params=params, changed=int((a!=b).sum()),with_news=int(observed.sum()),
                before=metrics(y[test],a),after=metrics(y[test],b),
                observed_loss=[loss(p[observed],y[test[observed]]) for p in (base,corrected)])
    Path("reports/v2_sentiment_effect.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(params,report["changed"],report["after"]["accuracy"],report["after"]["classes"]["AL"])


if __name__=="__main__":
    main()

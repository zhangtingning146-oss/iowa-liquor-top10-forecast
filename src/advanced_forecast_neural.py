"""Small global sequence models and a within-month RankNet-style objective."""
import numpy as np
import torch
from torch import nn


class SequenceNet(nn.Module):
    def __init__(self, length, kind):
        super().__init__()
        self.kind=kind
        if kind=="gru":
            self.sequence=nn.GRU(3,16,batch_first=True)
            self.head=nn.Linear(18,1)
        else:
            self.temporal=nn.Sequential(nn.Linear(length,20),nn.GELU(),nn.Linear(20,length))
            self.channels=nn.Sequential(nn.Linear(3,12),nn.GELU(),nn.Linear(12,3))
            self.head=nn.Linear(3*length+2,1)

    def forward(self,x,calendar):
        if self.kind=="gru":
            x=self.sequence(x)[0][:,-1,:]
        else:
            x=x+self.temporal(x.transpose(1,2)).transpose(1,2)
            x=x+self.channels(x)
            x=x.flatten(1)
        return self.head(torch.cat([x,calendar],dim=1)).squeeze(1)


def fit_sequence(train,target,spec,device):
    torch.set_num_threads(2)
    torch.manual_seed(spec.seed)
    history=24 if spec.alpha==24 else 12
    tensor=lambda v:torch.as_tensor(v,dtype=torch.float32,device=device)
    def sequence(f):
        q=f[[f"seq{k}" for k in range(history,0,-1)]].to_numpy(float)
        known=np.isfinite(q)
        visited=f[[f"seen{k}" for k in range(12,0,-1)]].to_numpy(float)
        if history==24:
            visited=np.column_stack((np.zeros((len(f),12))-1,visited))
        x=np.stack((np.arcsinh(np.nan_to_num(q)/24),known,visited),axis=-1)
        c=f[["g4_sin","g4_cos"]].to_numpy()
        return tensor(x),tensor(c)
    x,c=sequence(train)
    y=tensor(np.arcsinh(train.actual_qty.to_numpy()/24))
    z,v=sequence(target)
    model=SequenceNet(history,spec.family).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.008,weight_decay=.01)
    lossfn=nn.SmoothL1Loss()
    rng=np.random.default_rng(spec.seed)
    curve=[]
    for epoch in range(10):
        errors=[]
        for indices in np.array_split(rng.permutation(len(y)),max(1,len(y)//384)):
            opt.zero_grad()
            loss=lossfn(model(x[indices],c[indices]),y[indices])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),2.)
            opt.step()
            errors.append(float(loss.detach()))
        curve.append(dict(epoch=epoch+1,training_loss=float(np.mean(errors))))
    with torch.no_grad():
        estimate=model(z,v).cpu().numpy()
    forecast=24*np.sinh(np.clip(estimate,-9,9))
    return forecast,dict(estimator=model.cpu(),curve=curve,history=history),dict(
        raw_columns=history*3+2,encoded_columns=history*3+2,device=device,epochs=len(curve))


def fit_pairs(train,a,b,spec):
    torch.set_num_threads(2)
    torch.manual_seed(spec.seed)
    rng=np.random.default_rng(spec.seed)
    left=[]
    right=[]
    weight=[]
    for j in train.groupby("month",sort=False).indices.values():
        actual=train.actual_rank.iloc[j].to_numpy()
        high=j[np.isfinite(actual)&(actual<=18)]
        other=j[np.isfinite(actual)&(actual<=40)]
        if not len(high) or not len(other):
            continue
        for i in high:
            targets=rng.choice(other,min(len(other),12),replace=False)
            lo=targets[train.actual_rank.iloc[targets].to_numpy()>train.actual_rank.iloc[i]]
            left.extend([i]*len(lo))
            right.extend(lo)
            if spec.weight=="volume":
                diff=train.actual_qty.iloc[i]-train.actual_qty.iloc[lo].to_numpy()
                weight.extend(np.clip(np.log1p(np.maximum(0,diff)/80),.5,3))
            else:
                near=(6<=train.actual_rank.iloc[i]<=12)&train.actual_rank.iloc[lo].between(8,18)
                weight.extend(np.where(near,2.5,1.))
    if not left:
        raise ValueError("No within-month pairs")
    x=torch.as_tensor(np.asarray(a),dtype=torch.float32)
    z=torch.as_tensor(np.asarray(b),dtype=torch.float32)
    left,right,weight=np.asarray(left),np.asarray(right),torch.as_tensor(weight,dtype=torch.float32)
    model=nn.Sequential(nn.Linear(x.shape[1],16),nn.Tanh(),nn.Linear(16,1))
    opt=torch.optim.AdamW(model.parameters(),lr=.007,weight_decay=.04)
    for _ in range(8):
        for i in np.array_split(rng.permutation(len(left)),max(1,len(left)//256)):
            opt.zero_grad()
            diff=model(x[left[i]])[:,0]-model(x[right[i]])[:,0]
            loss=(nn.functional.softplus(-diff)*weight[i]).mean()
            loss.backward()
            opt.step()
    with torch.no_grad():
        return model(z)[:,0].numpy(),model

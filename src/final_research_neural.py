"""Compact global forecasting networks for hourly-independent monthly SKU panels."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class DeepAR(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.rnn = nn.GRU(5, width, batch_first=True)
        self.distribution = nn.Linear(width, 2)

    def forward(self, x, calendar, graph=None):
        state, _ = self.rnn(torch.cat([x, calendar[:, None].expand(-1, x.shape[1], -1)], -1))
        params = self.distribution(state)
        return params[..., 0], F.softplus(params[..., 1]) + .08


class NHits(nn.Module):
    def __init__(self, history, width):
        super().__init__()
        self.stacks = nn.ModuleList(
            nn.Sequential(nn.Linear((history // pool) * 3 + 2, width), nn.ReLU(),
                          nn.Linear(width, history + knots))
            for pool, knots in ((4, 1), (2, 2), (1, 3)))
        self.history = history

    def forward(self, x, calendar, graph=None):
        signal, masks = x[:, :, :1], x[:, :, 1:]
        forecast = 0
        for layer, pool in zip(self.stacks, (4, 2, 1), strict=True):
            h = torch.cat([signal, masks], -1).transpose(1, 2)
            pooled = F.max_pool1d(h, pool).flatten(1)
            components = layer(torch.cat([pooled, calendar], 1))
            signal = signal - components[:, :self.history, None]
            knots = components[:, None, self.history:]
            forecast = forecast + F.interpolate(knots, 3, mode="linear", align_corners=True)[:, 0]
        return forecast


class GatedResidual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.value = nn.Sequential(nn.Linear(width,width), nn.ELU(), nn.Linear(width,width))
        self.gate = nn.Linear(width,width)
        self.norm = nn.LayerNorm(width)

    def forward(self, x):
        return self.norm(x + self.value(x)*torch.sigmoid(self.gate(x)))


class TFT(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.embeddings = nn.ModuleList(nn.Linear(1,width) for _ in range(3))
        self.selection = nn.Sequential(nn.Linear(5,width),nn.ELU(),nn.Linear(width,3))
        self.context = nn.Linear(2,width)
        self.local = nn.LSTM(width,width,batch_first=True)
        self.temporal = GatedResidual(width)
        self.enrich = GatedResidual(width)
        self.attention = nn.MultiheadAttention(width,2,batch_first=True)
        self.final = GatedResidual(width)
        self.quantiles = nn.Linear(width,3)

    def forward(self, x, calendar, graph=None):
        ctx = calendar[:,None].expand(-1,x.shape[1],-1)
        v = torch.stack([layer(x[:,:,i:i+1]) for i,layer in enumerate(self.embeddings)],2)
        w = self.selection(torch.cat([x,ctx],-1)).softmax(-1)
        hidden,_ = self.local((v*w[...,None]).sum(2))
        hidden = self.enrich(self.temporal(hidden)+self.context(calendar)[:,None])
        attention,_ = self.attention(hidden[:,-1:],hidden,hidden,need_weights=False)
        return self.quantiles(self.final(hidden[:,-1]+attention[:,0]))


class StoreGNN(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.encoder = nn.GRU(3,width,batch_first=True)
        self.self_projection = nn.Linear(width,width)
        self.neighbor_projection = nn.Linear(width,width,bias=False)
        self.output = nn.Sequential(nn.Linear(width+2,width),nn.ReLU(),nn.Linear(width,1))

    def forward(self,x,calendar,graph=None):
        hidden,_ = self.encoder(x)
        h = hidden[:,-1]
        neighbor = graph @ h
        combined = F.relu(self.self_projection(h)+self.neighbor_projection(neighbor))
        return self.output(torch.cat([combined,calendar],1))[:,0]


MODELS = {"deepar":DeepAR,"nhits":NHits,"tft":TFT,"gnn":StoreGNN,"gnn_self":StoreGNN}


def loss_and_prediction(kind, result, y, x):
    if kind=="deepar":
        mu, sd = result
        target = torch.cat([x[:,1:,0],y[:,:1]],1)
        weights = torch.cat([x[:,1:,1]*.2,torch.ones_like(y[:,:1])],1)
        loss = -(torch.distributions.Normal(mu,sd).log_prob(target)*weights).sum()/weights.sum()
        return loss,mu[:,-1],(mu[:,-1]-1.28155*sd[:,-1],mu[:,-1]+1.28155*sd[:,-1])
    if kind=="tft":
        d = y[:,:1]-result
        q = result.new_tensor([.1,.5,.9])
        z = torch.sort(result,dim=1).values
        return torch.maximum(q*d,(q-1)*d).mean(),z[:,1],(z[:,0],z[:,2])
    if kind=="nhits":
        return F.smooth_l1_loss(result,y[:,:3]),result[:,0],None
    return F.smooth_l1_loss(result,y[:,0]),result,None


def fit(kind,train,target,graph,device,width,history,epochs,seed,aux):
    torch.manual_seed(seed)
    if device=="cuda":
        torch.cuda.reset_peak_memory_stats()
    cls=MODELS[kind]
    model=(cls(history,width) if kind=="nhits" else cls(width)).to(device)
    tensor=lambda z:torch.as_tensor(z,dtype=torch.float32,device=device)
    def inputs(f):
        q=f[[f"seq{k}" for k in range(history,0,-1)]].to_numpy()
        obs=np.isfinite(q)
        visited=f[[f"seen{k}" for k in range(12,0,-1)]].to_numpy()
        if history==24:
            visited=np.column_stack((np.full((len(f),12),-1),visited))
        return tensor(np.stack((np.arcsinh(np.nan_to_num(q)/24),obs,visited),-1)),tensor(f[["g4_sin","g4_cos"]].to_numpy())
    x,c=inputs(train)
    xv,cv=inputs(target)
    y=tensor(np.arcsinh(aux/24))
    rng=np.random.default_rng(seed)
    opt=torch.optim.AdamW(model.parameters(),lr=.006,weight_decay=.01)
    curve=[]
    gnn=kind.startswith("gnn")
    # Batch a full origin's graph so the relational features never cross months.
    graph_batches=[]
    if gnn:
        for month,indices in train.groupby("month",sort=False).indices.items():
            adj=graph(month,train.item_no.iloc[indices].to_numpy(),kind=="gnn_self")
            graph_batches.append((indices,tensor(adj)))
    for epoch in range(epochs):
        model.train()
        ms=[]
        batches=graph_batches if gnn else [(ix,None) for ix in np.array_split(
            rng.permutation(len(train)),max(1,len(train)//384))]
        for ix,adj in batches:
            opt.zero_grad(set_to_none=True)
            loss,*_=loss_and_prediction(kind,model(x[ix],c[ix],adj),y[ix],x[ix])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),2)
            opt.step()
            ms.append(float(loss.detach()))
        curve.append(float(np.mean(ms)))
    model.eval()
    adj=tensor(graph(target.month.iloc[0],target.item_no.to_numpy(),kind=="gnn_self")) if gnn else None
    with torch.no_grad():
        _,z,interval=loss_and_prediction(kind,model(xv,cv,adj),
                                         torch.zeros((len(target),3),device=device),xv)
    transform=lambda value:24*np.sinh(value.detach().cpu().numpy().clip(-9,9))
    return transform(z),None if interval is None else tuple(transform(a) for a in interval),curve,dict(
        parameters=sum(p.numel() for p in model.parameters()),
        gpu_peak_bytes=torch.cuda.max_memory_allocated() if device=="cuda" else 0)

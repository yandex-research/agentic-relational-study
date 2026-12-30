"""Multi-task engagement model."""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


def active_small(cols):
    z = []
    for c in cols:
        if c.startswith(('u_','e_','pf_','lang_')):
            if c in ['u_acct','u_prev_reg','u_reg_rate','u_year','pf_nr','e_qtr']:continue
            z.append(c)
        elif c.startswith('b_'):
            if c not in ['b_cleanup','b_populist','b_stellar_question','b_lifejacket','b_fanatic','b_quorum','b_guru','b_necromancer','b_tag','b_announcer','b_revival','b_enlightened','b_excavator','b_organizer','b_benefactor','b_civic_duty','b_great_answer','b_great_question']:
                z.append(c)
        elif c.startswith(('a_all','a_direct','a_q','a_ans','a_comment','a_accept','a_edit','a_com','a_post','a_mention','a_bounty','a_last','a_after','a_join','a_freq','a_frac','a_perday')):
            z.append(c)
        elif c.startswith(('r_up','r_won','r_rep','r_dn','r_ass','r_earlyvote','r_can_vote','r_scholar_now','r_top','r_pos','r_ratio','r_gain','s_ask','s_almost','s_teacher','s_student','i_ans','i_com','i_closed','i_all','i_since','i_last','q_mean_')):
            z.append(c)
    return z


def convert(x, v, device='cuda'):
    # Column-wise signed log compression. Normalization uses training only.
    def raw(df):
        y = torch.as_tensor(df.to_numpy(dtype=np.float32).T,device=device).T.contiguous()
        for a in torch.split(y,150000):
            signed = a.sign()
            a.abs_().log1p_().mul_(signed)
        return y
    x,v=raw(x),raw(v)
    var,mu=torch.var_mean(x,dim=0)
    std=var.sqrt().clamp(min=.18)
    for a in (x,v):
        a.sub_(mu).div_(std).clamp_(-6,6)
    return x,v


def model(layers,nout,drop,seed):
    torch.manual_seed(seed)
    blocks = []
    for d, e in zip(layers,layers[1:]):
        blocks.extend([nn.Linear(d,e),nn.BatchNorm1d(e),nn.SiLU(),nn.Dropout(drop)])
    blocks.append(nn.Linear(layers[-1],nout))
    m = nn.Sequential(*blocks)
    with torch.no_grad():m[-1].bias[:]=-3.
    return m


def fit(x,v,targets,loss_weights,seed=0,hidden=(192,128,64),drop=.25,batch=4096,epochs=15,
        lr=.002,device='cuda',log=None):
    torch.backends.cuda.matmul.allow_tf32 = True
    y = torch.as_tensor(targets,dtype=torch.float32,device=device).contiguous()
    w = torch.as_tensor(loss_weights,dtype=torch.float32,device=device).contiguous()
    net = model([x.size(1),*hidden],y.size(1),drop,seed).to(device)
    optim = torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.02,fused=True)
    pred = []
    for epoch in range(epochs):
        net.train()
        for pg in optim.param_groups:
            pg['lr'] = lr*(.25+.75*(1+np.cos(np.pi*epoch/epochs))*.5)
        for ii in torch.randperm(len(x),device=device).split(batch):
            if len(ii)<2:continue
            yhat = net(x[ii])
            loss = (F.binary_cross_entropy_with_logits(yhat,y[ii],reduction='none')*w[ii]).mean()
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
        net.eval()
        with torch.no_grad():
            p=torch.cat([net(a).sigmoid() for a in v.split(16384)],0).cpu().numpy()
        if log:log(epoch,p)
        pred.append(p[:,0])
    return np.stack(pred)

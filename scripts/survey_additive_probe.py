# Upper bound for *additive* composition: background and every single-change effect known exactly on that same background.
import sys,numpy as np
sys.path.insert(0,'.')
from q1.simulator import *
from q1.exploration import action_at
from q1_v5.prechange_design import functional_class
h=.05;sg=.0005
def F(X,p):
    v,q=X[:,2:4],X[:,:2]
    return h*(np.tanh(X[:,4:]@p.B.T)-p.d*v-p.b*np.linalg.norm(v,axis=1,keepdims=True)*v-p.kappa*q)
def roll(p,r,T=100):
    s=r.normal(0,.25,4);X=[]
    for t in range(T):
        a=action_at(t,r);X.append(np.r_[s,a]);s=transition(s,a,p,sigma=sg,rng=r)
    return np.array(X),s
nc=len({functional_class(p) for p in PROGRAMS})
print('classes',nc)
for reg in ('train','test_background_ood'):
    rel={};acc={'operator':[], 'additive':[]};chi=[]
    for b in range(24):
        r=np.random.default_rng(500+b);p=sample_params(r,reg)
        for pg in PROGRAMS:
            pt=apply_program(p,pg);X,_=roll(pt,r)
            f0=F(X,p);S=[F(X,intervention(p,i))-f0 for i in range(4)]
            add={g:f0+sum((S[c] for c in g),0*f0) for g in PROGRAMS}
            op={g:F(X,apply_program(p,g)) for g in PROGRAMS}
            true=op[pg]
            if len(pg)==2:
                e=add[pg]-true
                rel.setdefault(tuple(sorted(pg)) if set(pg)!={0,1} else pg,[]).append((np.linalg.norm(e)/np.linalg.norm(true-f0),np.sqrt(np.mean(e**2))/sg))
            y=true+r.normal(0,sg,true.shape)
            for n,D in (('operator',op),('additive',add)):
                best=min(PROGRAMS,key=lambda g:((y-D[g])**2).sum())
                acc[n].append((len(pg),functional_class(best)==functional_class(pg)))
    print('==',reg)
    for k,v in sorted(rel.items()): print('  U'+'U'.join(str(c+1) for c in k),'rel err of additive prediction=%.3f  RMS/sigma=%.1f'%tuple(np.mean(v,0)))
    for n,v in acc.items(): print('  class acc',n,'len2=%.3f all=%.3f'%(np.mean([a for l,a in v if l==2]),np.mean([a for _,a in v])))

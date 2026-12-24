# Oracle probe: changes defined as operators on an ARBITRARY law f(v,q,a) (no equation needed). Background & operators known exactly.
import sys,numpy as np,itertools
sys.path.insert(0,'.')
from q1.simulator import sample_params
from q1.exploration import action_at
h=.05;sg=.0005;N=100
c,s=np.cos(np.pi/6),np.sin(np.pi/6);R=np.array([[c,-s],[s,c]]);G=np.diag([1.5,1.]);w=np.array([.25,-.15])
O={'rot':lambda f:(lambda v,q,a:f(v,q,a@R.T)),
   'gain':lambda f:(lambda v,q,a:f(v,q,a@G.T)),
   'sat':lambda f:(lambda v,q,a:f(v,q,.5*np.tanh(a/.5))),
   'mass':lambda f:(lambda v,q,a:f(v,q,a)/1.4),
   'drag':lambda f:(lambda v,q,a:f(v,q,a)-.4*v),
   'wind':lambda f:(lambda v,q,a:f(v-w,q,a))}
K=list(O);P=[()]+[(k,) for k in K]+list(itertools.product(K,K))
def base(p,r):
    e=r.uniform(0,.1);m=r.uniform(-.2,.2)
    def f(v,q,a):  # existing law + unmodelled terms
        n=np.linalg.norm(v,axis=1,keepdims=True)
        return np.tanh(a@p.B.T)-p.d*v-p.b*n*v-p.kappa*q-e*v/np.sqrt(n**2+1e-3)+m*n*np.c_[-v[:,1],v[:,0]]
    return f
def ap(f,g):
    for k in g:f=O[k](f)
    return f
def roll(f,r):
    x=r.normal(0,.25,4);X=[]
    for t in range(N):
        a=np.asarray(action_at(t,r));X.append(np.r_[x,a]);q,v=x[:2],x[2:]
        v2=v+h*f(v[None],q[None],a[None])[0]+r.normal(0,sg,2);x=np.r_[q+h*v2,v2]
    return np.array(X)
nb=int(sys.argv[1])
for reg in ('train','test_background_ood'):
    nonadd={};order={};acc={'oper':[],'add':[],'noorder':[]};ordacc=[];cls=None
    for b in range(nb):
        r=np.random.default_rng(900+b);f=base(sample_params(r,reg),r)
        for g in P:
            X=roll(ap(f,g),r);q,v,a=X[:,:2],X[:,2:4],X[:,4:]
            E={k:h*ap(f,k)(v,q,a) for k in P};f0=E[()]
            A={k:f0+sum((E[(i,)]-f0 for i in k),0*f0) for k in P}
            if len(g)==2:
                nonadd.setdefault(g,[]).append(np.sqrt(np.mean((A[g]-E[g])**2))/sg)
                order.setdefault(g,[]).append(np.sqrt(np.mean((E[g[::-1]]-E[g])**2))/sg)
            y=E[g]+r.normal(0,sg,f0.shape)
            same=lambda u,z:np.abs(E[u]-E[z]).max()<1e-9
            for n,D in (('oper',E),('add',A)):
                z=min(P,key=lambda k:((y-D[k])**2).sum());acc[n].append((len(g),same(z,g)))
            if len(g)==2 and not same(g,g[::-1]): ordacc.append(((y-E[g])**2).sum()<((y-E[g[::-1]])**2).sum())
    print('==',reg,'programs',len(P))
    M=lambda d:{k:np.mean(x) for k,x in d.items()}
    na,od=M(nonadd),M(order)
    print(' non-additive (>1e-6 sigma):',sum(x>1e-6 for x in na.values()),'of',len(na),'; >1 sigma/coord:',sum(x>1 for x in na.values()))
    dis=[k for k in od if k[0]<k[1]]
    print(' unordered distinct pairs',len(dis),'non-commuting',sum(od[k]>1e-6 for k in dis),'; >0.5 sigma',sum(od[k]>.5 for k in dis))
    print(' order gap RMS/sigma:',{'-'.join(k):round(float(od[k]),2) for k in sorted(dis,key=lambda k:-od[k]) if od[k]>1e-6})
    for n in ('oper','add'): print(' class acc',n,'len2=%.3f all=%.3f'%(np.mean([z for l,z in acc[n] if l==2]),np.mean([z for _,z in acc[n]])))
    print(' order acc given correct pair set: %.3f (n=%d)'%(np.mean(ordacc),len(ordacc)))

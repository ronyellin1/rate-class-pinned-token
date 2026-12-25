"""Round 25 (25 Dec 2026). No rule registered: a comparison asked for by the reference audit.
Gao, Yang, Chen (arXiv:2609.28448, App. H.1, as read through a fetched extract) give, for the regular simplex of N tokens
of their REPULSIVE DISCRETE map (V = -I, no self-attention, scores beta sqrt(d) u_i.u_j with d = N, update
u -> normalise((1-gamma) u - gamma h), h_i = sum_{j != i} A_ij u_j), the multipliers
   centroid  (1-2 gamma)/a                                   a = 1 - gamma + gamma/k,  k = N-1,  tau = beta sqrt(N)
   dipolar   1 - gamma N (N-2)/(a k^2) - gamma tau N^2/(a k^3)
   shape     1 - 2 gamma tau N/(a k^2).
Our table (sec. 7.2), for the ATTRACTIVE FLOW with k clusters and cross weight w, has the rates
   out of span  k w;   first family  k w [(k-2)/(k-1) + beta k/(k-1)^2];   second family  2 beta k w/(k-1).
Common limit: gamma -> 0 (a step becomes a flow of rate gamma), one token per corner (k_ours = N), no self-attention
(w = 1/(N-1)), V = -I (rates change sign), beta_ours = tau. Then (multiplier - 1)/gamma should tend to MINUS our rates.
Part A: their three formulas against the numerical Jacobian of their map (N = 5, 6; gamma = 0.1, 0.3; beta = 0.5, 1.5).
Part B: (their multiplier - 1)/gamma at gamma = 1e-6 against minus our rates, N = 4..8, tau = 0.7, 2.5."""
import numpy as np, json, itertools
def simplex(N):
    E=np.eye(N)-1.0/N; U=E/np.linalg.norm(E,axis=1)[:,None]; return U      # N unit vectors in R^N, pairwise -1/(N-1)
def step(U,beta,gam):
    N=U.shape[0]; S=beta*np.sqrt(N)*(U@U.T); np.fill_diagonal(S,-np.inf); A=np.exp(S-S.max(1,keepdims=True)); A/=A.sum(1,keepdims=True)
    Y=(1-gam)*U-gam*(A@U); return Y/np.linalg.norm(Y,axis=1)[:,None]
def jac_eigs(N,beta,gam,h=1e-6):
    U=simplex(N); n=N*N; J=np.zeros((n,n)); F0=step(U,beta,gam)
    P=[np.eye(N)-np.outer(u,u) for u in U]
    for a in range(n):
        d=np.zeros(n); d[a]=1; D=d.reshape(N,N); D=np.array([P[i]@D[i] for i in range(N)])
        Up=U+h*D; Up/=np.linalg.norm(Up,axis=1)[:,None]; Um=U-h*D; Um/=np.linalg.norm(Um,axis=1)[:,None]
        J[:,a]=((step(Up,beta,gam)-step(Um,beta,gam))/(2*h)).reshape(-1)
    return np.sort(np.linalg.eigvals(J).real)
def theirs(N,beta,gam):
    k=N-1; a=1-gam+gam/k; tau=beta*np.sqrt(N)
    return dict(centroid=(1-2*gam)/a, dipolar=1-gam*N*(N-2)/(a*k*k)-gam*tau*N*N/(a*k**3), shape=1-2*gam*tau*N/(a*k*k))
def ours(k,beta):
    w=1.0/(k-1); return dict(centroid=k*w, dipolar=k*w*((k-2)/(k-1)+beta*k/(k-1)**2), shape=2*beta*k*w/(k-1))
out={'A':[],'B':[]}
for N,gam,beta in itertools.product((5,6),(0.1,0.3),(0.5,1.5)):
    ev=jac_eigs(N,beta,gam); t=theirs(N,beta,gam)
    miss={m:float(np.min(np.abs(ev-v))) for m,v in t.items()}
    mult={m:int(np.sum(np.abs(ev-v)<1e-5)) for m,v in t.items()}
    out['A'].append(dict(N=N,gamma=gam,beta=beta,nearest_eigenvalue_distance=miss,multiplicity_found=mult,multiplicity_stated=dict(centroid=1,dipolar=N-1,shape=N*(N-3)//2)))
g=1e-6
for N in range(4,9):
    for tau in (0.7,2.5):
        t=theirs(N,tau/np.sqrt(N),g); o=ours(N,tau)
        out['B'].append(dict(N=N,tau=tau,**{m:dict(their_rate=(t[m]-1)/g,minus_ours=-o[m],rel_diff=abs((t[m]-1)/g+o[m])/o[m]) for m in t}))
out['A_max_distance']=max(max(r['nearest_eigenvalue_distance'].values()) for r in out['A'])
out['A_multiplicities_agree']=all(r['multiplicity_found'][m]>=r['multiplicity_stated'][m] for r in out['A'] for m in ('dipolar','shape'))
out['B_max_rel_diff']=max(r[m]['rel_diff'] for r in out['B'] for m in ('centroid','dipolar','shape'))
print(out['A_max_distance'],out['A_multiplicities_agree'],out['B_max_rel_diff']); print(out['A'][0])
json.dump(out,open('round25_simplex_vs_repulsive_map.json','w'),indent=1)

"""Round 13b (25 Dec 2026). Written after seeing round 13: 4 of 20 runs at (d=8, beta=4) and 5 of 20 at (d=16, beta=4)
were UNSETTLED at t = 1e7 under the registered rule (every token within chord 0.05 of a pinned position).
Question: are they at rest, in a state whose clusters sit further than 0.05 from their labels? (For labels at an angle
the resting point is displaced from the label, section "saddle-node".) Same seeds; integrate to t = 1e5; report the
largest speed of any token at the end, the chord of each token to its nearest pinned position, and the number of
labels that hold tokens when a token is assigned to its nearest label within chord 0.6. No rule; a description."""
import numpy as np, json
from scipy.integrate import solve_ivp
N=24; out={}
for d,beta in ((8,4.0),(16,4.0)):
    P=np.zeros((3,d))
    for k in range(3): P[k,0]=np.cos(2*np.pi*k/3); P[k,1]=np.sin(2*np.pi*k/3)
    unit=lambda X: X/np.linalg.norm(X,axis=1,keepdims=True)
    def Ftok(X):
        A=np.vstack([X,P]); S=beta*X@A.T; W=np.exp(S-S.max(1,keepdims=True)); W/=W.sum(1,keepdims=True); M=W@A
        return M-(M*X).sum(1,keepdims=True)*X
    rows=[]
    for seed in range(20):
        X0=unit(np.random.default_rng(2000+seed).standard_normal((N,d)))
        so=solve_ivp(lambda t,y:Ftok(unit(y.reshape(-1,d))).ravel(),[0,1e5],X0.ravel(),rtol=1e-9,atol=1e-11,method='LSODA'); X=unit(so.y[:,-1].reshape(-1,d))
        D=np.linalg.norm(X[:,None]-P[None],axis=2); near=D.argmin(1); dist=D.min(1); k=[int(((near==j)&(dist<0.6)).sum()) for j in range(3)]
        rows.append(dict(seed=seed,max_speed=float(np.linalg.norm(Ftok(X),axis=1).max()),max_chord_to_nearest=float(dist.max()),labels_holding=int(sum(1 for x in k if x>0)),assigned=int(sum(k)),split=sorted(k,reverse=True)))
    out[f'{d}_{beta}']=rows
    far=[r for r in rows if r['max_chord_to_nearest']>0.05]
    print(d,beta,'runs with a token beyond 0.05:',len(far),[(r['seed'],round(r['max_chord_to_nearest'],3),'%.1e'%r['max_speed'],r['labels_holding'],r['split']) for r in far])
    print('   labels holding (nearest-label rule), all 20:',np.bincount([r['labels_holding'] for r in rows],minlength=4).tolist())
json.dump(out,open('round13b_unsettled.json','w'),indent=1)

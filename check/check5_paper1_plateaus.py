"""Seed check 5 on paper 1's own plateaus (cluster-lifetime chat, 18 Dec 2026), after the paper-1 chat's note
of 18 Dec: the saved file holds no token state, so the run is repeated from paper 1's code and the states are kept.
THIS HEADER IS COMMITTED BEFORE THE FIRST RUN.
Usage: python3 -I check5_paper1_plateaus.py <path to the rate-vs-class repository>
Code path: field, n_clusters, tangent_basis are loaded from the repository's code/toy_v2.py exactly as
code/toy_v2_plateau_eig.py loads them; integrate_keep, plateaus, tangent_jac_I, cluster_labels are copied from that
script unchanged; parameters unchanged (seed 31, N = 6, n = 32, d = 3, g = 1, beta in {6, 9}, Euler dt = 0.01, T = 400).

C5a  REPRODUCTION. The rerun gives the 30 plateaus of outputs/toy_v2_plateau_eig_output.json: same beta, run, k,
     t_start, t_end, censored for every row, and lambda_max equal within 1e-6 relative. Pass: all 30.
C5b  DRIFT FORM (check 5' of this note, now on paper 1's plateaus). For every completed plateau: duration against the
     smallest pair-alone time of eq. (6) of the note (exact integral to chord 0.05) from the cluster centres and
     sizes at t_start. Expectation: ratio within [1/2, 2] for >= 80 % of completed plateaus, median within [0.7, 1.5].
     Durations are in whole time units (the script records once per unit), so short plateaus carry up to ~1 unit error.
C5c  EIGENVALUE FORM (the seed's check 5, in the form the paper-1 chat proposes). The plateau ends when two clusters
     merge. For that pair: phi_0 = pi - (angle between their centres at t_start), phi_exit = pi - 2 asin(0.025)
     (the angle at which the two are counted as one). Prediction under test: lambda_max * duration =
     ln(phi_exit/phi_0) + O(1), lambda_max the largest eigenvalue at the plateau midpoint (paper 1's Table B4).
     Residual R = lambda_max*duration - ln(phi_exit/phi_0). Pass: |R| <= 1 for >= 80 % of completed plateaus.
     STATED BEFORE THE RUN: I expect C5c to FAIL and C5b to pass, because a plateau is not a state at rest: the pair
     drifts, it does not grow exponentially from a tilt, except near 180 degrees.
Verification of mathematics against simulation of the same equation; not a measurement."""
import numpy as np, json, sys, pathlib
from numpy.linalg import eigvals, norm
from scipy.integrate import quad
repo=pathlib.Path(sys.argv[1]); exec(open(repo/"code"/"toy_v2.py").read().split("report = {}")[0])
seed, N, n, d, g, T, dt = 31, 6, 32, 3, 1.0, 400.0, 0.01
rng = np.random.default_rng(seed)
def tangent_jac_I(x, beta, eps=1e-6):
    B = tangent_basis(x); f0 = field(x, beta, g, "I").ravel(); nd = n * d
    J = np.empty((nd, nd))
    for k in range(nd):
        dx = np.zeros(nd); dx[k] = eps
        J[:, k] = (field((x.ravel() + dx).reshape(n, d), beta, g, "I").ravel() - f0) / eps
    return B.T @ J @ B
def cluster_labels(x, tol=0.05):
    y = x / norm(x, axis=1, keepdims=True); lab = -np.ones(len(y), int); c = 0
    for i in range(len(y)):
        if lab[i] >= 0: continue
        stack = [i]; lab[i] = c
        while stack:
            k = stack.pop(); nb = np.where((norm(y - y[k], axis=1) < tol) & (lab < 0))[0]
            lab[nb] = c; stack.extend(nb.tolist())
        c += 1
    return lab
def integrate_keep(x0, beta):
    x = x0.copy(); states, ncl = [], []
    every = int(1.0 / dt)
    for k in range(int(T / dt)):
        x = x + dt * field(x, beta, g, "I"); x = x / norm(x, axis=1, keepdims=True)
        if (k + 1) % every == 0:
            states.append(x.copy()); ncl.append(n_clusters(x))
    return states, np.array(ncl)
def plateaus(ncl, min_len=5):
    out, i = [], 0
    while i < len(ncl):
        j = i
        while j + 1 < len(ncl) and ncl[j + 1] == ncl[i]: j += 1
        if ncl[i] >= 2 and (j - i + 1) >= min_len:
            out.append((i + 1, j + 1, int(ncl[i]), j + 1 >= len(ncl)))
        i = j + 1
    return out
# ---- additions of this check
th_end=2*np.arcsin(0.025)
def pair_time(n1,n2,th0,beta):
    if th0<=th_end: return 0.0
    def rate(t):
        e=np.exp(-beta*(1-np.cos(t))); return g*np.sin(t)*(n2*e/(n1+n2*e)+n1*e/(n2+n1*e))
    return quad(lambda t:1/rate(t),th_end,min(th0,np.pi-1e-9),limit=400)[0]
rows=[]
for beta in [6.0, 9.0]:
    for r in range(N):
        x0 = rng.standard_normal((n, d)); x0 /= norm(x0, axis=1, keepdims=True)
        states, ncl = integrate_keep(x0, beta)
        for (ts, te, k, cens) in plateaus(ncl):
            mid = states[(ts + te) // 2 - 1]; lam = float(eigvals(tangent_jac_I(mid, beta)).real.max()); dur = te - ts + 1
            row=dict(beta=beta,run=r,k_clusters=k,t_start=ts,t_end=te,duration=dur,censored=bool(cens),lambda_max=lam)
            X=states[ts-1]; L=cluster_labels(X); ids=sorted(set(L)); C=np.array([X[L==c].mean(0) for c in ids]); C/=norm(C,axis=1,keepdims=True)
            sz=np.array([(L==c).sum() for c in ids],float); ang=lambda a,b: float(np.arccos(np.clip(C[a]@C[b],-1,1)))
            pt={(a,b):pair_time(sz[a],sz[b],ang(a,b),beta) for a in range(len(ids)) for b in range(a+1,len(ids))}
            best=min(pt,key=pt.get); row.update(pred_drift=float(pt[best]),pred_pair=list(map(int,best)),sizes=sz.astype(int).tolist(),
                angles_deg=[float(np.degrees(ang(a,b))) for (a,b) in pt])
            if not cens:
                L1=cluster_labels(states[te]); merged=[(a,b) for (a,b) in pt if len(set(L1[L==ids[a]])|set(L1[L==ids[b]]))==1]
                if merged:
                    mp=min(merged,key=lambda ab:ang(*ab)); phi0=np.pi-ang(*mp); phie=np.pi-th_end
                    row.update(merged_pair=list(map(int,mp)),same_pair=bool(tuple(mp)==tuple(best)),angle_merged_deg=float(np.degrees(ang(*mp))),
                        ratio_drift=float(dur/pt[best]) if pt[best]>0 else None,phi0=float(phi0),ln_phi_ratio=float(np.log(phie/phi0)),
                        lam_x_dur=float(lam*dur),residual_eig=float(lam*dur-np.log(phie/phi0)))
            rows.append(row)
saved=json.load(open(repo/"outputs"/"toy_v2_plateau_eig_output.json"))["plateaus"]
same=len(saved)==len(rows) and all(all(a[k]==b[k] for k in ("beta","run","k_clusters","t_start","t_end","censored")) and abs(a["lambda_max"]-b["lambda_max"])<=1e-6*abs(b["lambda_max"]) for a,b in zip(rows,saved))
comp=[r for r in rows if "ratio_drift" in r and r["ratio_drift"]]
R=np.array([r["ratio_drift"] for r in comp]); E=np.array([r["residual_eig"] for r in comp])
out=dict(rows=rows,C5a=dict(n_rerun=len(rows),n_saved=len(saved),passed=bool(same)),
 C5b=dict(completed=len(comp),frac_inside=float(((R>=.5)&(R<=2)).mean()),median=float(np.median(R)),min=float(R.min()),max=float(R.max()),
          same_pair_frac=float(np.mean([r["same_pair"] for r in comp]))),
 C5c=dict(completed=len(comp),frac_abs_resid_le_1=float((np.abs(E)<=1).mean()),resid_min=float(E.min()),resid_max=float(E.max()),resid_median=float(np.median(E))))
out["C5b"]["met"]=bool(out["C5b"]["frac_inside"]>=0.8 and 0.7<=out["C5b"]["median"]<=1.5); out["C5c"]["met"]=bool(out["C5c"]["frac_abs_resid_le_1"]>=0.8)
json.dump(out,open(pathlib.Path(__file__).resolve().parent/"check5_paper1_plateaus.json","w"),indent=1)
for k in ("C5a","C5b","C5c"): print(k,out[k])
for r in comp: print(r["beta"],r["run"],"k",r["k_clusters"],"dur",r["duration"],"pred",round(r["pred_drift"],1),"ratio",round(r["ratio_drift"],2),"angle",round(r["angle_merged_deg"]),"lam*dur",round(r["lam_x_dur"],2),"ln",round(r["ln_phi_ratio"],2),"R",round(r["residual_eig"],2))

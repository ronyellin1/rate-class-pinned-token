"""Round 12b (25 Dec 2026). COMMITTED BEFORE the results of Y1 and Y3 of round 12 were looked at (Y1 was running, its
log unread; Y3 not started). After Y2 and Y4 of round 12 came out 43 % and 45 % above the race estimate, and at
Ron's suggestion that the dependence is a power law: a PURELY EMPIRICAL fit, no derivation claimed.
  ln beta* = ln K + p ln d + q ln N + s ln m,  least squares on the nine half-points measured so far:
  (d,N,m,beta*): (3,24,1,2.9) (8,24,1,4.83) (16,24,1,6.0) (32,24,1,7.9) (64,24,1,10.7) (64,24,4,3.825)
                 (16,12,1,5.333) (3,48,1,3.3) (3,24,2,1.95)
Registered: the fitted law predicts the two half-points not yet seen, Y1 (64,24,2) and Y3 (64,12,1), within 15 %.
The exponents and the two predictions are printed by this script and stored before Y1 and Y3 are read."""
import numpy as np, json
D=np.array([(3,24,1,2.9),(8,24,1,4.83),(16,24,1,6.0),(32,24,1,7.9),(64,24,1,10.7),(64,24,4,3.825),(16,12,1,5.333),(3,48,1,3.3),(3,24,2,1.95)],float)
A=np.c_[np.ones(len(D)),np.log(D[:,:3])]; c,res,rk,sv=np.linalg.lstsq(A,np.log(D[:,3]),rcond=None)
fit=np.exp(A@c); law=lambda d,N,m: float(np.exp(c[0])*d**c[1]*N**c[2]*m**c[3])
out=dict(K=float(np.exp(c[0])),p_d=float(c[1]),q_N=float(c[2]),s_m=float(c[3]),max_rel_residual=float(np.abs(fit/D[:,3]-1).max()),pred_Y1=law(64,24,2),pred_Y3=law(64,12,1))
json.dump(out,open('round12b_powerlaw.json','w'),indent=1); print(out)

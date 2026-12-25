"""Round 23 (25 Dec 2026). A CORRECTION, NOT A REGISTERED TEST. Found by the cold reader of draft 39 and confirmed here.
The power law of the paper, beta* = 1.2563 d^0.40316 N^0.14058 m^-0.71274 (round 12b, registered), was fitted to nine
half-points of which two were entered wrongly: 2.9 for (d,N,m) = (3,24,1) and 7.9 for (32,24,1). Linear interpolation of
the stored counts (round4_growth.json B2; round8_limits.json; round9_dimension.json and round9b_longer.json) gives 2.70
and 7.73. This script recomputes the half-points from the counts, refits, and states what changes. It also stores three
numbers of the text that had no result file: the simpler fits, and the 23 of 30 plateaus of check 5.
"""
import numpy as np, json
bc=lambda N,m:0.5*np.log(1+N/m)
def half(ks,counts,N,m):
    for i in range(len(ks)-1):
        if counts[i]<10<=counts[i+1]: return float((ks[i]+(10-counts[i])/(counts[i+1]-counts[i])*(ks[i+1]-ks[i]))*bc(N,m))
counts={(3,24,1):([0.8,1.2,2,3,5],[0,4,14,18,20]),(8,24,1):([1.2,2,3,5],[0,3,10,20]),(32,24,1):([1.2,2,3,5,8],[0,0,1,11,17]),
        (64,24,1):([1.2,2,3,5,8],[0,0,0,4,15]),(3,48,1):([0.8,1.2,2,3,5],[0,5,13,18,20]),(3,24,2):([0.8,1.2,2,3,5],[0,6,16,19,20])}
hp={k:half(*v,k[1],k[2]) for k,v in counts.items()}
registered=[(3,24,1,2.9),(8,24,1,4.83),(16,24,1,6.0),(32,24,1,7.9),(64,24,1,10.7),(64,24,4,3.825),(16,12,1,5.333),(3,48,1,3.3),(3,24,2,1.95)]
corrected=[(d,N,m,hp.get((d,N,m),b)) for d,N,m,b in registered]
def fit(D,cols):
    D=np.array(D,float); X={'1':np.ones(len(D)),'d':np.log(D[:,0]),'N':np.log(D[:,1]),'m':np.log(D[:,2]),'N/m':np.log(D[:,1]/D[:,2])}; A=np.c_[tuple(X[c] for c in cols)]
    c=np.linalg.lstsq(A,np.log(D[:,3]),rcond=None)[0]; return c,float(np.abs(np.exp(A@c)/D[:,3]-1).max())
law=lambda c,d,N,m:float(np.exp(c[0])*d**c[1]*N**c[2]*m**c[3])
co,ro=fit(registered,'1dNm'); cn,rn=fit(corrected,'1dNm')
D=np.array(corrected,float); A=np.c_[np.ones(9),np.log(D[:,1]),np.log(D[:,2])]; cc=np.linalg.lstsq(A,np.log(D[:,3])-0.5*np.log(D[:,0]),rcond=None)[0]
half_d=float(np.abs(np.exp(A@cc+0.5*np.log(D[:,0]))/D[:,3]-1).max()); c2,r2=fit(corrected,['1','d','N/m']); c3,r3=fit(corrected,['1','d','m'])
tests={'Y1 (64,24,2) found 6.8':(64,24,2,6.8,1.0),'Y3 (64,12,1) found 9.0':(64,12,1,9.0,1.0),'T2 d=8 found 4.25':(8,24,1,4.25,1.0),'T2 d=16 found 5.43':(16,24,1,5.43,1.0),'T2 d=32 found 7.17':(32,24,1,7.17,1.0),
       'r14 A':(32,24,1,12.0,1.4),'r14 B':(64,24,2,8.5,1.4),'r14 C':(64,24,4,4.5,1.4),'r14 D':(16,24,2,5.55,1.4),'r14 E':(16,12,1,6.0,1.4)}
out=dict(half_points_from_counts={str(k):v for k,v in hp.items()},registered_inputs=registered,corrected_inputs=corrected,
 registered_fit=dict(K=float(np.exp(co[0])),d=float(co[1]),N=float(co[2]),m=float(co[3]),max_residual_on_its_inputs=ro,max_residual_on_corrected_points=float(max(abs(law(co,*p[:3])/p[3]-1) for p in corrected))),
 corrected_fit=dict(K=float(np.exp(cn[0])),d=float(cn[1]),N=float(cn[2]),m=float(cn[3]),max_residual=rn),
 max_difference_of_the_two_laws=float(max(abs(law(cn,*t[:3])/law(co,*t[:3])-1) for t in list(tests.values())+[p[:3]+(0,0) for p in corrected])),
 tests={k:dict(dev_registered_law=float(f/(fac*law(co,d,N,m))-1),dev_corrected_law=float(f/(fac*law(cn,d,N,m))-1)) for k,(d,N,m,f,fac) in tests.items()},
 simpler_forms_on_corrected_nine=dict(d_exponent_half_max_res=half_d,N_over_m_only_max_res=r2,no_N=dict(K=float(np.exp(c3[0])),d=float(c3[1]),m=float(c3[2]),max_res=r3)))
# the 23 of 30 plateaus (check 5a)
import pathlib,sys
try:
    rows=json.load(open('check5_paper1_plateaus.json'))['rows']; saved=json.load(open(pathlib.Path(sys.argv[1])/'outputs'/'toy_v2_plateau_eig_output.json'))['plateaus']
    structure=sum(all(a[k]==b[k] for k in ('beta','run','k_clusters','t_start','t_end','censored')) for a,b in zip(rows,saved))
    close=[abs(a['lambda_max']-b['lambda_max'])<=1e-6*abs(b['lambda_max']) for a,b in zip(rows,saved)]
    out['check5a']=dict(structure_equal=int(structure),lambda_within_1e6=int(sum(close)),lambda_max_of_the_others=[b['lambda_max'] for a,b,c in zip(rows,saved,close) if not c])
except Exception as e: out['check5a']=dict(error=str(e))
# The two estimates of rounds 11 and 12 used the same two wrongly entered half-points; their one constant refitted.
import math as _m
def _est(vals):
    six=[(3,24,1,vals[0]),(8,24,1,vals[1]),(32,24,1,vals[2]),(64,24,1,vals[3]),(3,48,1,vals[4]),(3,24,2,vals[5])]
    kap=sum(b/(_m.sqrt(d)*_m.log(N/m)) for d,N,m,b in six)/6
    e1={'kappa':kap,'(16,24,1) found 6.0':kap*4*_m.log(24),'(64,24,4) found 3.825':kap*8*_m.log(6)}
    lc=sum((2*b-1)*_m.log(24)/23-_m.log(d) for d,b in ((16,6.0),(32,vals[2]),(64,vals[3])))/3
    pr=lambda d,N,m:(1+(N-1)*(lc+_m.log(d))/_m.log(N))/(2*m)
    e2={'ln_c2':lc,'Y1 found 6.8':pr(64,24,2),'Y2 found 3.825':pr(64,24,4),'Y3 found 9.0':pr(64,12,1),'Y4 found 5.333':pr(16,12,1)}
    return dict(first_estimate=e1,second_estimate=e2)
_h=out['half_points_from_counts']
out['estimates_rounds_11_12']=dict(as_registered=_est([2.9,4.83,7.9,10.7,3.3,1.95]),
  corrected=_est([_h['(3, 24, 1)'],_h['(8, 24, 1)'],_h['(32, 24, 1)'],_h['(64, 24, 1)'],_h['(3, 48, 1)'],_h['(3, 24, 2)']]),
  pass_band='20 % in both rounds')
print('estimates',out['estimates_rounds_11_12'])
json.dump(out,open('round23_powerfit_correction.json','w'),indent=1)
for k,v in out.items():
    if k not in('registered_inputs','corrected_inputs'): print(k,v)

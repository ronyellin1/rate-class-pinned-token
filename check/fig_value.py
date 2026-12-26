"""Fig. value map: the smallest value strength v at which the label-keeping state is stable, against the sharpness,
for labels along the direction of strength v (eq. v) and 1, 5 and 10 degrees off it. Drawn from fig_mask_value.json
(computed by fig_mask_value.py with the functions of round 17). Usage: python3 fig_value.py out.png"""
import numpy as np, json, sys, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
d=json.load(open('fig_mask_value.json')); bs=np.array(d['beta']); n,m=4,1
plt.rcParams.update({'font.size':9}); fig,ax=plt.subplots(figsize=(4.4,3.0),dpi=300)
ax.plot(bs,n/((n+m)*np.tanh(bs)),color='k',lw=1.2,label='aligned')
for deg,c in ((1,'C0'),(5,'C1'),(10,'C3')): ax.plot(bs,d['v_needed'][str(deg)],color=c,lw=1.8,label=r'$%d^\circ$ off'%deg)
ax.axhline(n/(n+m),color='0.6',lw=0.8,ls=':'); ax.text(6.9,0.803,r'$n/(n+m)$',ha='right',va='bottom',fontsize=8,color='0.4')
ax.set_xlabel(r'sharpness $\beta$'); ax.set_ylabel(r'smallest value strength $v$'); ax.set_ylim(0.79,0.97); ax.legend(fontsize=7.5,frameon=False); fig.tight_layout(); fig.savefig(sys.argv[1])

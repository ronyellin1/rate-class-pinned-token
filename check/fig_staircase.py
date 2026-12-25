"""Fig. staircase, drawn from stored data: staircase_pins_seeds.json (cluster counts of the 24 free tokens against depth,
five seeds; A no pinned tokens beta 6, B three pinned tokens beta 6, C three pinned tokens beta 1.5).
Usage: python3 fig_staircase.py out.png [out2.png]"""
import numpy as np, json, sys, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
S=json.load(open('staircase_pins_seeds.json')); t=np.array(S['times'])
plt.rcParams.update({'font.size':10}); fig,ax=plt.subplots(1,3,figsize=(9.0,2.7),dpi=200,sharey=True)
for a,key,title in zip(ax,'ABC',(r'no pinned tokens, $\beta=6$',r'three pinned tokens, $\beta=6$ (above threshold)',r'three pinned tokens, $\beta=1.5$ (below)')):
    for r in S[key]: a.step(t[1:],r['counts'][1:],where='post',lw=1.2,alpha=0.85,label=f"seed {r['seed']}")
    a.set_xscale('log'); a.set_yscale('log'); a.set_yticks([1,2,3,5,10,24]); a.set_yticklabels(['1','2','3','5','10','24']); a.minorticks_off(); a.set_title(title,fontsize=8.5); a.set_xlabel('t (depth)'); a.grid(alpha=0.3,which='both')
ax[0].set_ylabel('clusters of free tokens'); ax[0].legend(frameon=False,fontsize=7)
fig.tight_layout()
for f in sys.argv[1:]: fig.savefig(f)

"""Fig. mask-value (two panels). Descriptive curves computed with the functions of rounds 17 and 20; no rule registered.
(a) threshold against the angle, n = 4 free tokens and one pinned token per label: without the mask (round 4 curve),
    with the mask in two orders (token-by-token construction of round 20), and beta_1 of the first token.
(b) smallest value strength v at which the turned state is stable, against beta, n = 4, m = 1, labels at 0, 1, 5, 10
    degrees from the direction of strength v (round 17: the larger of the fold and of the other-mode limit)."""
import numpy as np, json, sys, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.optimize import brentq
ns20={}; exec(open('round20_mask_angle.py').read().split('out={}')[0],ns20)
ns17={}; exec(open('round17_value_general.py').read().split("out={'A'")[0],ns17)
src=open('round17_value_general.py').read(); i=src.index('def F(psi'); j=src.index('for (n,m) in ((4,1),(15,1)):'); exec(src[i:j],ns17)
cur=json.load(open('round4_growth.json'))['PART1']['curve']['4']
ths=np.linspace(0.45,np.pi-0.02,45); alt=[ns20['betaM']([0,1]*4,t)[0] for t in ths]; wor=[ns20['betaM']([1]*4+[0]*4,t)[0] for t in ths]
n,m=4,1; bs=np.unique(np.r_[np.linspace(1.2,1.6,5),np.linspace(1.6,2.8,25),np.linspace(2.8,7.0,15)]); curves={}
for deg in (1,5,10):
    a=np.radians(deg); need=[]
    for b in bs:
        try: vf=ns17['vfold'](a,b,n,m)
        except ValueError: vf=n/(n+m)+1e-6          # no fold inside (n/(n+m), 1) at this beta
        def other(v):
            sp,psi=ns17['spec_plane'](a,b,n,m,v)
            return 1.0 if sp is None else max(s['rate'] for s in sp if s['common_turn_share']<0.5)
        vs=np.linspace(vf*(1+1e-4),0.9995,40); oo=[other(v) for v in vs]; k=[q for q in range(39) if oo[q]>0>oo[q+1]]
        need.append(brentq(other,vs[k[-1]],vs[k[-1]+1],xtol=1e-9) if k else (vf if oo[0]<0 else np.nan))
    curves[deg]=need
json.dump(dict(theta=ths.tolist(),mask_alternating=alt,mask_one_label_first=wor,beta=bs.tolist(),v_needed={str(k):v for k,v in curves.items()}),open('fig_mask_value.json','w'),indent=1)
plt.rcParams.update({'font.size':9}); fig,ax=plt.subplots(1,2,figsize=(7.4,3.1),dpi=300)
ax[0].plot(cur['theta'],cur['beta_c'],color='C0',lw=2,label='no mask')
ax[0].plot(ths,wor,color='C3',lw=1.6,ls='--',label='mask, one label first')
ax[0].plot(ths,alt,color='C2',lw=1.6,ls='-.',label='mask, alternating')
ax[0].plot(ths,np.cos(ths/2)/np.sin(ths/2)**2,color='0.4',lw=1.2,ls=':',label=r'first token, $\beta_1$')
ax[0].set_yscale('log'); ax[0].set_xlim(0.45,np.pi); ax[0].set_ylim(0.05,80); ax[0].set_xticks([0.5,1,np.pi/2,2,2.5,np.pi]); ax[0].set_xticklabels(['0.5','1',r'$\pi/2$','2','2.5',r'$\pi$'])
ax[0].set_xlabel(r'angle between the labels $\theta$'); ax[0].set_ylabel(r'threshold in $\beta$'); ax[0].legend(fontsize=7.5,frameon=False); ax[0].set_title('(a)',loc='left',fontsize=9)
ax[1].plot(bs,n/((n+m)*np.tanh(bs)),color='k',lw=1.2,label=r'aligned')
for deg,c in ((1,'C0'),(5,'C1'),(10,'C3')): ax[1].plot(bs,curves[deg],color=c,lw=1.8,label=r'$%d^\circ$ off'%deg)
ax[1].set_xlabel(r'sharpness $\beta$'); ax[1].set_ylabel(r'smallest value strength $v$'); ax[1].set_ylim(0.79,0.97); ax[1].legend(fontsize=7.5,frameon=False); ax[1].set_title('(b)',loc='left',fontsize=9)
fig.tight_layout()
fig.savefig(sys.argv[1]); fig.savefig(sys.argv[2])
ref=np.exp(np.interp(ths,cur['theta'],np.log(cur['beta_c'])))
ax[0].cla(); ax[0].axhline(1,color='C0',lw=2,label='no mask')
ax[0].plot(ths,np.array(wor)/ref,color='C3',lw=1.6,ls='--',label='mask, one label first')
ax[0].plot(ths,np.array(alt)/ref,color='C2',lw=1.6,ls='-.',label='mask, alternating')
ax[0].plot(ths,np.cos(ths/2)/np.sin(ths/2)**2/ref,color='0.4',lw=1.2,ls=':',label=r'first token, $\beta_1$')
ax[0].set_xlim(0.45,np.pi); ax[0].set_ylim(0,1.5); ax[0].set_yticks([0,0.2,0.4,0.6,0.8,1.0]); ax[0].set_xticks([0.5,1,np.pi/2,2,2.5,np.pi]); ax[0].set_xticklabels(['0.5','1',r'$\pi/2$','2','2.5',r'$\pi$'])
ax[0].set_xlabel(r'angle between the labels $\theta$'); ax[0].set_ylabel('threshold / threshold without the mask'); ax[0].legend(fontsize=7.5,frameon=False,loc='upper center',ncol=2,columnspacing=1.0); ax[0].set_title('(a)',loc='left',fontsize=9)
fig.tight_layout(); fig.savefig(sys.argv[3])
print('alt',np.round(alt[::8],3),'wor',np.round(wor[::8],3)); print({k:np.round(v[::5],4).tolist() for k,v in curves.items()})

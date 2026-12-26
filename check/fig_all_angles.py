"""Fig. all-angles, three panels, drawn from stored data: round4_growth.json, PART1 (the curve beta_c(theta) for
n/m = 1, 4, 15; the constants C_c, C_1, K, beta_0; the rise near opposite labels) and fig_mask_value.json (the
thresholds under the causal mask, n = 4 and one pinned token per label, in two orders). Usage: python3 fig_all_angles.py out.png"""
import numpy as np, json, sys, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
P=json.load(open('round4_growth.json'))['PART1']; cur=P['curve']; M=json.load(open('fig_mask_value.json'))
ths=np.array(M['theta']); alt=np.array(M['mask_alternating']); wor=np.array(M['mask_one_label_first'])
plt.rcParams.update({'font.size':9.5}); fig,ax=plt.subplots(1,3,figsize=(11.4,3.5),dpi=220)
for r,c in (('1','0.55'),('4','C0'),('15','C3')):
    th=np.array(cur[r]['theta']); bc=np.array(cur[r]['beta_c']); ax[0].plot(th,bc,color=c,lw=2.4,label=f'$n/m={r}$'); ax[0].plot([np.pi],[cur[r]['beta_0']],'o',color=c,ms=6)
    if r in P:
        t=th[th<=1.9]; ax[0].plot(t,P[r]['C_c']/t**2+P[r]['C_1'],'k--',lw=1.1,dashes=(3,2))
        ch=np.linspace(1e-3,0.5,60); ax[0].plot(np.pi-ch,P[r]['beta_0']+P[r]['K']*ch**(2/3),'k:',lw=1.6)
ax[0].plot(ths,wor,color='C0',lw=1.2,ls='--',label='mask, one label first ($n=4$)'); ax[0].plot(ths,alt,color='C0',lw=1.2,ls='-.',label='mask, alternating ($n=4$)')
ax[0].set_yscale('log'); ax[0].set_xticks([0.5,1,np.pi/2,2,2.5,np.pi]); ax[0].set_xticklabels(['0.5','1',r'$\pi/2$','2','2.5',r'$\pi$'])
ax[0].set_xlabel(r'angle between the labels $\theta$'); ax[0].set_ylabel(r'threshold $\beta_c$'); ax[0].legend(frameon=False,fontsize=7.6); ax[0].set_title('(a)',loc='left',fontsize=9.5)
for r,c in (('4','C0'),('15','C3')):
    e=np.array(P[r]['eps']); ax[1].plot(e,P[r]['delta_beta'],'o',color=c,ms=5,label=f'$n/m={r}$'); ax[1].plot(e,P[r]['K']*e**(2/3),color=c,lw=1.2)
ax[1].set_xscale('log'); ax[1].set_yscale('log'); ax[1].set_xlabel(r'$\pi-\theta$'); ax[1].set_ylabel(r'$\beta_c(\theta)-\beta_c(\pi)$'); ax[1].legend(frameon=False,fontsize=8.5); ax[1].set_title('(b)',loc='left',fontsize=9.5)
c4=cur['4']; ref=np.exp(np.interp(ths,c4['theta'],np.log(c4['beta_c'])))
ax[2].axhline(1,color='C0',lw=2,label='no mask'); ax[2].plot(ths,wor/ref,color='C0',lw=1.4,ls='--',label='mask, one label first'); ax[2].plot(ths,alt/ref,color='C0',lw=1.4,ls='-.',label='mask, alternating')
ax[2].plot(ths,np.cos(ths/2)/np.sin(ths/2)**2/ref,color='0.4',lw=1.2,ls=':',label=r'first free token, $\beta_1$')
ax[2].set_xlim(0.45,np.pi); ax[2].set_ylim(0,1.5); ax[2].set_yticks([0,0.2,0.4,0.6,0.8,1.0]); ax[2].set_xticks([0.5,1,np.pi/2,2,2.5,np.pi]); ax[2].set_xticklabels(['0.5','1',r'$\pi/2$','2','2.5',r'$\pi$'])
ax[2].set_xlabel(r'angle between the labels $\theta$'); ax[2].set_ylabel('threshold / threshold without the mask'); ax[2].legend(fontsize=7.6,frameon=False,loc='upper center',ncol=2,columnspacing=1.0); ax[2].set_title('(c)',loc='left',fontsize=9.5)
fig.tight_layout()
for f in sys.argv[1:]: fig.savefig(f)
print('ratio one-label-first min/max',round(float((wor/ref).min()),3),round(float((wor/ref).max()),3),' alternating',round(float((alt/ref).min()),3),round(float((alt/ref).max()),3))

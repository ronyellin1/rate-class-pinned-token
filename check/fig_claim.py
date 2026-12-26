"""Fig. claim, three panels. (a) a drawing of the state: two opposite labels on the sphere, pinned and free tokens on
each, and the tilt whose growth rate is eq. (rate). (b) eq. (rate) at V = I. (c) eq. (bc) and eq. (three) against n/m,
with the two thresholds under the causal mask for one pinned token per pole (worst order (1/2)ln(n+1), alternating
order (1/2)ln 2; section thr). Nothing here is fitted. Usage: python3 fig_claim.py out.png"""
import numpy as np, sys, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.optimize import brentq
plt.rcParams.update({'font.size':9})
fig,ax=plt.subplots(1,3,figsize=(10.6,3.1),dpi=300,gridspec_kw={'width_ratios':[0.8,1,1]})
a=ax[0]; t=np.linspace(0,2*np.pi,300); a.plot(np.cos(t),np.sin(t),color='0.6',lw=1.2); a.plot([0,0],[-1,1],color='0.8',lw=0.8,ls=':')
ph=0.36
for base,sg in ((0.0,1),(np.pi,-1)):                     # top label, bottom label; angles measured from the top, clockwise
    a.plot([np.sin(base)],[np.cos(base)],'s',color='k',ms=8,zorder=5)
    c=base+sg*ph                                         # both clusters lean to the right: toward each other
    for d in (-0.075,-0.025,0.025,0.075): a.plot([np.sin(c+d)],[np.cos(c+d)],'o',mfc='w',mec='C0',mew=1.4,ms=6,zorder=4)
    arc=np.linspace(base+sg*0.06,base+sg*0.27,30); a.plot(0.8*np.sin(arc),0.8*np.cos(arc),color='C3',lw=1.2)
    a.annotate('',xy=(0.8*np.sin(arc[-1]),0.8*np.cos(arc[-1])),xytext=(0.8*np.sin(arc[-4]),0.8*np.cos(arc[-4])),arrowprops=dict(arrowstyle='->',color='C3',lw=1.2))
a.text(0.02,0.52,r'tilt $\varphi$',color='C3',fontsize=8.5)
a.text(-0.05,1.13,r'label: $m$ pinned tokens',ha='center',fontsize=8.5); a.text(-0.05,-1.22,r'label: $m$ pinned tokens',ha='center',fontsize=8.5)
a.text(0.52,0.98,r'$n$ free tokens',fontsize=8.5,color='C0'); a.text(0.52,-1.05,r'$n$ free tokens',fontsize=8.5,color='C0')
a.set_xlim(-1.3,1.75); a.set_ylim(-1.35,1.3); a.set_aspect('equal'); a.axis('off'); a.set_title('(a)',loc='left',fontsize=9)
b=np.linspace(0,3,400); n=4; a=ax[1]
a.axhspan(-0.4,0,color='0.84',lw=0); a.axhline(0,color='k',lw=0.8)
for m,c,l in ((0,'0.35','no pinned token'),(1,'C0','$m=1$'),(2,'C3','$m=2$'),(3,'C2','$m=3$')):
    a.plot(b,n/(n+m)-np.tanh(b),color=c,lw=2,label=l)
    if m: a.plot([0.5*np.log(1+2*n/m)],[0],'o',color=c,ms=6)
a.text(0.08,-0.3,'stable',ha='left',fontsize=8.5); a.text(2.95,0.9,'unstable',ha='right',fontsize=8.5)
a.set_xlim(0,3); a.set_ylim(-0.4,1.02); a.set_xlabel(r'sharpness $\beta$'); a.set_ylabel(r'growth rate of the fastest mode, $\lambda/g$'); a.legend(fontsize=8,frameon=False,loc='upper center'); a.set_title('(b)',loc='left',fontsize=9)
a=ax[2]; r=np.logspace(-0.5,2,200); bc=0.5*np.log(1+2*r); a.fill_between(r,bc,6,color='0.84',lw=0); a.plot(r,bc,'k',lw=2,label='two opposite labels')
f3=lambda rr:brentq(lambda q:np.exp(1.5*q)-(3*rr+2)*(0.5+0.75*q),1e-6,20)
b3=[f3(x) for x in r]; a.fill_between(r,b3,6,color='0.66',lw=0); a.plot(r,b3,'k--',lw=1.5,label=r'three labels at $120^\circ$')
rm=r[r>=1]; a.plot(rm,0.5*np.log(rm+1),color='C1',lw=1.4,ls=':',label=r'mask, worst order ($m=1$)'); a.plot(rm,0*rm+0.5*np.log(2),color='C1',lw=1.4,ls='-.',label=r'mask, alternating ($m=1$)')
for mm,cc in ((1,'C0'),(2,'C3'),(3,'C2')): a.plot([n/mm],[0.5*np.log(1+2*n/mm)],'o',color=cc,ms=6,mec='k',mew=0.6,zorder=5); a.plot([n/mm],[f3(n/mm)],'o',color=cc,ms=6,mec='k',mew=0.6,zorder=5)
a.legend(fontsize=7.3,frameon=False,loc='upper left'); a.text(90,1.05,'unstable',fontsize=8.5,ha='right')
a.set_xscale('log'); a.set_xlim(r[0],r[-1]); a.set_ylim(0,5.5); a.set_xlabel(r'free tokens per pinned token, $n/m$'); a.set_ylabel(r'threshold $\beta_c$'); a.set_title('(c)',loc='left',fontsize=9)
fig.tight_layout(); fig.savefig(sys.argv[1])

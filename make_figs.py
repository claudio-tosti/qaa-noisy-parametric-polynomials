import json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Liberation Serif','font.size':9,'axes.linewidth':0.6,'axes.edgecolor':'#555555',
    'xtick.color':'#333333','ytick.color':'#333333','axes.labelcolor':'#111111','xtick.major.width':0.6,'ytick.major.width':0.6,
    'legend.frameon':False,'savefig.dpi':300,'mathtext.fontset':'stix'})
BLUE,ORANGE,AQUA='#2a78d6','#eb6834','#1baf7a'; GRID='#e4e4e0'
V='./'
t9=json.load(open(V+'table9.json'))
lab={'M1':'{13}','M1b':'{22}','M1d':'{31}','M4s':'{8,…,11}','M2s':'{12,13}','M2g':'{5,22}','M3g':'{2,13,27}'}
Mof={'M1':1,'M1b':1,'M1d':1,'M4s':4,'M2s':2,'M2g':2,'M3g':3}
mk={1:'o',2:'s',3:'^',4:'D'}
# ---------------- Figure 2
fig,(a1,a2)=plt.subplots(1,2,figsize=(6.3,2.7),gridspec_kw=dict(width_ratios=[1,1.25],wspace=0.32))
for r in t9:
    name,cx=r[0],r[1]; M=Mof[name]
    a1.scatter(cx,r[5],marker=mk[M],s=34,facecolor=BLUE,edgecolor='white',linewidth=0.8,zorder=3)
    a1.scatter(cx,r[11],marker=mk[M],s=34,facecolor='white',edgecolor=ORANGE,linewidth=1.3,zorder=3)
for M in (1,2,3,4):
    a1.scatter([],[],marker=mk[M],s=30,facecolor='#888888',edgecolor='none',label=f'M = {M}')
a1.scatter([],[],marker='o',s=30,facecolor=BLUE,edgecolor='none',label=r'device A$_{\rm inc}$')
a1.scatter([],[],marker='o',s=30,facecolor='white',edgecolor=ORANGE,linewidth=1.3,label='device A')
a1.set_xlabel('CNOTs per iteration'); a1.set_ylabel(r'effective $p_{\rm dep}$')
a1.set_xlim(25,130); a1.set_ylim(0,0.4); a1.grid(color=GRID,linewidth=0.5); a1.set_axisbelow(True)
a1.annotate('M = 2, structured',(44,0.1438),xytext=(52,0.06),fontsize=7.5,color='#333333',arrowprops=dict(arrowstyle='-',color='#888888',lw=0.5))
a1.annotate('M = 2, generic',(90,0.2705),xytext=(64,0.33),fontsize=7.5,color='#333333',arrowprops=dict(arrowstyle='-',color='#888888',lw=0.5))
a1.legend(fontsize=7,loc='upper left',handletextpad=0.2,borderaxespad=0.2,labelspacing=0.25,ncol=1)
a1.set_title('(a)',loc='left',fontsize=9)
names=[r[0] for r in t9]; x=np.arange(len(names)); w=0.36
c0=[r[6] for r in t9]; c1=[r[12] for r in t9]
a2.bar(x-w/2-0.01,c0,w,color=BLUE,label=r'device A$_{\rm inc}$',edgecolor='white',linewidth=0.5)
a2.bar(x+w/2+0.01,c1,w,color=ORANGE,label='device A',edgecolor='white',linewidth=0.5,hatch='////')
a2.set_yscale('log'); a2.set_ylim(1,150); a2.set_xticks(x); a2.set_xticklabels([lab[n] for n in names],rotation=35,ha='right',fontsize=7.5)
a2.set_xlabel('target set'); a2.set_ylabel(r'$\chi^2_{\rm red}$ of the reduced model')
a2.axhline(1,color='#888888',lw=0.6,ls='--')
i31=names.index('M1d'); a2.annotate(r'$\delta$ = 0.23',(i31+w/2,c1[i31]),xytext=(i31+0.2,12),fontsize=7.5,ha='center',arrowprops=dict(arrowstyle='-',color='#888888',lw=0.5))
a2.grid(axis='y',color=GRID,linewidth=0.5); a2.set_axisbelow(True)
a2.legend(fontsize=7,loc='upper left'); a2.set_title('(b)',loc='left',fontsize=9)
for ax in (a1,a2):
    for s in ('top','right'): ax.spines[s].set_visible(False)
fig.savefig('fig2_gate_level_parameters.png',bbox_inches='tight')
# ---------------- Figure 3
res=json.load(open(V+'table10_results.json'))
cals=['M4s','M2s','M1b','M2g']; clab={'M1b':'{22}','M4s':'{8,…,11}','M2s':'{12,13}','M2g':'{5,22}'}
fig,axs=plt.subplots(1,4,figsize=(6.3,2.6),sharey=True,gridspec_kw=dict(wspace=0.08))
for ax,dev,ttl in zip(axs,['A_inc','A','B','C'],[r'A$_{\rm inc}$','A','B','C']):
    for i,c in enumerate(cals):
        v=res[f'{dev}|{c}->M1']
        ax.scatter(i-0.30,v['loss_id_pp'],marker='s',s=26,color='#7a7a7a',zorder=3,edgecolor='white',linewidth=0.6)
        ax.scatter(i-0.10,v['plain']['loss_pp'],marker='o',s=30,color=BLUE,zorder=4,edgecolor='white',linewidth=0.6)
        ax.scatter(i+0.10,v['scaled']['loss_pp'],marker='^',s=30,color=ORANGE,zorder=3,edgecolor='white',linewidth=0.6)
        ax.scatter(i+0.30,v['dep']['loss_pp'],marker='D',s=24,color=AQUA,zorder=3,edgecolor='white',linewidth=0.6)
    v0=res[f'{dev}|M1b->M1']
    ax.set_title(f'{ttl}   ($k_{{\\rm opt}}$ = {v0["ktrue"]}, ideal {v0["kid"]})',fontsize=8.5)
    ax.set_xticks(range(4)); ax.set_xticklabels([str(res[f"{dev}|{c}->M1"]["cx_cal"]) for c in cals],fontsize=8)
    ax.set_xlim(-0.6,3.6); ax.set_ylim(-0.4,6.6); ax.grid(axis='y',color=GRID,linewidth=0.5); ax.set_axisbelow(True)
    ax.axhline(0,color='#999999',lw=0.6)
    for s in ('top','right'): ax.spines[s].set_visible(False)
axs[0].set_ylabel('success probability lost (points)')
fig.text(0.5,-0.02,'CNOTs per iteration of the calibration instance (target instance {13}: 60 CNOTs)',ha='center',fontsize=8.5)
h=[plt.Line2D([],[],marker='s',ls='',color='#7a7a7a',label='ideal formula'),
   plt.Line2D([],[],marker='o',ls='',color=BLUE,label='estimator (Section 9.2)'),
   plt.Line2D([],[],marker='^',ls='',color=ORANGE,label='estimator, rescaled by CNOT ratio'),
   plt.Line2D([],[],marker='D',ls='',color=AQUA,label='depolarization-only fit')]
fig.legend(handles=h,loc='upper center',ncol=4,fontsize=7,bbox_to_anchor=(0.5,1.09),columnspacing=1.0,handletextpad=0.2)
fig.savefig('fig3_gate_level_prediction.png',bbox_inches='tight')
print('ok')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Arc
plt.rcParams.update({'font.family':'Liberation Serif','mathtext.fontset':'stix','font.size':11})
DARK='#5f5f5f'; LIGHT='#d0d0d0'; NOISE='#f1c6a3'; INK='#111111'

import numpy as np
def brace(ax,x,y0,y1,side='left',d=0.18,lw=1.4):
    ym=(y0+y1)/2; r=min(0.22,(y1-y0)/6); sg=-1 if side=='left' else 1
    t=np.linspace(0,np.pi/2,20)
    pts=[]
    # top end -> down
    pts+= [(x+sg*(d*(1-np.cos(a)) if False else 0),0) for a in []]
    X=[];Y=[]
    def arc(cx,cy,a0,a1):
        a=np.linspace(a0,a1,20); X.extend(cx+r*np.cos(a)); Y.extend(cy+r*np.sin(a))
    if side=='left':
        arc(x+r,y1-r,np.pi/2,np.pi); X.append(x); Y.append(ym+r); arc(x-r,ym+r,0,-np.pi/2)
        arc(x-r,ym-r,np.pi/2,0); X.append(x); Y.append(y0+r); arc(x+r,y0+r,np.pi,3*np.pi/2)
    else:
        arc(x-r,y1-r,np.pi/2,0); X.append(x); Y.append(ym+r); arc(x+r,ym+r,np.pi,3*np.pi/2)
        arc(x+r,ym-r,np.pi/2,np.pi); X.append(x); Y.append(y0+r); arc(x-r,y0+r,0,-np.pi/2)
    ax.plot(X,Y,color=INK,lw=lw,solid_capstyle='round')

def draw(noisy, fname):
    fig,ax=plt.subplots(figsize=(8.6,3.9)); ax.set_xlim(-2.9,15.6); ax.set_ylim(-1.15,6.15); ax.axis('off')
    rows=[5,4,2.6,1.6]; ya=0.6   # work qubits (row 2.6 = vertical dots), ancilla
    work=[5,4,1.6]
    # positions
    xH=0.9; s=[0.2,1.7]; 
    blocks=[]
    x=2.1
    def gate_block(x0):
        uf=(x0,x0+1.0); ua=(x0+1.35,x0+2.35)
        npb=(x0+2.7,x0+3.5) if noisy else None
        end=(npb[1] if noisy else ua[1])+0.25
        return uf,ua,npb,end
    b1=gate_block(2.15); xdots=b1[3]+0.65; b2=gate_block(xdots+0.9); xm=b2[3]+0.55
    ax.set_xlim(-2.9, xm+(4.6 if noisy else 2.0))
    # wires: solid inside blocks, dashed between G_1 and G_k
    for y in work+[ya]:
        xend=xm-0.3 if y!=ya else xm+1.1
        ax.plot([-0.2,b1[3]],[y,y],color=INK,lw=0.9,zorder=0)
        ax.plot([b1[3],b2[0][0]],[y,y],color=INK,lw=0.9,ls=(0,(3,2.5)),zorder=0)
        ax.plot([b2[0][0],xend],[y,y],color=INK,lw=0.9,zorder=0)
    ax.text(xdots,3.0,r'$\cdots$',ha='center',va='center',fontsize=13)
    # inputs
    for y,l in zip(work+[ya],[r'$|0\rangle$']*3+[r'$|1\rangle$']):
        ax.text(-0.35,y,l,ha='right',va='center',fontsize=12)
    for xx in (-0.6,xH): ax.text(xx,2.95,r'$\vdots$',ha='center',va='center',fontsize=13)
    ax.text(-1.75,3.3,r'$n$ qubits',ha='right',va='center',fontsize=11)
    brace(ax,-1.4,1.45,5.15,'left')
    for y in work+[ya]:
        ax.add_patch(Rectangle((xH-0.3,y-0.3),0.6,0.6,facecolor=DARK,edgecolor='none'))
        ax.text(xH,y,'H',color='white',ha='center',va='center',fontsize=11)
    ax.text(xH,5.85,'Initialize',ha='center',fontsize=10)
    def box(x0,x1,y0,y1,label,color=DARK,tc='white'):
        ax.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,facecolor=color,edgecolor=INK if color!=DARK else 'none',lw=0.6,zorder=2))
        ax.text((x0+x1)/2,(y0+y1)/2,label,color=tc,ha='center',va='center',fontsize=15,zorder=3)
    for b,G in ((b1,r'$\tilde G_1$' if noisy else r'$G_1$'),(b2,r'$\tilde G_k$' if noisy else r'$G_k$')):
        uf,ua,npb,end=b
        box(uf[0],uf[1],ya-0.4,5.4,r'$U_f^{(\varepsilon)}$' if noisy else r'$U_f$')
        box(ua[0],ua[1],ya-0.4,5.4,r'$U_a^{(\delta_D)}$' if noisy else r'$U_a$')
        if noisy: box(npb[0],npb[1],1.2,5.4,r'$\mathcal{N}_p$',color=NOISE,tc=INK)
        ax.add_patch(FancyBboxPatch((uf[0]-0.15,ya-0.55),end-0.1-uf[0]+0.15,5.4-ya+0.75,boxstyle='round,pad=0,rounding_size=0.25',
                                     fill=False,ls=(0,(4,3)),lw=0.8,edgecolor=INK,zorder=1))
        ax.text((uf[0]+end-0.1)/2,-0.25,G,ha='center',va='center',fontsize=12)
    ax.text(xdots,-0.25,r'$\cdots$',ha='center',va='center',fontsize=13)
    # measurement
    for y in work:
        ax.add_patch(Rectangle((xm-0.3,y-0.3),0.6,0.6,facecolor=LIGHT,edgecolor=INK,lw=0.6,zorder=2))
        ax.add_patch(Arc((xm,y-0.12),0.4,0.36,theta1=0,theta2=180,lw=0.8,zorder=3))
        ax.plot([xm,xm+0.17],[y-0.12,y+0.15],color=INK,lw=0.8,zorder=3)
        ax.plot([xm+0.3,xm+0.8],[y+0.05,y+0.05],color=INK,lw=0.8); ax.plot([xm+0.3,xm+0.8],[y-0.05,y-0.05],color=INK,lw=0.8)
    ax.text(xm,2.95,r'$\vdots$',ha='center',va='center',fontsize=13)
    brace(ax,xm+0.95,1.45,5.15,'right')
    ax.text(xm+1.25,3.3,r'$w$'+(r' with probability $P_k$' if noisy else ''),ha='left',va='center',fontsize=12)
    ax.text(xm+1.2,ya,r'$|-\rangle$',ha='left',va='center',fontsize=12)
    # slices
    uf,ua,npb,end=b1
    sl=[(0.2,r'$|\pi_0\rangle$'),(1.55,r'$|\pi_1\rangle$'),((uf[1]+ua[0])/2,r'$|\pi_2\rangle_1$'),
        ((ua[1]+npb[0])/2 if noisy else end-0.05,r'$|\pi_3\rangle_1$')]
    if noisy: sl.append((end-0.05,r'$\rho_1$'))
    sl.append((b2[3]-0.05,r'$\rho_k$' if noisy else r'$|\pi_3\rangle_k$'))
    for xs,l in sl:
        ax.plot([xs,xs],[-0.75,5.6],color='#8a8a8a',lw=0.6,ls=(0,(1,2)),zorder=0.5)
        ax.text(xs,-0.95,l,ha='center',va='center',fontsize=10.5)
    fig.savefig(fname,dpi=300,bbox_inches='tight',pad_inches=0.05)

draw(False,'fig1_grover_ideal.png'); draw(True,'fig1_qaa_noisy.png'); print('ok')

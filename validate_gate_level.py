"""Gate-level validation of Section 9.5 with the estimator of diagnose_noise.py.
Writes table9.json (data of Figure 2) and table10_results.json (data of Figure 3;
modes: 'plain' = estimator of Sect. 9.2, 'scaled' = rescaled by the CNOT ratio, 'dep' =
depolarization-only fit)."""
import numpy as np, json
from sim import run, Device
import diagnose_noise as O
from baseline_comparison import fit_dep
rng=np.random.default_rng(2026)
n=5; K=20; S=10**4; R=100
devs={
 'A_inc':Device(p1=2e-4,p2=2e-3,dcz=0.0,T1=150e-6,T2=100e-6,t1q=30e-9,t2q=70e-9),
 'A':Device(p1=2e-4,p2=2e-3,dcz=0.02,T1=150e-6,T2=100e-6,t1q=30e-9,t2q=70e-9),
 'A_ro':Device(p1=2e-4,p2=2e-3,dcz=0.02,T1=150e-6,T2=100e-6,t1q=30e-9,t2q=70e-9,ero=0.01),
 'B':Device(p1=5e-4,p2=5e-3,dcz=0.03,T1=100e-6,T2=60e-6,t1q=35e-9,t2q=200e-9),
 'C':Device(p1=1e-4,p2=5e-4,dcz=0.03,T1=300e-6,T2=200e-6,t1q=25e-9,t2q=60e-9),
}
inst={'M1':([13],False),'M1b':([22],False),'M1d':([31],False),'M2g':([5,22],False),'M2s':([12,13],True),'M4s':([8,9,10,11],True),'M3g':([2,13,27],False)}
def chi2(P,a,f):
    m=np.array(O.profile(a,len(P)-1,d=f['d'],pdeph=f['p_deph'],pdep=f['p_dep2']))
    var=np.clip(P*(1-P),1/S,None)/S
    return float(np.sum((m-P)**2/var)/(len(P)-3))
def fm(P):
    k=O.first_max(P); return k
def scale(f,rho):
    q=(1-2*f['p_deph'])**rho; r=(1-f['p_dep2'])**rho
    return dict(d=f['d']*rho,p_deph=(1-q)/2,p_dep2=1-r)
prof={}
for dn,dev in devs.items():
    for name,(T,st) in inst.items():
        P,c=run(n,T,60,dev,st); prof[(dn,name)]=(P,c[0],len(T)/2**n)
# Table 9: exact profiles
t9=[]
for name in ['M1','M1b','M1d','M4s','M2s','M2g','M3g']:
    row=[name]
    for dn in ['A_inc','A']:
        P,cx,a=prof[(dn,name)]; Pk=P[:K+1]
        f=O.refine(Pk,a,O.diagnose(Pk,a))
        row+= [cx,O.first_max(P),f['d'],f['p_deph'],f['p_dep2'],chi2(Pk,a,f)]
    t9.append(row)
    print('T9',name,'inc: d=%.3f pdeph=%.4f pdep=%.4f chi2=%.1f | A: d=%.3f pdeph=%.4f pdep=%.4f chi2=%.1f'%(row[3],row[4],row[5],row[6],row[9],row[10],row[11],row[12]),flush=True)
json.dump(t9,open('table9.json','w'))
# Table 10: prediction
out={}
for dn in devs:
    for cal in ['M1b','M4s','M2s','M2g']:
        Pc,cxc,ac=prof[(dn,cal)]
        fits=[]; fits_dep=[]
        for _ in range(R):
            Pm=rng.binomial(S,np.clip(Pc[:K+1],0,1))/S
            fits.append(O.refine(Pm,ac,O.diagnose(Pm,ac)))
            fits_dep.append(fit_dep(Pm,ac))      # depolarization-only fit on the same data
        for tg in ['M1','M3g']:
            Pt,cxt,at=prof[(dn,tg)]
            kt=O.first_max(Pt); kid=int(np.floor(np.pi/(4*np.arcsin(np.sqrt(at)))))
            res={}
            for mode in ['plain','scaled','dep']:
                ks=[]
                for f in (fits_dep if mode=='dep' else fits):
                    g=scale(f,cxt/cxc) if mode=='scaled' else f
                    ks.append(O.first_max(O.profile(at,80,d=g['d'],pdeph=g['p_deph'],pdep=g['p_dep2'])))
                loss=[Pt[kt]-Pt[k] if k is not None else Pt[kt] for k in ks]
                res[mode]=dict(correct=float(np.mean([k==kt for k in ks])),loss_pp=100*float(np.mean(loss)),
                               kmode=max(set(ks),key=lambda x:ks.count(x)) if ks else None, n_none=sum(k is None for k in ks))
            key=f'{dn}|{cal}->{tg}'
            out[key]=dict(cx_cal=cxc,cx_tgt=cxt,ktrue=kt,kid=kid,loss_id_pp=100*float(Pt[kt]-Pt[kid]),
                          est_mean=[float(np.mean([f[x] for f in fits])) for x in ('d','p_deph','p_dep2')],
                          chi2=float(np.median([chi2(rng.binomial(S,np.clip(Pc[:K+1],0,1))/S,ac,f) for f in fits[:5]])),**res)
            o=out[key]
            print(key,'CX %d->%d k true/id %d/%d'%(cxc,cxt,kt,kid),'est',np.round(o['est_mean'],4),
                  '| plain %.0f%% k=%s loss %.1f none %d'%(100*o['plain']['correct'],o['plain']['kmode'],o['plain']['loss_pp'],o['plain']['n_none']),
                  '| scaled %.0f%% k=%s loss %.1f'%(100*o['scaled']['correct'],o['scaled']['kmode'],o['scaled']['loss_pp']),
                  '| ideal loss %.1f'%o['loss_id_pp'],flush=True)
json.dump(out,open('table10_results.json','w'),indent=1)

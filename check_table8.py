import numpy as np
import diagnose_noise as O
rng=np.random.default_rng(7)
a=1/16;K=40;S=10**4;at=1/1024
cases=[dict(d=0.05),dict(d=0.15),dict(pdeph=0.005),dict(pdeph=0.02),dict(pdep=0.005),dict(pdep=0.02),dict(pdeph=0.01,pdep=0.01),dict(d=0.1,pdep=0.01),dict(d=0.1,pdeph=0.01),dict(d=0.1,pdeph=0.005,pdep=0.005)]
for kw in cases:
    Pt=np.array(O.profile(a,K,**kw)); kt=O.first_max(O.profile(at,400,**kw))
    E=[];ok=0;R=40
    for _ in range(R):
        Pm=rng.binomial(S,np.clip(Pt,0,1))/S
        f=O.refine(Pm,a,O.diagnose(Pm,a))
        E.append([f['d'],f['p_deph'],f['p_dep2']]); ok+=O.first_max(O.predict_profile_refined(at,f,400))==kt
    E=np.array(E); print(kw, ' '.join('%.4f±%.4f'%(m,s) for m,s in zip(E.mean(0),E.std(0))), kt, '%d%%'%(100*ok/R))

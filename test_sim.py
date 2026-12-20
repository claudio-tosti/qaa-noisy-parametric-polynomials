import numpy as np
from sim import *
# 1. MCZ correctness
def unitary(gates,n):
    U=np.eye(2**n,dtype=complex)
    for g in gates:
        s=DM(n)
    return None
def apply_gates_state(gates,n,psi):
    psi=psi.reshape([2]*n)
    for g in gates:
        if g[0]=='p':
            sl=[slice(None)]*n; sl[g[1]]=1; psi[tuple(sl)]*=np.exp(1j*g[2])
        elif g[0] in 'hx':
            U=H if g[0]=='h' else X
            psi=np.moveaxis(np.tensordot(U,psi,axes=([1],[g[1]])),0,g[1])
        else:
            U=cx_unitary(0.).reshape(2,2,2,2)
            psi=np.moveaxis(np.tensordot(U,psi,axes=([2,3],[g[1],g[2]])),[0,1],[g[1],g[2]])
    return psi.reshape(-1)
for n in [2,3,4,5]:
    g=mcz(list(range(n)))
    U=np.array([apply_gates_state(g,n,np.eye(2**n)[i].astype(complex)) for i in range(2**n)]).T
    D=np.diag(U); ph=D[0]
    ok=np.allclose(U/ph,np.diag([1]*(2**n-1)+[-1]))
    print('mcz',n,ok,count(g))
# 2. ideal profile
for n,T,st in [(4,[5],False),(5,[3,7],False),(5,[6,7],True),(5,[9],False)]:
    P,c=run(n,T,10,Device(),structured=st)
    a=len(T)/2**n; phi=np.arcsin(np.sqrt(a))
    print(n,T,st,c,np.max(np.abs(P-np.sin((2*np.arange(11)+1)*phi)**2)))

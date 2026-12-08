import sys, warnings; sys.path.insert(0, '.'); warnings.filterwarnings('ignore')
import numpy as np, cantera as ct
from src import cstr as C, nox, settings
from src.mech import make_gas
from multiprocessing import Pool
def f(job):
    warnings.filterwarnings('ignore')
    phi,tau=job
    s=C.solve_cstr(300.0,ct.one_atm,phi,tau,init_TPY=None,eps=settings.ADOPTED_EPS,H=settings.ADOPTED_H)
    g=ct.Solution('gri30.yaml'); n=g.species_names
    sp=[k for k in n if not g.species(k).composition.get('N',0) and k not in ('CO2','H2O','O2','AR')]
    lhv=np.array([nox._lhv(g,k) for k in sp]); idx=[n.index(k) for k in sp]
    gin=make_gas(300.0,ct.one_atm,phi); Lin=np.array(gin.Y)[n.index('CH4')]*nox._lhv(g,'CH4')
    g.TPY=s.T_ss,ct.one_atm,s.Y; g.equilibrate('TP'); Ye=np.array(g.Y)
    d=(s.Y[idx]-Ye[idx])*lhv/Lin
    top=sorted(zip(sp,d),key=lambda x:-abs(x[1]))[:6]
    return phi,tau,1-d.sum(),top
PHIS=[float(x) for x in sys.argv[1:]] or [1.2,1.3,1.4]
if __name__=="__main__":
    with Pool(12) as p:
        for phi,tau,e,top in p.map(f,[(a,b) for a in PHIS for b in (1e-3,1e-2,1e-1)]):
            print(f"phi {phi} tau {tau:.0e} eta*_all {100*e:.3f}%  ", ' '.join(f"{k}:{100*v:+.3f}" for k,v in top))

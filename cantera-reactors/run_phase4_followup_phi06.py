import sys,warnings; sys.path.insert(0,'.'); warnings.filterwarnings('ignore')
import cantera as ct, numpy as np
from src import cstr as C, settings
P=ct.one_atm
a=C.solve_cstr(300.0,P,0.6,1e-3,init_TPY=None,eps=settings.ADOPTED_EPS,H=settings.ADOPTED_H)
print('eqIC 1ms', a.status, round(a.T_ss,2), a.message.strip()[:120])
b=C.solve_cstr(300.0,P,0.6,1e-2,init_TPY=None,eps=settings.ADOPTED_EPS,H=settings.ADOPTED_H)
init=(b.T_ss,b.P_ss,b.Y)
for tau in (5e-3,2e-3,1e-3):
    s=C.solve_cstr(300.0,P,0.6,tau,init_TPY=init,eps=settings.ADOPTED_EPS,H=settings.ADOPTED_H)
    print('cont',tau,s.status,round(s.T_ss,2)); init=(s.T_ss,s.P_ss,s.Y)
g=ct.Solution('gri30.yaml'); 
from src.mech import make_gas
g=make_gas(300.0,P,0.6); g.equilibrate('HP'); print('T_ad',round(g.T,2))
from src import nox
gin=make_gas(300.0,P,0.6); gg=ct.Solution('gri30.yaml')
e=nox.efficiency(gg,s.Y,np.array(gin.Y),T_out=s.T_ss,P=P)
gg.TPY=s.T_ss,P,s.Y
print('lit 1ms: NO* ppm %.3g  eta* %.3f%%  X_CO %.3e' % (nox.ppm_15o2_dry(np.array(gg.X),gg.species_names,'NO'),100*e['eta_star_H2'],gg['CO'].X[0]))

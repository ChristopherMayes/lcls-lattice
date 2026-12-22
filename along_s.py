import os, numpy as np
from pytao import Tao
D=os.path.dirname(os.path.abspath(__file__))
tao = Tao(lattice_file="/tmp/lcls-main/bmad/models/cu_hxr/cu_hxr.lat.bmad", noplot=True)
def get(n, na, nb):
    tao.cmd("set global lattice_calc_on = F")
    tao.cmd(f"set ele lcavity::* n_rf_steps = {n}"); tao.cmd(f"set ele l0a n_rf_steps = {na}"); tao.cmd(f"set ele l0b n_rf_steps = {nb}")
    tao.cmd("set global lattice_calc_on = T")
    return {k: tao.lat_list("*", f"ele.{k}") for k in ["name","key","s","l","a.beta","a.alpha","b.beta","b.alpha","e_tot"]}
REF=(10000,400000,400000); ref=get(*REF)
names=list(ref["name"]); s=ref["s"]; ext={}
for i,(nm,k) in enumerate(zip(names,ref["key"])):
    if k=="Lcavity":
        b=nm.split("#")[0]; lo,hi=ext.get(b,(1e9,-1e9)); ext[b]=(min(lo,s[i]-ref["l"][i]),max(hi,s[i]))
inside=np.array([any(lo+1e-9<x<hi-1e-9 for lo,hi in ext.values()) for x in s]); out=~inside
def bmag(d):
    o=[]
    for p in "ab":
        b,a,b0,a0=d[p+".beta"],d[p+".alpha"],ref[p+".beta"],ref[p+".alpha"]
        o.append(0.5*(b*(1+a0*a0)/b0-2*a*a0+b0*(1+a*a)/b))
    return np.maximum(*o)-1
res={"s":s[out],"names":np.array(names)[out],"cav":np.array([(lo,hi) for lo,hi in ext.values()])}
for n in [1,5,10,100]: res[f"lcav_{n}"]=bmag(get(n,REF[1],REF[2]))[out]
for n in [10,50,100]: res[f"l0b_{n}"]=bmag(get(REF[0],REF[1],n))[out]
for n in [100,300,700]: res[f"l0a_{n}"]=bmag(get(REF[0],n,REF[2]))[out]
np.savez(f"{D}/along_s.npz", **res); print("done", out.sum())

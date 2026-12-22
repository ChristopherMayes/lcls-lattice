import os, sys, json, numpy as np
from pytao import Tao
D=os.path.dirname(os.path.abspath(__file__)); model=sys.argv[1]
tao = Tao(lattice_file=f"/tmp/lcls-main/bmad/models/{model}/{model}.lat.bmad", noplot=True)
def get(n, na, nb):
    tao.cmd("set global lattice_calc_on = F")
    tao.cmd(f"set ele lcavity::* n_rf_steps = {n}"); tao.cmd(f"set ele l0a n_rf_steps = {na}"); tao.cmd(f"set ele l0b n_rf_steps = {nb}")
    tao.cmd("set global lattice_calc_on = T")
    return {k: tao.lat_list("*", f"ele.{k}") for k in ["name","key","s","l","a.beta","a.alpha","b.beta","b.alpha","e_tot"]}
REF=(10000,400000,400000); ref=get(*REF)
names=list(ref["name"]); s=ref["s"]; N=len(s); ext={}
for i,(nm,k) in enumerate(zip(names,ref["key"])):
    if k=="Lcavity":
        b=nm.split("#")[0]; lo,hi=ext.get(b,(1e9,-1e9)); ext[b]=(min(lo,s[i]-ref["l"][i]),max(hi,s[i]))
inside=np.array([any(lo+1e-9<x<hi-1e-9 for lo,hi in ext.values()) for x in s]); out=~inside
iL0BBEG=names.index("L0BBEG"); iOTR2=names.index("OTR2"); idx=np.arange(N)
def bmag(d):
    o=[]
    for p in "ab":
        b,a,b0,a0=d[p+".beta"],d[p+".alpha"],ref[p+".beta"],ref[p+".alpha"]
        o.append(0.5*(b*(1+a0*a0)/b0-2*a*a0+b0*(1+a*a)/b))
    return np.maximum(*o)-1
def row(d):
    b=bmag(d); dE=np.abs(d["e_tot"]/ref["e_tot"]-1)
    return dict(out_max=float(b[out].max()), out_argmax=names[int(np.argmax(np.where(out,b,-1)))], end=float(b[-1]), otr2=float(b[iOTR2]),
                upL0A_max=float(b[out&(idx<iL0BBEG)].max()), dn_max=float(b[out&(idx>=iL0BBEG)].max()),
                in_max=float(b[inside].max()), in_dE=float(dE[inside].max()), out_dE=float(dE[out].max()))
R={"model":model,"N":N,"n_inside":int(inside.sum()),"ref":REF,"lcav":{},"l0a":{},"l0b":{}}
for n in [1,2,5,10,20,50,100,200,500,1000]: R["lcav"][n]=row(get(n,REF[1],REF[2])); print("lcav",n,R["lcav"][n]["out_max"],flush=True)
for n in [10,20,30,50,70,100,200,500,1000,2000,5000,50000]: R["l0b"][n]=row(get(REF[0],REF[1],n)); print("l0b",n,R["l0b"][n]["out_max"],flush=True)
for n in [10,20,50,100,200,300,500,700,1000,2000,5000,50000]: R["l0a"][n]=row(get(REF[0],n,REF[2])); print("l0a",n,R["l0a"][n]["out_max"],R["l0a"][n]["dn_max"],flush=True)
json.dump(R, open(f"{D}/optics_{model}.json","w"), indent=1)

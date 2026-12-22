import json, os, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
D=os.path.dirname(os.path.abspath(__file__)); R=json.load(open(f"{D}/optics_cu_hxr.json"))
def arr(grp,key): ns=sorted(int(n) for n in R[grp]); return np.array(ns), np.array([R[grp][str(n)][key] for n in ns])
FLOOR=1e-15
def panel(ax, grp, outkey, outlabel, current, proposed, title):
    n,o=arr(grp,outkey); _,i=arr(grp,"in_max"); _,e=arr(grp,"in_dE")
    ax.loglog(n,np.maximum(o,FLOOR),"o-",lw=2.2,ms=7,color="C0",label=f"BMAG−1, {outlabel}")
    ax.loglog(n,np.maximum(i,FLOOR),"s--",lw=0.8,ms=3.5,color="0.55",label="(BMAG−1 at elements inside cavities)")
    ax.loglog(n,np.maximum(e,FLOOR),"^:",lw=0.8,ms=3.5,color="0.75",label="(|ΔE/E| at elements inside cavities; outside it is 0)")
    ax.axhline(1e-8,color="gray",lw=0.8,ls="-."); ax.text(n[0]*1.1,1.6e-8,"1e-8",color="gray",fontsize=8)
    ax.axvline(current,color="red",lw=0.8,ls="--"); ax.text(current,300,f"current {current}",color="red",ha="right",va="top",fontsize=8,rotation=90)
    ax.axvline(proposed,color="green",lw=0.8,ls="--"); ax.text(proposed,300,f"proposed {proposed}",color="green",ha="right",va="top",fontsize=8,rotation=90)
    ax.set_ylim(FLOOR/3,1e3); ax.set_xlabel("n_rf_steps"); ax.set_title(title,fontsize=10); ax.grid(True,which="both",alpha=0.3); ax.legend(fontsize=8,loc="lower left")
for grp,outkey,outlabel,cur,prop,title,fn in [
    ("lcav","out_max","max over all element boundaries outside cavities",1000,10,"cu_hxr: lcavity::* (L0A/L0B held converged), vs. 10000-step reference","optics_lcavity.png"),
    ("l0b","out_max","max outside cavities (= value at OTR2 and downstream)",50000,50,"cu_hxr: L0B n_rf_steps (all others held converged)","optics_l0b.png"),
    ("l0a","upL0A_max","max outside cavities, gun to L0A end (downstream of L0BBEG: < 1e-13)",50000,700,"cu_hxr: L0A n_rf_steps (all others held converged)","optics_l0a.png")]:
    fig,ax=plt.subplots(figsize=(7.5,4.8)); panel(ax,grp,outkey,outlabel,cur,prop,title); fig.tight_layout(); fig.savefig(f"{D}/{fn}",dpi=130); plt.close(fig)
# tracking
if os.path.exists(f"{D}/track_times.json"):
    T={int(k):v for k,v in json.load(open(f"{D}/track_times.json")).items()}; ns=sorted(T)
    ref=np.load(f"{D}/bunch_1000.npz"); E=lambda z:(1+z["pz"])*z["p0c"]
    rows=[]
    for n in ns:
        d=np.load(f"{D}/bunch_{n}.npz")
        rows.append(dict(n=n,t=T[n],dE=np.std(E(d)-E(ref))/1e3,dt=np.std(d["t"]-ref["t"])*1e15,dx=np.std(d["x"]-ref["x"])*1e6,dy=np.std(d["y"]-ref["y"])*1e6,
                         sE=np.std(E(d))/1e6,st=np.std(d["t"])*1e15,sx=np.std(d["x"])*1e6,sy=np.std(d["y"])*1e6))
    json.dump(rows,open(f"{D}/track_summary.json","w"),indent=1)
    for r in rows: print(r)
    fig,ax=plt.subplots(figsize=(7.5,4.5)); n=[r["n"] for r in rows]; t=[r["t"] for r in rows]
    ax.loglog(n,t,"o-"); ax.axvline(1000,color="red",lw=0.8,ls="--"); ax.axvline(10,color="green",lw=0.8,ls="--")
    for r in rows: ax.annotate(f"{r['t']:.0f} s",(r["n"],r["t"]),textcoords="offset points",xytext=(0,7),ha="center",fontsize=8)
    ax.text(1000,t[0]*0.5,"current 1000",color="red",ha="right",va="top",rotation=90,fontsize=8); ax.text(10,t[0]*0.5,"proposed 10",color="green",ha="right",va="top",rotation=90,fontsize=8); ax.set_ylim(5,900)
    ax.set_xlabel("lcavity::* n_rf_steps"); ax.set_ylabel("beam tracking time (s), 1 core"); ax.set_title("cu_hxr: 10k particles, OTR2 → BSYEND, wakes on, CSR off (L0A/L0B at 1000; not in the tracked range)",fontsize=9); ax.grid(True,which="both",alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{D}/tracking_time.png",dpi=130); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7.5,4.8)); rr=[r for r in rows if r["n"]<1000]; n=[r["n"] for r in rr]
    ax.loglog(n,[r["dE"] for r in rr],"o-",label="ΔE rms (keV)"); ax.loglog(n,[r["dt"] for r in rr],"s-",label="Δt rms (fs)")
    ax.loglog(n,[r["dx"] for r in rr],"^-",label="Δx rms (µm)"); ax.loglog(n,[r["dy"] for r in rr],"v-",label="Δy rms (µm)")
    ax.axvline(10,color="green",lw=0.8,ls="--")
    ax.set_xlabel("lcavity::* n_rf_steps"); ax.set_ylabel("per-particle rms difference from 1000 steps"); ax.set_title(f"cu_hxr at BSYEND (bunch: σ_E = {rows[-1]['sE']:.2f} MeV, σ_t = {rows[-1]['st']:.1f} fs, σ_x = {rows[-1]['sx']:.0f} µm, σ_y = {rows[-1]['sy']:.0f} µm)",fontsize=9)
    ax.grid(True,which="both",alpha=0.3); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(f"{D}/tracking_error.png",dpi=130); plt.close(fig)

# along-s plots (outside-cavity points only)
A=np.load(f"{D}/along_s.npz",allow_pickle=True); s=A["s"]; cav=A["cav"]
def shade(ax):
    for lo,hi in cav: ax.axvspan(lo,hi,color="0.9",lw=0,zorder=0)
fig,axs=plt.subplots(3,1,figsize=(9,9.5))
ax=axs[0]; shade(ax)
for n,c in zip([1,5,10,100],["C3","C1","C2","C0"]): ax.semilogy(s,np.maximum(A[f"lcav_{n}"],FLOOR),".",ms=3,color=c,label=f"lcavity::* n_rf_steps = {n}")
ax.set_title("cu_hxr: BMAG−1 at every element boundary outside the cavities, vs. 10000-step reference (L0A/L0B converged)",fontsize=9)
ax.set_ylim(1e-15,1e-3); ax.legend(fontsize=8,ncol=4,loc="lower right"); ax.grid(alpha=0.3); ax.set_xlabel("s (m)")
ax=axs[1]; shade(ax)
for n,c in zip([10,50,100],["C3","C2","C0"]): ax.semilogy(s,np.maximum(A[f"l0b_{n}"],FLOOR),".",ms=3,color=c,label=f"L0B n_rf_steps = {n}")
ax.set_title("L0B n_rf_steps (all other cavities converged): the mismatch is constant from OTR2 to the end",fontsize=9)
ax.set_ylim(1e-15,1e-3); ax.legend(fontsize=8,ncol=3,loc="lower right"); ax.grid(alpha=0.3); ax.set_xlabel("s (m)")
ax=axs[2]; shade(ax); m=s<8
for n,c in zip([100,300,700],["C3","C1","C2"]): ax.semilogy(s[m],np.maximum(A[f"l0a_{n}"][m],FLOOR),".",ms=5,color=c,label=f"L0A n_rf_steps = {n}")
ax.set_title("L0A n_rf_steps (all other cavities converged): only the gun-to-L0A region (upstream of fixer_l0a at L0BBEG, s = 4.55 m) is affected",fontsize=9)
ax.set_ylim(1e-15,1e-3); ax.set_xlim(0,8); ax.legend(fontsize=8,ncol=3,loc="upper right"); ax.grid(alpha=0.3); ax.set_xlabel("s (m)")
for ax in axs: ax.set_ylabel("BMAG−1")
fig.tight_layout(); fig.savefig(f"{D}/optics_along_s.png",dpi=130); plt.close(fig)

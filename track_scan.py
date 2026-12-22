import os, sys, time, json, numpy as np
from pytao import Tao
D=os.path.dirname(os.path.abspath(__file__))
tao = Tao(init_file="/tmp/lcls-main/bmad/models/cu_hxr/tao.init", noplot=True)
tao.cmd("set bmad_com radiation_fluctuations_on = F")
tao.cmd(f"set beam_init position_file = {D}/otr2_10k.beam0")
tao.cmd("set beam saved_at = BSYEND"); tao.cmd("set beam track_end = BSYEND")
res={}
for n in [1000,1,2,5,10,20,50,100,200,500]:
    tao.cmd("set global lattice_calc_on = F"); tao.cmd("set global track_type = single")
    tao.cmd(f"set ele lcavity::* n_rf_steps = {n}"); tao.cmd("set ele l0a,l0b n_rf_steps = 1000")
    tao.cmd("set global lattice_calc_on = T")
    t=time.time(); tao.cmd("set global track_type = beam"); dt=time.time()-t
    b={k: tao.bunch1("BSYEND", coordinate=k) for k in ["x","px","y","py","t","pz","p0c","state"]}
    np.savez(f"{D}/bunch_{n}.npz", **b); res[n]=dt
    print(n, f"{dt:.1f}s", flush=True)
    json.dump(res, open(f"{D}/track_times.json","w"), indent=1)

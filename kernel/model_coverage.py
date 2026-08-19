#!/usr/bin/env python3
"""What a GGUF model would actually offload to the NPU, and why not otherwise.

    python3 kernel/model_coverage.py model.gguf
    N=1024 CPU_GMACS=0 python3 kernel/model_coverage.py model.gguf

A deliberate reimplementation of choose_plan() and xdna1_dev_supports_op() from
src/ggml-xdna1.cpp -- the constants below must track that file. Answering the
question from the model file alone is much faster than running a prefill, and it
reports the reason a tensor was declined, which the backend only logs once per
shape.

    N            batch size to plan for (default 512)
    CPU_GMACS    the offload gate; 0 shows everything the hardware can express
    DERATE       backend-vs-microbenchmark dispatch penalty

Requires the `gguf` package (pip install gguf, or llama.cpp's gguf-py).
"""
import sys, os, math
sys.path.insert(0, os.path.expanduser("~/llama.cpp/gguf-py"))
from gguf import GGUFReader
from collections import Counter

TILE=64; SHARDS=4; CAP_A=26<<20; CAP_B=12<<20; CAP_C=4<<20
BW=19.1e9; MACC=242e9; OVH=85.3e-6; CU=97e-6
DERATE=float(os.environ.get("DERATE","2.8"))
CPU=float(os.environ.get("CPU_GMACS","550"))*1e9
N=int(os.environ.get("N","512"))
# NOPAD=1 applies the pre-padding eligibility rules, for measuring what the
# padding actually bought: K had to be a multiple of 256 outright and a shard's
# M an exact multiple of 64*cores.
NOPAD=os.environ.get("NOPAD")=="1"

def rup(v,a): return (v+a-1)//a*a
def ksup(Mw,Kp,c):
    if Mw%(TILE*c) or Kp%TILE: return False
    mt=Mw//TILE//c; kt=Kp//TILE
    if kt<4 or kt%4 or mt>2048: return False
    a=Mw*Kp>>10; cc=Mw*TILE*4>>10
    return 0<a<=0xFFFF and 0<cc<=0xFFFF
def fits(Mw,Kp,c):
    a=Mw*Kp; return a<=CAP_A and a//c<=CAP_B and Mw*TILE*4<=CAP_C
def rate(M,K,n,Mw,Kp,shards,c):
    nb=(n+TILE-1)//TILE
    ab=Mw*Kp; bb=ab/c; cb=Mw*TILE*4
    per=OVH+(bb+cb)/BW+(Mw*Kp*TILE)/(MACC*c)
    t=DERATE*(CU+ab/BW+(nb+1)*per)
    return M*K*n/t
def plan(M,K,n):
    if NOPAD and (K%256 or M%TILE): return None
    Kp=rup(K,256); best=None
    for s in range(SHARDS,0,-1):
        for c in (4,1):
            if NOPAD:
                if M%s or (M//s)%(TILE*c): continue
                Mw=M//s
            else:
                Mw=rup((M+s-1)//s, TILE*c)
                if (s-1)*Mw>=M: continue
            if not ksup(Mw,Kp,c) or not fits(Mw,Kp,c): continue
            r=rate(M,K,n,Mw,Kp,s,c)
            if best is None or r>best[0]: best=(r,s,c,Mw,Kp)
    return best

def field(r, suffix, dflt=0):
    for k in r.fields:
        if k.endswith(suffix):
            try: return int(r.fields[k].parts[-1][0])
            except Exception: return dflt
    return dflt

for path in sys.argv[1:]:
    r=GGUFReader(path); on=Counter(); off=Counter(); won=woff=0
    n_used = field(r, "expert_used_count", 1) or 1
    for t in r.tensors:
        sh=tuple(int(x) for x in t.shape)
        if "norm" in t.name or len(sh)<2: continue
        if len(sh)==2: K,M,ne=sh[0],sh[1],1
        elif len(sh)==3: K,M,ne=sh[0],sh[1],sh[2]
        else: continue

        # Weight the tensor by the MACs it actually costs in one prefill, not
        # by its parameter count. The two differ enormously at the ends of the
        # model: token_embd is a GET_ROWS lookup and is never a matmul at all,
        # and the LM head runs after ggml_get_rows has cut the batch down to
        # n_outputs -- one column in a prefill. Counting parameters made
        # Gemma-4 look 41% covered when almost every MAC it performs is on the
        # NPU, because half its parameters are a vocabulary table.
        if "token_embd" in t.name:
            continue                      # embedding lookup, not a matmul
        if t.name.startswith("output.") or t.name == "output.weight":
            n_cols = 1                    # LM head, one output row per prefill
        elif ne > 1:
            n_cols = max(1, N * n_used // ne)   # MoE: routing splits the batch
        else:
            n_cols = N
        # Each token visits n_used experts, so a MoE tensor costs that many
        # times the dense per-token work, spread over ne separate GEMMs.
        macs = M * K * (N * n_used if ne > 1 else n_cols)

        p=plan(M,K,n_cols)
        if p and p[0]>=CPU: on[(M,K,ne,p[1],p[2])]+=1; won+=macs
        else:
            why = "no valid plan" if not p else f"{p[0]/1e9:.0f} GMAC/s < {CPU/1e9:.0f}"
            off[(M,K,ne,why)]+=1; woff+=macs
    tot=won+woff
    print(f"\n=== {os.path.basename(path)}  (N={N}, gate {CPU/1e9:.0f} GMAC/s) ===")
    print(f"offloaded: {won/1e12:.2f} of {tot/1e12:.2f} TMAC per prefill "
          f"({100*won/max(1,tot):.1f}%), {len(on)} shapes")
    for (M,K,ne,s,c),n_ in sorted(on.items(), key=lambda x:-x[1]):
        e=f" x{ne} experts" if ne>1 else ""
        print(f"  NPU {M:7d} x {K:-6d}{e:12s} x{n_:<4d} {s}x{c} = {s*c:2d} tiles")
    for (M,K,ne,why),n_ in sorted(off.items(), key=lambda x:-x[1])[:6]:
        e=f" x{ne} experts" if ne>1 else ""
        print(f"  cpu {M:7d} x {K:-6d}{e:12s} x{n_:<4d} {why}")

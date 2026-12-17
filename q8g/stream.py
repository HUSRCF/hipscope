# SPDX-License-Identifier: Apache-2.0
"""Measure actual token event gaps without a device synchronization."""
from pathlib import Path
import json, os, subprocess, time, hashlib, sys
import argparse
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("model",type=Path)
parser.add_argument("prompt",type=Path)
parser.add_argument("control",type=Path)
parser.add_argument("candidate",type=Path)
parser.add_argument("pair",type=int,choices=[1,2,3])
parser.add_argument("out",type=Path)
args=parser.parse_args()
pair=args.pair
o=args.out/("stream" if pair==1 else "stream-"+str(pair))
o.mkdir(parents=True,exist_ok=True)
text=args.prompt.read_bytes()
assert hashlib.md5(text).hexdigest()=="243e2c64fa7db53686dc0a1d58099654"
m=str(args.model.resolve())
env=dict(os.environ,HIPFIRE_NO_REGISTRY_FETCH="1",HIPFIRE_SESSION_CACHE_BYTES="0")
for arm in (("fill","grid") if pair==2 else ("grid","fill")):
    exe=(args.control if arm=="fill" else args.candidate).resolve()
    with (o/(arm+"-stream.log")).open("w") as log, subprocess.Popen([str(exe)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,env=env,text=True,bufsize=1) as p:
        def send(obj): print(json.dumps(obj),file=p.stdin,flush=True)
        def run(req,expected):
            send(req)
            start=time.monotonic_ns()
            times=[]
            answer=[]
            for line in p.stdout:
                now=(time.monotonic_ns()-start)/1e6
                r=json.loads(line)
                if r["type"]=="commit_ready":
                    send(dict(type="commit",id=r["id"],attempt_id=r["attempt_id"]))
                if r["type"] in ("aborted","error"):raise ValueError(r)
                if r["type"]=="token":
                    times.append(now)
                    answer.append(r["text"])
                if r["type"]==expected:
                    return dict(times=times,done_ms=now,answer="".join(answer),summary=r)
            raise RuntimeError("lost daemon")
        run(dict(type="load",model=m,params=dict(max_seq=16384,kv_mode="q8",kv_backend="vmm",mtp_mode="on",dflash_mode="off",dspark_mode="off",ngram_draft=False)),"loaded")
        with (o/(arm+"-stream.jsonl")).open("w") as f:
            for i in range(4):
                r=run(dict(type="generate",id=f"stream-{i}",prompt=text.decode(),temperature=0.0,top_p=1.0,repeat_penalty=1.0,max_tokens=256,attempt_id=1,max_think_tokens=1,assistant_prefix="closed_think",reasoning_effort="none"),"done")
                print(json.dumps(r),file=f,flush=True)
                t=r["times"]
                print(arm,i,len(t),[round(v,2) for v in [t[0],t[1]-t[0],t[-1]-t[1],r["done_ms"]]],hashlib.md5(r["answer"].encode()).hexdigest(),flush=True)
        p.stdin.close()
        p.stdout.read()
        assert p.wait(timeout=30)==0

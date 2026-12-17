# SPDX-License-Identifier: Apache-2.0
"""Re-check inputs, routes and text. Collect single-stream medians by process."""
from pathlib import Path
import json, hashlib, statistics as st

root=Path(__file__).resolve().parent
def load(file): return json.loads((root/file).read_text())
def md(values): return round(st.median(values),4)
def summarize(rows):
    return {k:md([row[k] for row in rows]) for k in rows[0]}
if not __debug__: raise SystemExit("Use python3 without -O")
ids=load("timing/ids.json")
by_size={"32":{},"256":{}}
answers=set()
for arm in ("fill","grid"):
    processes=[]
    for i in (1,2,3):
        b=load(f"timing/{arm}-{i}.json")
        assert b["prompt_md5"]==ids["prompt_md5"] and b["prompt_tokens"]==4420
        assert b["gpu"]["arch"]=="gfx1151" and b["kv_mode"]=="q8" and b["kv_backend"]=="vmm"
        assert b["warmups_run"]==1 and b["client_tokens"]==[32]*3
        assert b["spec_tau"]==[1.82]*3 and b["spec_route"]==["mtp+ngram"]*3
        samples=b["samples"]
        processes.append(dict(first=md(samples["ttft_ms"]),decode_tps=md(samples["decode"]),
            done=md(b["client_wall_ms"]),wall_tps=md([32000/w for w in b["client_wall_ms"]]),
            tau=md(b["spec_tau"]),fast_ppt_pct=md([p["throttle_pct"]["fast_ppt"] for p in b["power"]])))
    by_size["32"][arm]=dict(median=summarize(processes),by_process=processes)
    processes=[]
    for folder in ("stream","stream-2","stream-3"):
        rows=[]
        records=[json.loads(line) for line in (root/folder/f"{arm}-stream.jsonl").read_text().splitlines()]
        assert len(records)==4
        for i,r in enumerate(records):
            s,t=r["summary"],r["times"]
            assert s["tokens"]==256 and s["prefill_tokens"]==4420 and s["cached_tokens"]==0
            assert s["finish_reason"]=="length" and s["mtp"] and s["mtp_ngram"]
            assert (s["cycles"],s["accepted"],s["tau"],s["ar_windows"],s["ngram_mod_windows"])==(75,180,2.4,0,0)
            answers.add(hashlib.md5(r["answer"].encode()).hexdigest())
            if not i: continue
            rows.append(dict(first=t[0],gap=t[1]-t[0],second=t[1],rest=t[-1]-t[1],done=r["done_ms"],
                decode_tps=s["decode_tok_s"],wall_tps=256000/r["done_ms"],tau=s["tau"],events=len(t)))
        processes.append(summarize(rows))
    by_size["256"][arm]=dict(median=summarize(processes),by_process=processes)
assert len(answers)==1
for size,test in by_size.items():
    a,b=(test[k]["median"] for k in ("fill","grid"))
    test["change"]={k:round(b[k]-a[k],4) for k in a}
    test["wall_speedup_pct"]=round((b["wall_tps"]/a["wall_tps"]-1)*100,3)
    print(size,a,b,test["change"],test["wall_speedup_pct"],sep="\n")
p0=load("profiles/control-summary.json")["detail-1-1"]["median"]
p1=load("profiles/summary.json")["detail-1-1"]["median"]
phases={k:[p0[k],p1[k],round(p1[k]-p0[k],4)] for k in p0 if k in p1}
audit=dict(identity=ids,answer_md5=next(iter(answers)),timing=by_size,phases=phases)
assert audit==load("summary.json")
for warm in (0,1):
    assert load(f"grid-{warm}.json")==load(f"../state/digests-{warm}-1.json")
a,b=load("../serve/fill-battery.json"),load("battery.json")
assert len(a)==len(b)==5
for x,y in zip(a,b):
    assert all(x[k]==y[k] for k in ("prompt_md5","assistant_content","finish","ctx","gen","cycles","tau"))
    assert not y["cached"] and not y["empty"] and not y["attractor"]
for line in (root/"SHA256SUMS").read_text().splitlines():
    digest, name=line.split("  ",1)
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest,name
print("Medians, states, response text and checksums agree.")

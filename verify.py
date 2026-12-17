# SPDX-License-Identifier: Apache-2.0
"""Run python3 verify.py from a checkout of the evidence branch. No GPU needed."""
from pathlib import Path
from statistics import median
import json, hashlib

root = Path(__file__).resolve().parent
def read(name):
    return json.loads((root/name).read_text())

def check():
    if (root/"SHA256SUMS").exists():
        for line in (root/"SHA256SUMS").read_text().splitlines():
            sha, name = line.split("  ", 1)
            assert hashlib.sha256((root/name).read_bytes()).hexdigest() == sha, name
    ids = read("builds.json")
    counts = read("validation/fill-workspace-results.json")
    assert counts["commit"] == ids["tested"] and counts["exit_code"] == 0 and not counts["dirty"]
    assert len(counts["targets"]) == 68
    assert counts["totals"]["failed"] == counts["totals"]["filtered_out"] == 0
    assert counts["totals"]["passed"] == 14059 and counts["totals"]["ignored"] == 167
    print("Workspace", counts["totals"])
    for warm, lengths in enumerate(([2,3,4,63,64,65,66,129,130,1025,4097],[2,3,65,66,129])):
        variants = []
        for switch in [0,1]:
            obj=read(f"state/digests-{warm}-{switch}.json")
            assert obj.pop("batched_fill") is bool(switch)
            assert obj["warm_prefix"] == warm*8192
            assert [r["length"] for r in obj["rows"]] == lengths
            variants.append(obj)
        assert variants[0] == variants[1]
        print("Matching state and output digests", len(lengths), "prefix", warm*8192)
    a, b = [read(f"serve/{k}-battery.json") for k in ("ref","fill")]
    assert len(a)==len(b)==5
    for x,y in zip(a,b):
        for key in ("prompt_md5","request_md5","assistant_content","finish","ctx","gen","cycles","tau"):
            assert x[key]==y[key],key
        for r in (x,y):
            assert r["cached"]==0 and r["mtp"] and not r["kv_backend_legacy"]
            assert r["assistant_content"] and not r["empty"] and not r["attractor"]
    print("Matching serve responses", len(a))
    texts=set()
    for arm in ("ref","fill"):
        runs=[read(f"bench/prefill-{arm}-{i}.json") for i in (1,2,3)]
        for i,r in enumerate(runs,1):
            assert r["prompt_md5"]==ids["prompt_md5"] and r["prompt_tokens"]==4420
            assert r["max_tokens"]==32 and r["warmups_run"]==1 and r["runs"]==3
            assert r["kv_backend"]=="vmm" and not r["kv_backend_legacy"]
            assert r["spec_route"]==["mtp+ngram"]*3 and r["spec_tau"]==[1.82]*3
            assert "GPU throttled" in (root/f"bench/prefill-{arm}-{i}.log").read_text()
            for key, metric in (("ttft_ms","ttft_ms"),("decode","decode_tok_s"),("wall","wall_tok_s")):
                assert median(r["samples"][key])==r[metric]["median"]
        print(arm,"TTFT ms, decode tok/s, wall tok/s",*[median(r[k]["median"] for r in runs) for k in ("ttft_ms","decode_tok_s","wall_tok_s")])
        lines=(root/f"stream/{arm}-stream.jsonl").read_text().splitlines()
        assert len(lines)==4
        timings=[]
        for s in lines[1:]:
            r=json.loads(s)
            t=r["times"]
            assert len(t)==32
            texts.add(r["answer"])
            timings.append([t[0],t[1]-t[0],t[-1]-t[1],r["done_ms"]])
        print(arm,"first, gap, rest, done (ms)",*[round(median(x),1) for x in zip(*timings)])
    assert len(texts)==1
    controls=[(root/"validation"/(arm+"-ci-control.log")).read_text().splitlines()
              for arm in ("ref","fill-publish")]
    assert controls[0][:-1] == controls[1][:-1]
    assert all(log[-1].startswith("3 failed,") for log in controls)
    print("Three local Python failures also reproduced on the unmodified base.")
    print("Evidence checks passed. The no-GPU suite is not green.")

if __name__=="__main__":
    if not __debug__:raise SystemExit("Use python3 without -O")
    check()

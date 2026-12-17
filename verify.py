"""Verify the PR 1261 attachment and clean builds without running any model code."""
import json, hashlib, shlex, subprocess, sys, zipfile
from pathlib import Path

BASE="30d9d116c16017f1fca4a1f02a55bbab156f6a4b"
HEAD="d30650ad2afa96d92a4f821fe0623fd565cb339f"
ZIP="3eccaf1a2f544af46f8e94ccf01c51f1017913f788076def20aa20cdf9ee6e35"
def sha(b):
    return hashlib.sha256(b).hexdigest()
def check(archive,a,b):
    assert sha(archive.read_bytes())==ZIP
    result={"attachment_sha256":ZIP,"binaries":{},"cells":[]}
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        identity=json.loads(z.read("identity.json"))
        assert identity["arms"]["A1"]==identity["arms"]["A2"]
        for k,commit,path in (("A1",BASE,a),("B",HEAD,b)):
            data=path.read_bytes()
            r=identity["arms"][k]
            assert r["commit"]==commit and r["sha256"]==sha(data),(k,sha(data),r)
            build_id=next(l.split()[-1] for l in subprocess.check_output(["readelf","-n",path],text=True).splitlines() if "Build ID:" in l)
            result["binaries"][k]={**r,"reference_sha256":sha(data),"bytes":len(data),"elf_build_id":build_id}
        for image in ["doge.jpeg","doge_napping.png"]:
            for place in ["resident","streamed"]:
                signatures=[]
                for arm in ("A1","B","A2"):
                    f=f"arms/{arm}/{place}-{image}/"
                    args=shlex.split(z.read(f+"command.txt").decode())
                    assert args[args.index("--stages")+1]=="0"
                    assert args[args.index("--residency")+1]==place
                    assert args[args.index("--reps")+1]=="2"
                    assert b"home access and IPv4 socket denial verified" in z.read(f+"tool.log")
                    r=json.loads(z.read(f+"receipt.json"))
                    assert r["arch"]=="gfx1151" and r["residency"]==place
                    assert r["stages"] is False and r["reps"]==2
                    assert r["input_sha256"]==identity["images"][image]
                    assert r["model_sha256"]==identity["model"]["sha256"]
                    h,w=r["grid_thw"][0][1:]
                    if image.endswith("png"):assert h!=w
                    digest=r["post_merger_sha256"]
                    data=z.read(f"raw-tensors/{digest}.f32le")
                    assert sha(data)==digest
                    meta=json.loads(z.read(f+"post_merger.json"))
                    assert meta["shape"]==r["post_merger_shape"] and meta["dtype"]=="<f4"
                    assert len(data)==4*meta["shape"][0]*meta["shape"][1]
                    signatures.append((digest,r["patches_sha256"]["patches_bin"],h,w,meta["shape"]))
                assert signatures[0]==signatures[1]==signatures[2]
                result["cells"].append(dict(image=image,placement=place,grid=[h,w],
                    shape=meta["shape"],post_merger_sha256=digest,arms=["A1","B","A2"]))
        result["model"]=identity["model"]
        result["images"]=identity["images"]
    return result
if __name__=="__main__":
    if not __debug__ or len(sys.argv)!=4:
        raise SystemExit("python3 verify.py ATTACHMENT.zip REFERENCE_A REFERENCE_B")
    print(json.dumps(check(*map(Path,sys.argv[1:])),indent=2))

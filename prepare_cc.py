"""Verify and extract Ubuntu compiler files in a private directory. No install."""
from pathlib import Path
import json, hashlib, concurrent.futures as cf, subprocess, lzma
d=Path(__file__).resolve().parent
cache=d/"toolchain-debs"
dest=d/"gcc-old"
snap="20261115T000000Z"
prefix="https://snapshot.ubuntu.com/ubuntu/"+snap+"/"
index="dists/noble-updates/"
cache.mkdir(exist_ok=True)
def get(name,url):
    f=cache/name
    if not f.is_file():
        subprocess.run(["curl","--retry","2","-fsSL","--max-time","180","-o",str(f)+".part",url],check=True)
        Path(str(f)+".part").rename(f)
    return f
def check(f,expected):
    assert hashlib.sha256(f.read_bytes()).hexdigest()==expected,(f,expected)
metadata=get(snap,prefix+index+"InRelease")
subprocess.run(["gpgv","--keyring","/usr/share/keyrings/ubuntu-archive-keyring.gpg",str(metadata)],check=True)
rel="main/binary-amd64/Packages.xz"
pkg=get("Packages.xz",prefix+index+rel)
check(pkg,next(l.split()[0] for l in metadata.read_text().splitlines() if l.endswith(" "+rel) and len(l.split()[0])==64))
entries={}
wanted={"libgcc-13-dev","gcc-13-x86-64-linux-gnu","cpp-13-x86-64-linux-gnu"}
for block in lzma.open(pkg,'rt').read().split("\n\n"):
    row=dict(x.split(": ",1) for x in block.splitlines() if ": " in x)
    if row.get('Package') in wanted:entries[row['Package']]={k:row[k] for k in ('Version','Filename','Size','SHA256')}
assert set(entries)==wanted
def download(p):
    e=entries[p]
    assert e["Version"]=="13.3.0-6ubuntu2~24.04.1"
    try:
        f=get(p+".deb","https://archive.ubuntu.com/ubuntu/"+e["Filename"])
    except subprocess.CalledProcessError:
        f=get(p+".deb",prefix+e["Filename"])
    check(f,e["SHA256"])
    print("verified",p,e["SHA256"],flush=True)
    return f
with cf.ThreadPoolExecutor(3) as pool:
    files=list(pool.map(download,sorted(entries)))
for fn in files:
    subprocess.run(["dpkg-deb","-x",fn,dest],check=True)
for alias,tool in [("cc","gcc"),("gcc","gcc"),("cpp","cpp")]:
    link=dest/"usr/bin"/alias
    if not link.exists():link.symlink_to("x86_64-linux-gnu-"+tool+"-13")
for arg in ["--version","-print-file-name=crtbeginS.o","-print-prog-name=cc1"]:
    subprocess.run([dest/"usr/bin/cc",arg],check=True)
(cache/"gcc-pins.json").write_text(json.dumps(entries,indent=2,sort_keys=True)+"\n")

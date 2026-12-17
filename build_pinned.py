#!/usr/bin/env python3
"""Build vl_tower_dump in a fresh CPU-only, offline, filesystem-restricted job."""
import os, sys, subprocess, json, socket, ctypes, hashlib
from pathlib import Path
from isolate_vl import (Ruleset, PathRule, WRITE, READ, READ_FILE, SYSTEM,
                        checked, restrict_sockets)
def sha(f):
    with open(f,'rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def isolate(src,tool,cache,out,cc):
    abi=checked(SYSTEM.syscall(444,0,0,1),"Landlock ABI")
    if abi<6:raise RuntimeError("Landlock ABI < 6")
    attr=Ruleset(WRITE,3,3)
    rs=checked(SYSTEM.syscall(444,ctypes.byref(attr),ctypes.sizeof(attr),0),"create ruleset")
    def allow(p,mode):
        p=Path(p)
        if not p.exists():return
        fd=os.open(p,os.O_PATH|os.O_CLOEXEC)
        rule=PathRule(mode,fd)
        checked(SYSTEM.syscall(445,rs,1,ctypes.byref(rule),0),"add "+str(p))
        os.close(fd)
    for p in [src,tool,cc,cache/"registry","/usr","/opt/rocm","/sys/devices/system/cpu"]:
        allow(p,READ)
    for p in ["/etc/ld.so.cache","/etc/ld.so.conf","/proc/version","/proc/cpuinfo","/proc/meminfo",
              "/proc/sys/kernel/osrelease","/proc/sys/vm/max_map_count","/dev/urandom",
              cache/".package-cache",cache/".package-cache-mutate",cache/".global-cache"]:
        allow(p,READ_FILE)
    allow("/dev/null",6)
    allow(out,WRITE)
    checked(SYSTEM.prctl(38,1,0,0,0),"set no_new_privs")
    restrict_sockets()
    checked(SYSTEM.syscall(446,rs,0),"Landlock restrict")
    os.close(rs)
    for p in [Path.home(),"/dev/kfd","/dev/dri/renderD128",src/"Cargo.toml"]:
        try:
            fd=os.open(p,os.O_WRONLY if p==src/"Cargo.toml" else os.O_RDONLY)
        except PermissionError:continue
        else:os.close(fd);raise RuntimeError("unexpected access "+str(p))
    for family in (socket.AF_INET,socket.AF_INET6):
        try:socket.socket(family)
        except PermissionError:continue
        raise RuntimeError("socket access")
    print("Landlock ABI",abi,"home read, GPU, source write, IPv4/IPv6 sockets denied",flush=True)
def main():
    root=Path(__file__).resolve().parent
    src=Path(sys.argv[1]).resolve()
    out=Path(sys.argv[2]).resolve()
    revision=sys.argv[3]
    assert revision in ("d30650ad2afa96d92a4f821fe0623fd565cb339f","30d9d116c16017f1fca4a1f02a55bbab156f6a4b")
    assert sha(src/"Cargo.lock")=="869c11ddb56b2276fd18d258d27655469363aff33937aae612d05f247fc0c4a6"
    cache=Path.home()/".cargo"
    tool=Path(subprocess.check_output(["rustup","which","rustc"],text=True).strip()).parent.parent
    for sub in ["home","tmp","target"]: (out/sub).mkdir(parents=True,exist_ok=False)
    os.chdir(src)
    cmd=["cargo","build","--offline","--release","--locked","-p","hipfire-arch-qwen35-vl","--features","lab","--example","vl_tower_dump"]
    cc=root/"gcc-old"
    assert (cc/"usr/bin/cc").exists()
    env=dict(HOME=str(out/"home"),TMPDIR=str(out/"tmp"),CARGO_HOME=str(cache),CARGO_TARGET_DIR=str(out/"target"),
             CARGO_BUILD_JOBS="12",HIPFIRE_BUILD_COMMIT_OVERRIDE=revision,LANG="C.UTF-8",
             PATH=str(tool/"bin")+":"+str(cc/"usr/bin")+":/usr/bin:/opt/rocm/bin",ROCM_PATH="/opt/rocm")
    print(json.dumps(dict(env=env,argv=cmd,cwd=str(src)),sort_keys=True),flush=True)
    isolate(src,tool,cache,out,cc)
    for args in [["cc","--version"],["cc","-print-file-name=crtbeginS.o"],["cc","-print-file-name=crtendS.o"],["cc","-print-prog-name=cc1"],["rustc","-vV"],["cargo","-vV"]]:
        info=subprocess.check_output(args,text=True,env=env).strip()
        print(args,info,flush=True)
        if args[0]=="cc":
            if args[1]=="--version":assert "13.3.0-6ubuntu2~24.04.1" in info
            else:assert Path(info).resolve().is_relative_to(cc)
    os.execve(tool/"bin"/"cargo",cmd,env)
if __name__=="__main__":main()

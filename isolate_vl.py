#!/usr/bin/env python3
"""Run one offline gfx1151 tower receipt arm with only fixture files exposed."""

import ctypes
import errno
import os
import sys
from pathlib import Path


class Ruleset(ctypes.Structure):
    _fields_ = [("fs", ctypes.c_uint64), ("net", ctypes.c_uint64),
                ("scope", ctypes.c_uint64)]


class PathRule(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("access", ctypes.c_uint64), ("parent", ctypes.c_int32)]


class SocketFilter(ctypes.Structure):
    _fields_ = [("arg", ctypes.c_uint), ("op", ctypes.c_int),
                ("value", ctypes.c_uint64), ("second", ctypes.c_uint64)]


SYSTEM = ctypes.CDLL(None, use_errno=True)
READ = (1 << 0) | (1 << 2) | (1 << 3)
WRITE = READ | sum(1 << bit for bit in range(1, 16) if bit not in (2, 3))
READ_FILE = (1 << 0) | (1 << 2)
DEVICE = (1 << 1) | (1 << 2) | (1 << 15)


def checked(value, operation):
    if value < 0:
        raise OSError(ctypes.get_errno(), operation)
    return value


def restrict_files(execution, fixtures, sandbox):
    abi = checked(SYSTEM.syscall(444, 0, 0, 1), "Landlock version")
    if abi < 6:
        raise RuntimeError(f"Landlock ABI 6 or newer required, found {abi}")
    attr = Ruleset(WRITE, 3, 3)
    ruleset = checked(SYSTEM.syscall(444, ctypes.byref(attr), ctypes.sizeof(attr), 0),
                      "create Landlock ruleset")
    libraries = ["/usr", "/opt/rocm", "/sys", "/proc/self", "/run/udev"]
    files = ["/etc/ld.so.cache", "/etc/ld.so.conf", "/proc/cpuinfo",
             "/proc/meminfo", "/proc/version", "/proc/filesystems", "/proc/modules",
             "/proc/sys/kernel/osrelease", "/proc/sys/vm/max_map_count"]
    rules = [(Path(path), READ) for path in libraries]
    rules.extend((Path(path), READ_FILE) for path in files)
    rules.extend((path, READ_FILE) for path in [execution, *fixtures])
    rules.extend((Path(path), DEVICE) for path in ("/dev/kfd", "/dev/null",
                                                   "/dev/urandom", "/dev/dri/renderD128"))
    rules.extend([(Path("/dev/dri"), 1 << 3), (sandbox, WRITE)])
    for path, rights in rules:
        if not path.exists():
            continue
        descriptor = os.open(path, os.O_PATH | os.O_CLOEXEC)
        rule = PathRule(rights, descriptor)
        checked(SYSTEM.syscall(445, ruleset, 1, ctypes.byref(rule), 0), f"allow {path}")
        os.close(descriptor)
    checked(SYSTEM.prctl(38, 1, 0, 0, 0), "no new privileges")
    checked(SYSTEM.syscall(446, ruleset, 0), "restrict Landlock")
    os.close(ruleset)
    return abi


def restrict_sockets():
    lib = ctypes.CDLL("libseccomp.so.2", use_errno=True)
    lib.seccomp_init.argtypes = [ctypes.c_uint32]
    lib.seccomp_init.restype = ctypes.c_void_p
    lib.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    lib.seccomp_rule_add_array.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint,
        ctypes.POINTER(SocketFilter),
    ]
    lib.seccomp_load.argtypes = [ctypes.c_void_p]
    lib.seccomp_release.argtypes = [ctypes.c_void_p]
    context = lib.seccomp_init(0x7fff0000)
    if not context:
        raise RuntimeError("could not allocate seccomp filter")
    deny = 0x00050000 | errno.EPERM
    socket = lib.seccomp_syscall_resolve_name(b"socket")
    for family in (2, 10, 17):  # IPv4, IPv6, AF_PACKET
        comparison = SocketFilter(0, 4, family, 0)  # SCMP_CMP_EQ
        checked(lib.seccomp_rule_add_array(context, deny, socket, 1, ctypes.byref(comparison)),
                "deny network sockets")
    for call in (b"ptrace", b"process_vm_readv", b"process_vm_writev", b"pidfd_getfd"):
        checked(lib.seccomp_rule_add_array(context, deny,
                                          lib.seccomp_syscall_resolve_name(call), 0, None),
                f"deny {call.decode()}")
    checked(lib.seccomp_load(context), "load seccomp rules")
    lib.seccomp_release(context)


def main():
    sandbox = Path(sys.argv[1]).resolve()
    execution = Path(sys.argv[2]).resolve()
    arguments = sys.argv[3:]
    fixtures = [Path(arguments[arguments.index(flag) + 1]).resolve() for flag in ("--model", "--image")]
    directory = Path(arguments[arguments.index("--out") + 1]).resolve()
    for path in (sandbox, directory, sandbox / "home", sandbox / "tmp"):
        path.mkdir(parents=True, exist_ok=True)
    if not directory.is_relative_to(sandbox):
        raise ValueError("receipt output must be within the isolated directory")
    real_home = Path.home()
    restrict_sockets()
    abi = restrict_files(execution, fixtures, sandbox)
    try:
        os.listdir(real_home)
    except PermissionError:
        pass
    else:
        raise RuntimeError("regular home must be inaccessible")
    import socket
    try:
        socket.socket(socket.AF_INET).close()
    except PermissionError:
        pass
    else:
        raise RuntimeError("IPv4 sockets must be inaccessible")
    env = {"HOME": str(sandbox / "home"), "TMPDIR": str(sandbox / "tmp"),
           "PATH": "/usr/bin:/opt/rocm/bin", "LD_LIBRARY_PATH": "/opt/rocm/lib",
           "LANG": "C.UTF-8", "HIP_VISIBLE_DEVICES": "0", "HSA_VISIBLE_DEVICES": "0"}
    print(f"Landlock ABI {abi}, home access and IPv4 socket denial verified", flush=True)
    os.chdir(sandbox)
    os.execve(execution, [str(execution), *arguments], env)


if __name__ == "__main__":
    main()

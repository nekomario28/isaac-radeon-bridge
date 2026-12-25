#!/usr/bin/env python3
"""GPU-free inventory of the CUDA kernels embedded in a PhysX GPU library.

libPhysXGpu_64.so carries its kernels as NVIDIA "fat binaries": per module, one PTX text
(LZ4 block compressed) and one ELF per target architecture. ZLUDA translates the PTX, so what
matters for a new PhysX is which PTX instructions and directives the new modules use that the
old (known-good) ones did not.

    physx_kernel_inventory.py NEW_LIB [--baseline OLD_LIB] [--json OUT] [--dump-dir DIR]

Reads files only: no CUDA, no ZLUDA, no GPU.
"""
import argparse, collections, json, re, struct, sys

MAGIC = struct.pack("<I", 0xBA55ED50)
KIND_PTX, KIND_ELF = 1, 2
FLAG_COMPRESSED = 0x2000


def lz4_block(src: bytes, out_len: int) -> bytes:
    out = bytearray()
    i, n = 0, len(src)
    while i < n:
        tok = src[i]; i += 1
        lit = tok >> 4
        if lit == 15:
            while True:
                b = src[i]; i += 1; lit += b
                if b != 255: break
        out += src[i:i + lit]; i += lit
        if i >= n: break
        off = src[i] | (src[i + 1] << 8); i += 2
        ml = tok & 15
        if ml == 15:
            while True:
                b = src[i]; i += 1; ml += b
                if b != 255: break
        ml += 4
        start = len(out) - off
        if off >= ml:
            out += out[start:start + ml]
        else:  # overlapping copy
            for k in range(ml):
                out.append(out[start + k])
    if out_len and len(out) != out_len:
        raise ValueError(f"lz4: got {len(out)} bytes, header says {out_len}")
    return bytes(out)


def fatbins(data: bytes):
    """Yield (offset, [entries]) for every fat binary; entry = dict(kind, sm, payload bytes)."""
    pos = 0
    while True:
        o = data.find(MAGIC, pos)
        if o < 0: return
        pos = o + 4
        ver, hsz, fsz = struct.unpack_from("<HHQ", data, o + 4)
        if ver != 1 or hsz != 16 or fsz == 0 or o + hsz + fsz > len(data):
            continue
        p, end, entries = o + hsz, o + hsz + fsz, []
        while p + 64 <= end:
            kind, v, hs, padded, _u0, plen, _u1, _u2, sm, bits, _u3 = struct.unpack_from("<HHIIIIIIIII", data, p)
            flags, _z, ulen = struct.unpack_from("<QQQ", data, p + 40)
            if kind not in (KIND_PTX, KIND_ELF) or hs < 64 or hs > 4096:
                break
            body = data[p + hs:p + hs + (plen if (flags & FLAG_COMPRESSED and plen) else padded)]
            entries.append(dict(kind=kind, sm=sm, bits=bits, flags=flags, body=body, ulen=ulen))
            p += hs + padded
        if entries:
            yield o, entries
            pos = end


INSTR = re.compile(r"^\s*(?:@!?%\w+\s+)?([a-z][\w.]*)\s")  # optional predicate, then the opcode


def analyse(ptx: str):
    entries = re.findall(r"^\s*(?:\.visible|\.weak)?\s*\.entry\s+(\w+)", ptx, re.M)
    funcs = re.findall(r"^\s*(?:\.visible|\.weak|\.extern)?\s*\.func\s+(?:\([^)]*\)\s*)?(\w+)", ptx, re.M)
    directives = collections.Counter(re.findall(r"^\s*(\.[a-z_]+)\b", ptx, re.M))
    opcodes = collections.Counter()
    for line in ptx.splitlines():
        s = line.strip()
        if not s or s[0] in "./{}$" or s.endswith(":") or s.startswith("//"):
            continue
        m = INSTR.match(line + " ")
        if m:
            opcodes[m.group(1)] += 1
    ver = re.search(r"^\.version\s+(\S+)", ptx, re.M)
    tgt = re.search(r"^\.target\s+(.+)$", ptx, re.M)
    return dict(version=ver.group(1) if ver else None, target=tgt.group(1).strip() if tgt else None,
                entries=entries, funcs=sorted(set(funcs)), directives=dict(directives), opcodes=dict(opcodes))


def inventory(path: str, dump_dir=None):
    data = open(path, "rb").read()
    modules = []
    for idx, (off, entries) in enumerate(fatbins(data)):
        ptx_entries = [e for e in entries if e["kind"] == KIND_PTX]
        if not ptx_entries:
            modules.append(dict(index=idx, offset=off, ptx=False, sms=sorted({e["sm"] for e in entries})))
            continue
        # ZLUDA (with the bridge's patch) takes the PTX of the highest architecture it can parse
        e = max(ptx_entries, key=lambda x: x["sm"])
        body = e["body"]
        text = lz4_block(body, e["ulen"]) if e["flags"] & FLAG_COMPRESSED else body
        ptx = text.rstrip(b"\0").decode("latin-1")
        if dump_dir:
            import os
            os.makedirs(dump_dir, exist_ok=True)
            open(os.path.join(dump_dir, f"module_{idx:02d}_sm{e['sm']}.ptx"), "w").write(ptx)
        a = analyse(ptx)
        a.update(index=idx, offset=off, ptx=True, sms=sorted({x["sm"] for x in ptx_entries}), sm=e["sm"], ptx_bytes=len(ptx))
        modules.append(a)
    return modules


def summary(mods):
    ops, dirs, kernels = collections.Counter(), collections.Counter(), []
    for m in mods:
        if not m.get("ptx"): continue
        ops.update(m["opcodes"]); dirs.update(m["directives"]); kernels += m["entries"]
    return dict(modules=len(mods), modules_with_ptx=sum(1 for m in mods if m.get("ptx")), kernels=len(kernels),
                kernel_names=sorted(kernels), opcodes=dict(ops), directives=dict(dirs),
                ptx_versions=sorted({m["version"] for m in mods if m.get("ptx")}),
                targets=sorted({m["target"] for m in mods if m.get("ptx")}),
                sms=sorted({s for m in mods for s in m["sms"]}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lib"); ap.add_argument("--baseline"); ap.add_argument("--json"); ap.add_argument("--dump-dir")
    a = ap.parse_args()
    new = summary(inventory(a.lib, a.dump_dir))
    print(f"{a.lib}\n  modules {new['modules']} (with PTX {new['modules_with_ptx']}), kernels {new['kernels']}, "
          f"PTX versions {new['ptx_versions']}, targets {new['targets']}, architectures {new['sms']}")
    print(f"  distinct opcodes {len(new['opcodes'])}, distinct directives {len(new['directives'])}")
    out = dict(new=new)
    if a.baseline:
        old = summary(inventory(a.baseline))
        out["baseline"] = old
        print(f"{a.baseline}\n  modules {old['modules']} (with PTX {old['modules_with_ptx']}), kernels {old['kernels']}, "
              f"PTX versions {old['ptx_versions']}, targets {old['targets']}")
        nk, ok = set(new["kernel_names"]), set(old["kernel_names"])
        new_ops = sorted(set(new["opcodes"]) - set(old["opcodes"]))
        gone_ops = sorted(set(old["opcodes"]) - set(new["opcodes"]))
        new_dirs = sorted(set(new["directives"]) - set(old["directives"]))
        out["diff"] = dict(kernels_added=sorted(nk - ok), kernels_removed=sorted(ok - nk), opcodes_added=new_ops,
                           opcodes_removed=gone_ops, directives_added=new_dirs)
        print(f"  kernels: {len(nk - ok)} added, {len(ok - nk)} removed, {len(nk & ok)} in both")
        if nk - ok: print("    added:", ", ".join(sorted(nk - ok)[:40]), "..." if len(nk - ok) > 40 else "")
        if ok - nk: print("    removed:", ", ".join(sorted(ok - nk)[:40]), "..." if len(ok - nk) > 40 else "")
        print(f"  opcodes the baseline never used: {len(new_ops)}")
        for op in new_ops: print(f"    {op}  x{new['opcodes'][op]}")
        print(f"  directives the baseline never used: {new_dirs or 'none'}")
        print(f"  opcodes no longer used: {gone_ops or 'none'}")
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())

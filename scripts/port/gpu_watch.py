#!/usr/bin/env python3
"""Record what a process tree does on the GPU, from /proc/<pid>/fdinfo (amdgpu DRM clients).

    gpu_watch.py ROOT_PID OUT.json [interval_s]

Samples until ROOT_PID exits. Reports the largest GPU engine time and GPU memory seen for the tree, so a
run that was meant to stay off the GPU can show that it did.
"""
import json, os, re, sys, time

root, out = int(sys.argv[1]), sys.argv[2]
interval = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0


def tree(root):
    parent = {}
    for d in os.listdir("/proc"):
        if not d.isdigit(): continue
        try:
            stat = open(f"/proc/{d}/stat").read()
            parent[int(d)] = int(stat.rsplit(")", 1)[1].split()[1])
        except OSError:
            pass
    pids, grew = {root}, True
    while grew:
        grew = False
        for p, pp in parent.items():
            if pp in pids and p not in pids:
                pids.add(p); grew = True
    return pids


def clients(pids):
    seen = {}
    for p in pids:
        try:
            fds = os.listdir(f"/proc/{p}/fdinfo")
        except OSError:
            continue
        for fd in fds:
            try:
                txt = open(f"/proc/{p}/fdinfo/{fd}").read()
            except OSError:
                continue
            if "drm-driver:" not in txt or "amdgpu" not in txt: continue
            cid = re.search(r"drm-client-id:\s*(\d+)", txt)
            eng = sum(int(v) for v in re.findall(r"drm-engine-\w+:\s*(\d+)\s*ns", txt))
            mem = sum(int(v) for v in re.findall(r"drm-memory-(?:vram|gtt):\s*(\d+)\s*KiB", txt))
            seen[cid.group(1) if cid else f"{p}:{fd}"] = (eng, mem)
    return seen


GPU_LIBS = ("libamdhip64", "libhsa-runtime64", "libvulkan_radeon", "libnvcuda", "libcuda.so", "libvulkan_lvp", "libPhysXGpu")


def handles(pids, devices, libs):
    """Device nodes the tree has open and GPU-related libraries it has mapped."""
    for p in pids:
        try:
            for fd in os.listdir(f"/proc/{p}/fd"):
                try:
                    tgt = os.readlink(f"/proc/{p}/fd/{fd}")
                except OSError:
                    continue
                if tgt.startswith("/dev/dri/") or tgt == "/dev/kfd": devices.add(tgt)
            for line in open(f"/proc/{p}/maps"):
                for lib in GPU_LIBS:
                    if lib in line: libs.add(lib)
        except OSError:
            continue


res = dict(samples=0, drm_clients_max=0, engine_ns_max=0, memory_kib_max=0)
devices, libs = set(), set()
while os.path.exists(f"/proc/{root}"):
    pids = tree(root)
    c = clients(pids)
    handles(pids, devices, libs)
    res["gpu_device_nodes_opened"] = sorted(devices)
    res["gpu_related_libraries_mapped"] = sorted(libs)
    res["samples"] += 1
    res["drm_clients_max"] = max(res["drm_clients_max"], len(c))
    res["engine_ns_max"] = max(res["engine_ns_max"], sum(e for e, _ in c.values()))
    res["memory_kib_max"] = max(res["memory_kib_max"], sum(m for _, m in c.values()))
    json.dump(res, open(out, "w"))
    time.sleep(interval)
res["gpu_engine_ms"] = round(res["engine_ns_max"] / 1e6, 1)
res["gpu_memory_mib"] = round(res["memory_kib_max"] / 1024, 1)
json.dump(res, open(out, "w"))
print("gpu use of the run:", res)

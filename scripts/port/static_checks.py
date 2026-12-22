#!/usr/bin/env python3
"""GPU-free compatibility checks of an isaac-radeon-bridge checkout against an Isaac Sim tree.

    static_checks.py --isaac ISAAC_ROOT --bridge BRIDGE_ROOT [--baseline OLD_ISAAC_ROOT]
                     [--experience FILE.kit ...] [--json OUT]

Nothing is started: files are read, and `nm` / `readelf` list symbols. Each check prints
PASS / WARN / FAIL and one line of evidence. Exit code 1 when a check fails.
"""
import argparse, glob, hashlib, json, os, re, subprocess, sys

RESULTS = []


def report(name, status, detail, **extra):
    RESULTS.append(dict(check=name, status=status, detail=detail, **extra))
    print(f"[{status:4s}] {name:28s} {detail}")


def sh(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True).stdout


def one(pattern):
    hits = sorted(glob.glob(pattern))
    return hits[0] if len(hits) == 1 else None


def exported(lib):
    return {l.split()[-1] for l in sh("nm", "-D", "--defined-only", lib).splitlines() if l.strip()}


def undefined(lib):
    return {l.split()[-1] for l in sh("nm", "-D", "--undefined-only", lib).splitlines() if l.strip()}


def toml_version(ext_dir):
    try:
        txt = open(os.path.join(ext_dir, "config", "extension.toml"), encoding="utf-8", errors="replace").read()
    except OSError:
        return ""
    m = re.search(r'^\s*version\s*=\s*"([^"]+)"', txt, re.M)
    return m.group(1) if m else ""


def ext_names(folder):
    """Extension names and versions in a Kit extension folder.

    Folders are named `name`, `name-version+build` or, in the per-user registry cache, `name-<16 hex>`.
    """
    out = {}
    if not os.path.isdir(folder): return out
    for d in os.listdir(folder):
        full = os.path.join(folder, d)
        if d.endswith(".kit"):
            out.setdefault(d[:-4], set()).add("")
        if not os.path.isdir(full): continue
        m = re.match(r"^(.+?)-[0-9a-f]{16}$", d)
        if m:
            name, ver = m.group(1), toml_version(full)
        else:
            m = re.match(r"^(.+?)-(\d+\.\d[^/]*)$", d)
            name, ver = (m.group(1), m.group(2)) if m else (d, toml_version(full))
        out.setdefault(name, set()).add(ver.split("+")[0])
    return out


USER_EXT_CACHE = os.path.expanduser("~/.local/share/ov/data/exts/v2")


def kit_dependencies(path):
    deps, section = {}, None
    for line in open(path, encoding="utf-8", errors="replace"):
        s = line.split("#")[0].strip()
        m = re.match(r"^\[(.+)\]$", s)
        if m:
            section = m.group(1); continue
        if section and section.startswith("dependencies") and "linux" in section or section == "dependencies":
            m = re.match(r'^"([^"]+)"\s*=\s*(.*)$', s)
            if m:
                v = re.search(r'version\s*=\s*"([^"]*)"', m.group(2))
                deps[m.group(1)] = v.group(1) if v else ""
    return deps


def check_version(isaac):
    v = open(os.path.join(isaac, "VERSION")).read().strip()
    report("isaac-version", "PASS", v)
    return v


def check_usd(isaac, bridge):
    bindir = one(os.path.join(isaac, "extscache", "omni.usd.libs-*", "bin"))
    if not bindir:
        report("usd-libs", "FAIL", "expected exactly one extscache/omni.usd.libs-*/bin"); return
    tf = os.path.join(bindir, "libusd_tf.so")
    ns = sorted(set(re.findall(rb"pxrInternal_v[0-9_]+?__", open(tf, "rb").read())))
    ns = [n.decode() for n in ns]
    report("usd-namespace", "PASS" if ns == ["pxrInternal_v0_25_11__"] else "WARN",
           f"{ns} in {os.path.basename(os.path.dirname(bindir))} (the bridge's binaries are built for pxrInternal_v0_25_11__)")
    libs = sorted(glob.glob(os.path.join(bindir, "*.so")))
    exp = set()
    for l in libs: exp |= exported(l)
    # Hydra plugin: every pxr symbol it imports must be exported by this USD build
    plug = os.path.join(bridge, "build/hd-radeon-pathtracer/plugin/libhdRadeonPathTracer.so")
    if os.path.exists(plug):
        need = {s for s in undefined(plug) if "pxrInternal" in s}
        missing = sorted(need - exp)
        needed_libs = re.findall(r"\(NEEDED\)\s+Shared library: \[([^\]]+)\]", sh("readelf", "-d", plug))
        absent = [n for n in needed_libs if n.startswith("libusd_") and not os.path.exists(os.path.join(bindir, n))]
        report("hydra-plugin-symbols", "FAIL" if (missing or absent) else "PASS",
               f"{len(need) - len(missing)} of {len(need)} imported USD symbols found; "
               f"{len([n for n in needed_libs if n.startswith('libusd_')]) - len(absent)} of "
               f"{len([n for n in needed_libs if n.startswith('libusd_')])} USD libraries present"
               + (f"; missing e.g. {missing[:3]}" if missing else ""), missing=missing[:50], absent=absent)
    else:
        report("hydra-plugin-symbols", "WARN", "plugin not built: " + plug)
    # Storm shadow shim: symbols it looks up by mangled name
    shim_src = os.path.join(bridge, "compat/pxr-storm-shadow-shim.cpp")
    if os.path.exists(shim_src):
        names = sorted(set(re.findall(r'"(_Z[A-Za-z0-9_]+)"', open(shim_src).read())))
        missing = [n for n in names if n not in exp]
        report("storm-shim-symbols", "FAIL" if missing else "PASS",
               f"{len(names) - len(missing)} of {len(names)} symbols the shadow shim looks up are exported"
               + (f"; missing e.g. {missing[:2]}" if missing else ""), missing=missing)
    return bindir


def check_usd_layout(isaac, baseline):
    """The shadow shim also assumes object layouts; a changed libusd_hdx / hdSt is a reason to re-run its gate."""
    if not baseline: return
    rows = []
    for lib in ("libusd_hdx.so", "libusd_hdSt.so", "libusd_hd.so", "libusd_glf.so"):
        a = one(os.path.join(baseline, "extscache", "omni.usd.libs-*", "bin", lib))
        b = one(os.path.join(isaac, "extscache", "omni.usd.libs-*", "bin", lib))
        if not a or not b: continue
        ea, eb = exported(a), exported(b)
        rows.append(f"{lib}: {len(eb)} exported ({len(eb - ea)} new, {len(ea - eb)} gone), "
                    f"{'same file' if open(a,'rb').read() == open(b,'rb').read() else 'rebuilt'}")
    gone = any(" 0 gone" not in r for r in rows)
    report("usd-exports-vs-baseline", "WARN" if gone else "PASS", "; ".join(rows))


def check_kit_apps(isaac, bridge, experiences):
    folders = [os.path.join(isaac, d) for d in ("exts", "extscache", "extsDeprecated", "extsInternal", "extsUser", "apps",
                                                "kit/exts", "kit/extscore", "kit/apps", "kit/extsPhysics", "kit/kernel/exts")]
    folders += [os.path.join(bridge, "extensions"), os.path.join(bridge, "compat/apps"), os.path.join(bridge, "apps")]
    have = {}
    for f in folders:
        for n, vers in ext_names(f).items(): have.setdefault(n, set()).update(vers)
    cached = ext_names(USER_EXT_CACHE)  # what Kit downloaded from its registries earlier (any Kit version)
    files = sorted(glob.glob(os.path.join(bridge, "compat/apps/*.kit"))) + list(experiences)
    total, missing, from_registry = 0, {}, {}
    for f in files:
        for dep in kit_dependencies(f):
            total += 1
            if dep in have: continue
            (from_registry if dep in cached else missing).setdefault(dep, []).append(os.path.basename(f))
    report("kit-app-dependencies", "FAIL" if missing else "PASS",
           f"{total - sum(len(v) for v in missing.values()) - sum(len(v) for v in from_registry.values())} of {total} "
           f"extension names in {len(files)} app files are in this tree"
           + (f"; not found anywhere: {sorted(missing)}" if missing else ""), missing=missing)
    if from_registry:
        report("kit-registry-extensions", "WARN",
               "not shipped in the tree, Kit fetches them from its registry on first start: "
               + ", ".join(f"{n} (cache has {sorted(cached[n])})" for n in sorted(from_registry))
               + ". The cached builds were fetched for another Kit; a first start needs the network.",
               names=sorted(from_registry))
    tree_only = {n: set(v) for n, v in have.items()}
    for n, vers in cached.items(): have.setdefault(n, set()).update(vers)
    # exact pins of the bridge's own minimal apps
    bad, n = [], 0
    for f in sorted(glob.glob(os.path.join(bridge, "apps/*.kit"))):
        for dep, ver in kit_dependencies(f).items():
            if not ver.startswith("="): continue
            n += 1
            if ver[1:] not in have.get(dep, set()): bad.append((os.path.basename(f), dep, ver, sorted(have.get(dep, []))))
    pins = sorted({(d, v, tuple(h)) for _, d, v, h in bad})
    report("kit-app-exact-pins", "WARN" if bad else "PASS",
           f"{n - len(bad)} of {n} exact version pins in apps/*.kit match"
           + (f"; {len(pins)} distinct to re-pin, e.g. " + ", ".join(f"{d} {v} -> {list(h)}" for d, v, h in pins[:4]) if bad else ""),
           repin=[dict(ext=d, pinned=v, available=list(h)) for d, v, h in pins])
    return tree_only


def launch_args(isaac, bridge):
    """The extension arguments the bridge's own shell code builds for this tree (nothing is started)."""
    script = ('unset ISAAC_RADEON_WARP_VERSION ISAAC_RADEON_WARP_VERSION_DEFAULTED; '
              'source "$1/scripts/common-env.sh" >/dev/null 2>&1; isaac_radeon_add_ext_folders "$2"; '
              'printf "%s\\n" "${ISAAC_RADEON_EXT_ARGS[@]}"')
    return subprocess.run(["bash", "-c", script, "_", bridge, isaac], capture_output=True, text=True).stdout.split("\n")


def check_warp(isaac, bridge, have):
    args = launch_args(isaac, bridge)
    pin = next((a.split("omni.warp.core-")[1] for a in args if a.startswith("omni.warp.core-")), None)
    vers = sorted(have.get("omni.warp.core", []))
    report("warp-pin", "PASS" if pin in vers else "WARN",
           f"the bridge's Kit launch enables omni.warp.core {pin}; this tree ships {vers}"
           + ("" if pin in vers else " (Kit would have to fetch the pinned one from its registry; "
              "ISAAC_RADEON_WARP_VERSION overrides)"), pinned=pin, shipped=vers)


def check_registry(isaac, bridge, version):
    args = launch_args(isaac, bridge)
    m = next((re.search(r"isaacsim/prod/([\d.]+)", a) for a in args if "registries/2/name=" in a), None)
    want = ".".join(version.split(".")[:2])
    report("extension-registry", "PASS" if m and m.group(1) == want else "WARN",
           f"the bridge's Kit launch adds the isaacsim/prod/{m.group(1) if m else '?'} registry; this tree is {want}")


def check_scripts(isaac, bridge):
    txt = open(os.path.join(bridge, "scripts/install-official-compat.sh")).read()
    block = re.search(r"MANAGED_SCRIPTS=\((.*?)\)", txt, re.S)
    handled = set(re.findall(r'"([\w.\-]+\.sh)"', block.group(1) if block else ""))
    top = {f for f in os.listdir(isaac) if f.endswith(".sh")}
    report("launcher-scripts", "PASS" if not (handled - top) else "WARN",
           f"bridge replaces {len(handled & top)} of this tree's {len(top)} launchers; "
           f"left as NVIDIA's: {sorted(top - handled)}" + (f"; expected but absent: {sorted(handled - top)}" if handled - top else ""))


PY_TARGETS = [
    # (label, glob below the Isaac tree, regexes that must match)
    ("SimulationApp", "exts/isaacsim.simulation_app/isaacsim/simulation_app/simulation_app.py",
     [r"class SimulationApp\b", r"def _start_app\(", r"DEFAULT_LAUNCHER_CONFIG\s*=", r'"multi_gpu"', r"def __init__\("]),
    ("sensors.camera.Camera", "exts*/isaacsim.sensors.camera/isaacsim/sensors/camera/**/*.py", [r"class Camera\b"]),
    ("sensors.rtx.LidarRtx", "exts*/isaacsim.sensors.rtx/isaacsim/sensors/rtx/**/*.py", [r"class LidarRtx\b"]),
    ("sensors.experimental.rtx", "exts/isaacsim.sensors.experimental.rtx/isaacsim/sensors/experimental/rtx/**/*.py",
     [r"class Lidar\b|class LidarSensor\b", r"class RtxCamera\b|class CameraSensor\b", r"class TiledCameraSensor\b"]),
    ("replicator.core", "extscache/omni.replicator.core-*/omni/replicator/core/**/*.py",
     [r"class AnnotatorRegistry\b", r"class WriterRegistry\b", r"class BasicWriter\b", r"class DiskBackend\b", r"def render_product\("]),
    ("physics.newton stage", "exts/isaacsim.physics.newton/isaacsim/physics/newton/impl/**/*.py", [r"_newton_stage", r"use_cuda_graph"]),
    ("omni.usd StageEventType", "extscache/omni.usd-*/omni/usd/**/*.py*", [r"StageEventType"]),
]


def read_glob(root, pattern):
    out = {}
    for f in glob.glob(os.path.join(root, pattern), recursive=True):
        if os.path.isfile(f):
            out[os.path.relpath(f, root)] = open(f, encoding="utf-8", errors="replace").read()
    return out


def strip_build(rel):
    return re.sub(r"-\d[^/]*", "", rel)


def check_python_internals(isaac, baseline):
    for label, pattern, needles in PY_TARGETS:
        files = read_glob(isaac, pattern)
        text = "\n".join(files.values())
        missing = [n for n in needles if not re.search(n, text)]
        note = ""
        if baseline:
            old = {strip_build(k): v for k, v in read_glob(baseline, pattern).items()}
            new = {strip_build(k): v for k, v in files.items()}
            changed = sorted(k for k in new if k in old and new[k] != old[k])
            added, gone = sorted(set(new) - set(old)), sorted(set(old) - set(new))
            note = f"; vs baseline: {len(changed)} of {len(new)} files changed" + \
                   (f" ({', '.join(os.path.basename(c) for c in changed[:4])})" if changed else "") + \
                   (f", {len(added)} new" if added else "") + (f", {len(gone)} gone" if gone else "")
        status = "FAIL" if (missing or not files) else ("WARN" if "files changed" in note and " 0 of" not in note else "PASS")
        report(f"py:{label}", status,
               (f"{len(needles) - len(missing)} of {len(needles)} patched names present in {len(files)} files" if files else "no files match " + pattern)
               + (f"; missing {missing}" if missing else "") + note)


def check_python_env(isaac):
    txt = open(os.path.join(isaac, "setup_python_env.sh")).read() if os.path.isfile(os.path.join(isaac, "setup_python_env.sh")) and \
        not os.path.islink(os.path.join(isaac, "setup_python_env.sh")) else None
    orig = os.path.join(isaac, "setup_python_env.sh.nvidia-orig")
    if os.path.exists(orig): txt = open(orig).read()
    if txt is None:
        report("python-env", "WARN", "no NVIDIA setup_python_env.sh found"); return
    paths = re.findall(r"\$SCRIPT_DIR/([^:\s\"]+)", txt)
    absent = sorted({p for p in paths if not os.path.exists(os.path.join(isaac, p))})
    py = sorted(glob.glob(os.path.join(isaac, "kit/python/bin/python3.*")))
    report("python-env", "PASS" if any(p.endswith("python3.12") for p in py) else "FAIL",
           f"{len(set(paths)) - len(absent)} of {len(set(paths))} paths in NVIDIA's setup_python_env.sh exist; "
           f"python {[os.path.basename(p) for p in py]}" + (f"; absent (also normal on a working install): {len(absent)}" if absent else ""))


def check_physx(isaac, baseline):
    lib = one(os.path.join(isaac, "extscache", "omni.physx.gpu-*", "bin", "libPhysXGpu_64.so"))
    if not lib:
        report("physx-gpu-library", "FAIL", "expected exactly one extscache/omni.physx.gpu-*/bin/libPhysXGpu_64.so"); return
    ver = re.search(r"omni\.physx\.gpu-([^/]+)", lib).group(1)
    need = re.findall(r"\(NEEDED\)\s+Shared library: \[([^\]]+)\]", sh("readelf", "-d", lib))
    report("physx-gpu-library", "PASS", f"{ver}; links {[n for n in need if 'cuda' in n.lower() or 'nv' in n.lower()]}")
    here = os.path.dirname(os.path.abspath(__file__))
    cmd = [sys.executable, "-I", os.path.join(here, "physx_kernel_inventory.py"), lib]
    if baseline:
        old = one(os.path.join(baseline, "extscache", "omni.physx.gpu-*", "bin", "libPhysXGpu_64.so"))
        if old and os.path.realpath(old) != os.path.realpath(lib): cmd += ["--baseline", old]
    tmp = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"physx_inv_{os.getpid()}.json")
    subprocess.run(cmd + ["--json", tmp], capture_output=True, text=True)
    try:
        inv = json.load(open(tmp)); os.remove(tmp)
    except Exception as exc:
        report("physx-gpu-kernels", "WARN", f"inventory failed: {exc}"); return
    new, diff = inv["new"], inv.get("diff")
    line = f"{new['modules']} modules, {new['kernels']} kernels, PTX {new['ptx_versions']}"
    if diff:
        line += (f"; vs baseline: {len(diff['kernels_added'])} kernels added, {len(diff['kernels_removed'])} removed, "
                 f"{len(diff['opcodes_added'])} PTX opcodes and {len(diff['directives_added'])} directives the baseline never used")
        if diff["opcodes_added"]: line += f" ({', '.join(diff['opcodes_added'][:8])})"
    status = "WARN" if diff and (diff["opcodes_added"] or diff["directives_added"] or diff["kernels_added"]) else "PASS"
    report("physx-gpu-kernels", status, line, diff=diff)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--isaac", required=True); ap.add_argument("--bridge", required=True)
    ap.add_argument("--baseline"); ap.add_argument("--experience", action="append", default=[]); ap.add_argument("--json")
    a = ap.parse_args()
    isaac, bridge = os.path.realpath(a.isaac), os.path.realpath(a.bridge)
    baseline = os.path.realpath(a.baseline) if a.baseline else None
    if baseline == isaac: baseline = None
    version = check_version(isaac)
    check_usd(isaac, bridge)
    check_usd_layout(isaac, baseline)
    have = check_kit_apps(isaac, bridge, a.experience)
    check_warp(isaac, bridge, have)
    check_registry(isaac, bridge, version)
    check_scripts(isaac, bridge)
    check_python_env(isaac)
    check_python_internals(isaac, baseline)
    check_physx(isaac, baseline)
    n = {s: sum(1 for r in RESULTS if r["status"] == s) for s in ("PASS", "WARN", "FAIL")}
    print(f"=== {n['PASS']} pass, {n['WARN']} to review, {n['FAIL']} fail")
    if a.json:
        json.dump(dict(isaac=isaac, bridge=bridge, baseline=baseline, results=RESULTS), open(a.json, "w"), indent=1)
    return 1 if n["FAIL"] else 0


if __name__ == "__main__":
    sys.exit(main())

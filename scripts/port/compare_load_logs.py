#!/usr/bin/env python3
"""What is new in one app-start log compared with a control log?

    compare_load_logs.py CONTROL_kit.log NEW_kit.log

Both runs must have been started the same way (for example both GPU-free), so that what differs is the
Isaac Sim version or the bridge checkout and not the setup. Error and warning lines are reduced to a
signature (no timestamps, numbers, paths or version strings) and compared as sets.
"""
import collections, re, sys


def signatures(path):
    sig = collections.OrderedDict()
    for raw in open(path, encoding="utf-8", errors="replace"):
        m = re.search(r"\[(Error|Warning|Fatal)\]\s*(.*)", raw)
        if not m:
            continue
        level, text = m.group(1), m.group(2)
        s = re.sub(r"/[\w./+\-]+", "<path>", text)             # paths
        s = re.sub(r"\b\d+(\.\d+)*([+\-][\w.]+)?\b", "<n>", s)  # numbers and versions
        s = re.sub(r"0x[0-9a-fA-F]+", "<hex>", s)
        s = re.sub(r"\s+", " ", s).strip()[:220]
        sig.setdefault((level, s), raw.strip()[:300])
    return sig


def started(path):
    out = collections.OrderedDict()
    for raw in open(path, encoding="utf-8", errors="replace"):
        m = re.search(r"\[ext: ([\w.]+)-([\w.+\-]+)\] startup", raw)
        if m:
            out[m.group(1)] = m.group(2)
    return out


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    control, new = argv[0], argv[1]
    a, b = signatures(control), signatures(new)
    ea, eb = started(control), started(new)
    print(f"extensions started: control {len(ea)}, new {len(eb)}")
    print(f"  only in new ({len(set(eb) - set(ea))}):", ", ".join(sorted(set(eb) - set(ea))) or "none")
    print(f"  only in control ({len(set(ea) - set(eb))}):", ", ".join(sorted(set(ea) - set(eb))) or "none")
    for level in ("Fatal", "Error", "Warning"):
        na = [k for k in a if k[0] == level]; nb = [k for k in b if k[0] == level]
        fresh = [k for k in nb if k not in a]
        gone = [k for k in na if k not in b]
        print(f"{level}: control {len(na)} kinds, new {len(nb)} kinds; {len(fresh)} only in new, {len(gone)} only in control")
        for k in fresh[: (40 if level != "Warning" else 15)]:
            print(f"   + {b[k][:260]}")


if __name__ == "__main__":
    main()

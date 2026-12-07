# CachyOS / Arch compatibility notes

## `libxml2.so.2`
The observed Isaac asset-converter failure is a host ABI-library issue, independent of Radeon rendering. Current Arch `libxml2` is a newer SONAME generation, while the official `libxml2-legacy` package provides `/usr/lib/libxml2.so.2`.

Preferred fix on Arch/CachyOS:

```fish
sudo pacman -S libxml2-legacy
```

Do **not** symlink a newer `libxml2.so.16` to `libxml2.so.2`; SONAME changes can represent ABI changes.

Probe before/after:

```fish
./scripts/probe-cachyos-compat.sh $ISAAC
```

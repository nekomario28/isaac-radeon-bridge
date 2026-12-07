# Third-party source notes

## Isaac Sim interface-shape stubs

`tests/fake_provider_sdk/isaacsim/core/experimental/prims/` contains **simplified
compile-test stubs**, not the production Isaac Sim headers. Their interface shape
is derived from the Apache-2.0 licensed Isaac Sim 6.0.1 source at commit
`987015050efebfd0cd5d3736ae47fffe5adee308`. The stubs exist only to catch
override/signature regressions without requiring an Isaac SDK installation in CI.

For a real build, `scripts/prepare-provider-source.sh` can fetch the exact
Apache-2.0 Isaac-specific headers into ignored `_deps/`.

## Carbonite / Kit headers

Carbonite headers such as `carb/PluginUtils.h` are **not redistributed** here.
The tiny file under `tests/fake_provider_sdk/carb/` is only a local fake API used
for syntax checking and is not a Carbonite header copy. A real provider build
must use the compatible headers from the user's installed Kit/SDK.

## OpenUSD

The project does not redistribute OpenUSD development headers in the archive.
The runbook pulls the exact Isaac-pinned OpenUSD development package so headers
and Isaac runtime libraries stay ABI-matched.

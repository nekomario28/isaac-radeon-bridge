# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in `isaac-radeon-bridge` (for example in prebuilt bundle verification, archive extraction, `LD_PRELOAD` shim handling, or GitHub Actions workflows):

- Please report it privately via **GitHub Security Advisories** ("Report a vulnerability" under the repository's **Security** tab), or open a minimal issue requesting a private contact channel without posting exploit details publicly.
- Do not open public issues containing active exploit payloads.

## Security Boundaries & Design Guarantees

- **Prebuilt Release Bundles**: `scripts/install-prebuilt-bundle.sh` verifies `.sha256` sidecars **fail-closed**, rejects tar archive path traversal (`..` / absolute paths), and validates host `glibc`/`libamdhip64` ABI in a temporary staging directory before copying binaries into the workspace.
- **CI Isolation**: All `pull_request` workflows execute exclusively on ephemeral GitHub-hosted `ubuntu-*` runners with minimal `contents: read` permissions. Self-hosted AMD GPU workflows (`p6-*`..`p22-*`, `runner-health`) are strictly `workflow_dispatch`-only and never execute untrusted fork PR code.
- **No Proprietary Redistribution**: This project never bundles or redistributes NVIDIA Isaac Sim, PhysX, or CUDA binaries.

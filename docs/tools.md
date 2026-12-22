# Install the verification tools

The prebuilt pair checks a trace without compiling Rattle locally. AnTT
checks the generated mathematical statements. The Rattle replay executable
evaluates the contract functions on the recorded inputs and on known
controls. To check the contracts themselves against edited Rattle source,
use the [source build](cold-build.md).

## Development builds

The `3.2.0` wheel includes the six [CPU replay examples](results/extended.md).
Use `triton-guard replay-gpu sglang-reuse` to inspect a real trial without
any compiler. For strict checks, run `triton-guard tools install`, or use the offline kit
below. Run `triton-guard tools doctor` to verify the cached pair.
The 3.2.0 package looks for both assets under the `v3.2.0` release.
Older installations continue to use their own tag and cache. If the
new assets are still being prepared, supply the matching binaries with
`tools install --from-dir DIR`. The installer checks both pinned hashes.
A development build never downloads release assets. The 3.0.0 driver
lacks the scatter operations. Each tool pair has a separate cache.

## Quick start for the stable release

Use Linux x86-64 with AVX2, glibc 2.34 or newer, `libgcc_s.so.1`, mounted
procfs and support for executable sealed memory files. Use the Linux
filesystem under WSL2. These checks need no GPU or extra Python packages.
After installing Triton Guard, run the following as your ordinary user.

```sh
triton-guard tools install
triton-guard tools doctor --json
triton-guard sample prefix --out prefix.jsonl
triton-guard verify-trace prefix.jsonl --model prefix --json
```

Choose a new sample filename. The last command should report
`"binding": "matched"`, `"full_check": true` and `"ok": true`.
For an existing proof directory, pass `--require-formal` to
`check-proof` with `--against` and the desired model.
For a single [layout](layout-contracts.md), try

```sh
triton-guard check --rows 2 --cols 4 --stride 8 --kernel-stride 8 --installed-rattle --json
```

The `install` and `doctor` commands both accept `--json`. They exit with
status 0 on success and 2 on failure. Only `tools install` without a
local source can fetch files. The verifier commands never install tools
implicitly.

## Offline setup

For a complete offline kit, start from a trusted extracted distribution
containing `install.sh`, the wheel, checksums, third-party notices and both
tools. Run this from an ordinary account on the Linux filesystem.

```sh
bash install.sh "$HOME/tg-3"
"$HOME/tg-3/bin/triton-guard" --version
```

Choose a new directory. This requires Bash, sha256sum, Python 3.10+ with
venv. It prefers a pip supporting `--python` or ensurepip. If neither
exists, it extracts only this pure Python wheel into the new virtual
environment and installs a private launcher. The installer
checks the contents against the local manifest, creates a private
environment, installs both pinned tools and checks a real ticket
history. It does not modify shell startup files. Verify the archive's
digest against a trusted source before extracting it.

To assemble a kit from [checked release inputs](formal-ci.md), run
`python ci/offline_bundle.py --tools release-tools --dist dist --out triton-guard-3.2.0-linux-x86_64.tar.gz`
from the source checkout. The installer can also use the pair separately
as described below.

For the published package, collect the two files from its matching
[release](https://github.com/tgghzyh/triton-guard/releases).
For a development build, use the pair from the checked source build.
Copy them to one directory, preserving the filenames.

* `triton-guard-antt-linux-x86_64`
* `triton-guard-replay-linux-x86_64`

Keep the accompanying `triton-guard-THIRD-PARTY-NOTICES.txt` and
`SHA256SUMS` with the release files for review and redistribution.
No archive extraction or executable bit on the input files is required.

```sh
triton-guard tools install --from-dir /media/offline/triton-guard
triton-guard tools doctor
```

Both paths use the SHA256 values in the installed
[Python module](../src/triton_guard/tools.py). A checksum file beside
the downloads cannot override them. Use a trusted copy of the Python
package. For a local build with different hashes, supply the explicit
`--antt` and `--rattle` paths described in the
[proof guide](trace-proofs.md) after verifying the build independently.

## Windows with WSL2

Use 64-bit PowerShell with a Linux x86-64 WSL2 distribution meeting
the requirements above. Check the archive digest and unpack the kit on
a Windows drive accessible to WSL. In that directory, choose the
distribution name from `wsl.exe --list --verbose`. Run these commands
as a regular user. The example uses Ubuntu.

```powershell
.\triton-guard.ps1 -Distribution Ubuntu -Install
.\triton-guard.ps1 -Distribution Ubuntu sample scatter --out 'cache writes.jsonl'
.\triton-guard.ps1 -Distribution Ubuntu verify-trace 'cache writes.jsonl' --model scatter --json
```

If your distribution starts as root, include `-LinuxUser NAME` in each
invocation. The installation goes into
`~/.local/share/triton-guard/<version>` on the Linux filesystem. For another
installation choose a fresh name with `-Instance NAME` each time.
The wrapper forwards each argument to the Linux CLI and preserves its
exit status. Use relative filenames in your current directory or paths
as seen by Linux. This path requires no Windows Python, pip or GPU.
Both native executables run under WSL2. No execution policy or system
package is changed.

## What the checks cover

The default directory is
`~/.cache/triton-guard/tools-v<version>-linux-x86_64-<pair>`. The suffix is
the first 16 hex digits of the SHA-256 of both pinned digest strings
in AnTT, replay order. Each executable still gets its full digest check. Set
`XDG_CACHE_HOME` to a private absolute directory to replace the
`~/.cache` prefix. Each version has its own pair. Installation takes an
exclusive lock, stages both files together, checks their hashes and runs
the following controls before publishing the directory in one rename.

* AnTT must accept a true equality and reject a false one.
* Rattle must return the expected answers for every registered replay
  command, including both known controls and a repeated observation.

A repeated install rechecks the existing pair. `doctor` runs the same
checks offline. Automatic discovery reads each pinned executable into
a sealed memory file and checks its bytes again after sealing. The
verifier executes those snapshots even if a cached path later changes.
Explicit user-supplied tool paths are the caller's responsibility.

For Python code that needs a replay path, keep the context open while
using the tools.

```python
from triton_guard import verify_layout
from triton_guard.tools import verified_tools

with verified_tools() as pair:
    result = verify_layout(
        rows=2, cols=4, stride=8, kernel_stride=8, rattle=pair.rattle
    )
    result.require_ok()
```

## Troubleshooting

| Symptom | Action |
| --- | --- |
| Download error | Check that the two assets exist for the package version or use the offline flow. Development builds may have no published assets. |
| Hash mismatch, broken link or unexpected permissions | Stop using that cache. Inspect the files and retry with a fresh private `XDG_CACHE_HOME` and trusted inputs. The installer leaves an existing directory intact. |
| Installation already running | Retry once the other process finishes. |
| AVX2, loader, procfs or memory-file error | Use a compatible Linux host. Check container restrictions and library availability. Windows users can run inside WSL2. |
| Source and binary disagree | Confirm that the source checkout and the tool release match. Rebuild the driver to test edited contracts. |

A successful doctor check establishes that the selected binaries match
the package and pass the controls on this host. See the
[formal workflow](formal-ci.md) for source proofs and mutation checks.

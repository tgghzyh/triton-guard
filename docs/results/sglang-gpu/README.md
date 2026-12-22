# Reproduce KV slot reuse on a CPU

These files came from the [SGLang probe](../../sglang-service.md)
running Qwen3-0.6B on an NVIDIA A10. The prompts contain synthetic token
IDs. Each directory has the request and prefix plans, both HTTP response
streams, and the worker observations. The random request IDs belong only
to the probe. No model files or server logs are needed.

| Directory | Requests | Usable slots | Allocations | Reused | Prefix events | Ownership events |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Default](requests.jsonl) | 2 | 1,024 | 17 | 0 | 8 | 51 |
| [Reuse](reuse/requests.jsonl) | 10 | 64 | 85 | 21 | 40 | 255 |

The [fixture tests](../../../tests/test_gpu_recordings.py) reconstruct
both histories and proof bundles in a temporary directory. They check the
saved capture digest and reject a synthetic stale write at step 28.
Use the [CPU test command](../extended.md#reproduce-a-finding-without-a-gpu)
for both modes. To inspect the full reuse report, run the following from
the repository root with both [tools](../../tools.md) available.

```sh
export PYTHONPATH="$PWD/src"
python3 -B - <<'PY'
import json
import os
import shutil
import tempfile
from pathlib import Path

from triton_guard.sglang_service import verify_service

digest = "eef161e1177a7f3cb448173496a952b9aeade320f141c77ec1304f9ae6562f7f"
with tempfile.TemporaryDirectory() as tmp:
    folder = Path(tmp) / "trial"
    shutil.copytree("docs/results/sglang-gpu/reuse", folder)
    verify_service(folder, create=True, reuse=True, expected_sha256=digest)
    report = verify_service(
        folder, reuse=True, expected_sha256=digest, require_formal=True,
        antt=os.environ["ANTT_BIN"], rattle=os.environ["RATTLE_BIN"],
    )
    print(json.dumps(report, indent=2))
PY
```

Look for `reused_allocations` equal to 21 and `full_check` true in
**both** proofs. The digest covers the five recorded files and the
three derived histories and plans. It binds replay to these observations.
The probe checks addresses and lifetimes. It does not inspect KV values.

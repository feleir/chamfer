### Aider Polyglot Benchmark Scorecard (`vllm/chamfer-qwen2.5-coder-14b-mixed34`)

| Metric | Value |
| :--- | :--- |
| **Tasks Evaluated** | `6` |
| **Pass@1 (First-Shot, 0 Retries)** | **`16.7%`** (`1/6`) |
| **Pass@2 (<= 1 Sandboxed UT Repair)** | **`16.7%`** (`1/6`) |
| **Lint-Clean Solved (`0` Clippy/Ruff Warnings)** | **`0.0%`** (`0/1` solved) |
| **Avg Code Quality Score (on Solved)** | **`94.0 / 100`** (Avg Max CC: `4.0`) |
| **Total Tokens (`In` / `Cached` / `Code Out`)** | `50275` (`47458` in, `14755` cached, `2817` out) |
| **Avg Tokens / Task** | **`8379` tokens** |
| **Effective Tokens / Solved Task** | **`50275` tokens** |

#### Per-Task Breakdown

| Lang | Exercise | Pass@1 | Pass@2 | Retries | Tokens (In / Out) | Lint Warns | Max CC | Quality |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `rust` | `accumulate` | - | FAIL | `2` | `4635 / 251` | `0` | `2` | `0.0` |
| `rust` | `acronym` | - | FAIL | `2` | `5183 / 308` | `0` | `1` | `0.0` |
| `rust` | `alphametics` | - | FAIL | `2` | `8576 / 378` | `3` | `7` | `0.0` |
| `python` | `affine-cipher` | PASS | PASS | `0` | `2775 / 291` | `1` | `3` | `94.0` |
| `python` | `beer-song` | - | FAIL | `2` | `13816 / 657` | `0` | `5` | `0.0` |
| `python` | `book-store` | - | FAIL | `2` | `12473 / 932` | `1` | `6` | `0.0` |

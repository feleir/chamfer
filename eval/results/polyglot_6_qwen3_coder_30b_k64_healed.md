### Aider Polyglot Benchmark Scorecard (`vllm/chamfer-qwen3-coder-30b-k64-healed`)

| Metric | Value |
| :--- | :--- |
| **Tasks Evaluated** | `6` |
| **Pass@1 (First-Shot, 0 Retries)** | **`16.7%`** (`1/6`) |
| **Pass@2 (<= 1 Sandboxed UT Repair)** | **`16.7%`** (`1/6`) |
| **Lint-Clean Solved (`0` Clippy/Ruff Warnings)** | **`100.0%`** (`1/1` solved) |
| **Avg Code Quality Score (on Solved)** | **`56.0 / 100`** (Avg Max CC: `5.5`) |
| **Total Tokens (`In` / `Cached` / `Code Out`)** | `129659` (`74868` in, `30482` cached, `54791` out) |
| **Avg Tokens / Task** | **`21610` tokens** |
| **Effective Tokens / Solved Task** | **`129659` tokens** |

#### Per-Task Breakdown

| Lang | Exercise | Pass@1 | Pass@2 | Retries | Tokens (In / Out) | Lint Warns | Max CC | Quality |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `rust` | `accumulate` | - | FAIL | `2` | `4935 / 348` | `0` | `2` | `0.0` |
| `rust` | `acronym` | - | FAIL | `2` | `3248 / 254` | `0` | `1` | `0.0` |
| `rust` | `alphametics` | PASS | PASS | `0` | `1943 / 1508` | `0` | `18` | `56.0` |
| `python` | `affine-cipher` | - | FAIL | `1` | `6275 / 1804` | `0` | `3` | `0.0` |
| `python` | `beer-song` | - | FAIL | `1` | `9208 / 1213` | `0` | `8` | `0.0` |
| `python` | `book-store` | - | FAIL | `2` | `49259 / 49664` | `0` | `1` | `0.0` |

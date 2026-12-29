### Aider Polyglot Benchmark Scorecard (`vllm/chamfer-qwen3-coder-30b-k64-v2`)

| Metric | Value |
| :--- | :--- |
| **Tasks Evaluated** | `6` |
| **Pass@1 (First-Shot, 0 Retries)** | **`16.7%`** (`1/6`) |
| **Pass@2 (<= 1 Sandboxed UT Repair)** | **`16.7%`** (`1/6`) |
| **Lint-Clean Solved (`0` Clippy/Ruff Warnings)** | **`100.0%`** (`1/1` solved) |
| **Avg Code Quality Score (on Solved)** | **`83.0 / 100`** (Avg Max CC: `4.8`) |
| **Total Tokens (`In` / `Cached` / `Code Out`)** | `183196` (`101529` in, `41952` cached, `81667` out) |
| **Avg Tokens / Task** | **`30533` tokens** |
| **Effective Tokens / Solved Task** | **`183196` tokens** |

#### Per-Task Breakdown

| Lang | Exercise | Pass@1 | Pass@2 | Retries | Tokens (In / Out) | Lint Warns | Max CC | Quality |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `rust` | `accumulate` | - | FAIL | `2` | `4948 / 226` | `0` | `2` | `0.0` |
| `rust` | `acronym` | - | FAIL | `2` | `13938 / 13050` | `0` | `1` | `0.0` |
| `rust` | `alphametics` | PASS | PASS | `0` | `1943 / 1314` | `0` | `12` | `83.0` |
| `python` | `affine-cipher` | - | FAIL | `2` | `24111 / 15982` | `2` | `5` | `0.0` |
| `python` | `beer-song` | - | FAIL | `1` | `9179 / 1431` | `0` | `8` | `0.0` |
| `python` | `book-store` | - | FAIL | `2` | `47410 / 49664` | `0` | `1` | `0.0` |

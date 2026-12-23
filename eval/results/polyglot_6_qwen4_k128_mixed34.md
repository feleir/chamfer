### Aider Polyglot Benchmark Scorecard (`vllm/mlx-community/Qwen4-35B-A3B-4bit-text`)

| Metric | Value |
| :--- | :--- |
| **Tasks Evaluated** | `6` |
| **Pass@1 (First-Shot, 0 Retries)** | **`0.0%`** (`0/6`) |
| **Pass@2 (<= 1 Sandboxed UT Repair)** | **`16.7%`** (`1/6`) |
| **Lint-Clean Solved (`0` Clippy/Ruff Warnings)** | **`100.0%`** (`1/1` solved) |
| **Avg Code Quality Score (on Solved)** | **`100.0 / 100`** (Avg Max CC: `7.3`) |
| **Total Tokens (`In` / `Cached` / `Code Out`)** | `168050` (`119397` in, `0` cached, `42408` out) |
| **Avg Tokens / Task** | **`28008` tokens** |
| **Effective Tokens / Solved Task** | **`168050` tokens** |

#### Per-Task Breakdown

| Lang | Exercise | Pass@1 | Pass@2 | Retries | Tokens (In / Out) | Lint Warns | Max CC | Quality |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `rust` | `accumulate` | - | PASS | `2` | `5205 / 1457` | `0` | `2` | `100.0` |
| `rust` | `acronym` | - | FAIL | `2` | `3963 / 1550` | `0` | `2` | `0.0` |
| `rust` | `alphametics` | - | FAIL | `2` | `24812 / 8312` | `0` | `12` | `0.0` |
| `python` | `affine-cipher` | - | FAIL | `2` | `47614 / 19987` | `1` | `5` | `0.0` |
| `python` | `beer-song` | - | FAIL | `1` | `9782 / 973` | `0` | `7` | `0.0` |
| `python` | `book-store` | - | FAIL | `2` | `28021 / 16374` | `3` | `16` | `0.0` |

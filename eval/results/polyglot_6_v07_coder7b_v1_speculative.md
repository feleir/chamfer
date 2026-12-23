### Aider Polyglot Benchmark Scorecard (`vllm/chamfer-qwen2.5-coder-7b-v1`)

| Metric | Value |
| :--- | :--- |
| **Tasks Evaluated** | `6` |
| **Pass@1 (First-Shot, 0 Retries)** | **`0.0%`** (`0/6`) |
| **Pass@2 (<= 1 Sandboxed UT Repair)** | **`0.0%`** (`0/6`) |
| **Lint-Clean Solved (`0` Clippy/Ruff Warnings)** | **`0.0%`** (`0/0` solved) |
| **Avg Code Quality Score (on Solved)** | **`0.0 / 100`** (Avg Max CC: `5.3`) |
| **Total Tokens (`In` / `Cached` / `Code Out`)** | `58064` (`55996` in, `17484` cached, `2068` out) |
| **Avg Tokens / Task** | **`9677` tokens** |
| **Effective Tokens / Solved Task** | **`58064` tokens** |

#### Per-Task Breakdown

| Lang | Exercise | Pass@1 | Pass@2 | Retries | Tokens (In / Out) | Lint Warns | Max CC | Quality |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `rust` | `accumulate` | - | FAIL | `1` | `3049 / 124` | `0` | `2` | `0.0` |
| `rust` | `acronym` | - | FAIL | `1` | `2138 / 201` | `1` | `1` | `0.0` |
| `rust` | `alphametics` | - | FAIL | `2` | `9955 / 459` | `1` | `10` | `0.0` |
| `python` | `affine-cipher` | - | FAIL | `2` | `15174 / 394` | `1` | `4` | `0.0` |
| `python` | `beer-song` | - | FAIL | `2` | `13746 / 552` | `0` | `4` | `0.0` |
| `python` | `book-store` | - | FAIL | `2` | `11934 / 338` | `0` | `11` | `0.0` |

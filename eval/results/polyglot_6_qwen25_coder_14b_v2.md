### Aider Polyglot Benchmark Scorecard (`vllm/chamfer-qwen2.5-coder-14b-v2`)

| Metric | Value |
| :--- | :--- |
| **Tasks Evaluated** | `6` |
| **Pass@1 (First-Shot, 0 Retries)** | **`16.7%`** (`1/6`) |
| **Pass@2 (<= 1 Sandboxed UT Repair)** | **`16.7%`** (`1/6`) |
| **Lint-Clean Solved (`0` Clippy/Ruff Warnings)** | **`0.0%`** (`0/1` solved) |
| **Avg Code Quality Score (on Solved)** | **`94.0 / 100`** (Avg Max CC: `5.0`) |
| **Total Tokens (`In` / `Cached` / `Code Out`)** | `48814` (`45499` in, `14890` cached, `3315` out) |
| **Avg Tokens / Task** | **`8136` tokens** |
| **Effective Tokens / Solved Task** | **`48814` tokens** |

#### Per-Task Breakdown

| Lang | Exercise | Pass@1 | Pass@2 | Retries | Tokens (In / Out) | Lint Warns | Max CC | Quality |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `rust` | `accumulate` | - | FAIL | `2` | `4635 / 252` | `0` | `2` | `0.0` |
| `rust` | `acronym` | - | FAIL | `2` | `3183 / 231` | `0` | `1` | `0.0` |
| `rust` | `alphametics` | - | FAIL | `2` | `8617 / 952` | `2` | `13` | `0.0` |
| `python` | `affine-cipher` | PASS | PASS | `0` | `2775 / 291` | `1` | `3` | `94.0` |
| `python` | `beer-song` | - | FAIL | `2` | `13816 / 657` | `0` | `5` | `0.0` |
| `python` | `book-store` | - | FAIL | `2` | `12473 / 932` | `1` | `6` | `0.0` |

### Aider Polyglot Benchmark Scorecard (`fermion/neutrino-2`)

| Metric | Value |
| :--- | :--- |
| **Tasks Evaluated** | `6` |
| **Pass@1 (First-Shot, 0 Retries)** | **`16.7%`** (`1/6`) |
| **Pass@2 (<= 1 Sandboxed UT Repair)** | **`50.0%`** (`3/6`) |
| **Lint-Clean Solved (`0` Clippy/Ruff Warnings)** | **`66.7%`** (`2/3` solved) |
| **Avg Code Quality Score (on Solved)** | **`93.3 / 100`** (Avg Max CC: `9.0`) |
| **Total Tokens (`In` / `Cached` / `Code Out`)** | `62850` (`53586` in, `3477` cached, `5371` out) |
| **Avg Tokens / Task** | **`10475` tokens** |
| **Effective Tokens / Solved Task** | **`20950` tokens** |

#### Per-Task Breakdown

| Lang | Exercise | Pass@1 | Pass@2 | Retries | Tokens (In / Out) | Lint Warns | Max CC | Quality |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `rust` | `accumulate` | - | PASS | `2` | `6157 / 1113` | `0` | `2` | `100.0` |
| `rust` | `acronym` | - | FAIL | `2` | `4361 / 1325` | `0` | `5` | `0.0` |
| `rust` | `alphametics` | - | FAIL | `2` | `10171 / 3432` | `0` | `18` | `0.0` |
| `python` | `affine-cipher` | PASS | PASS | `0` | `3538 / 387` | `0` | `5` | `100.0` |
| `python` | `beer-song` | - | FAIL | `1` | `10354 / 1018` | `0` | `5` | `0.0` |
| `python` | `book-store` | - | PASS | `1` | `19005 / 1989` | `1` | `19` | `80.0` |

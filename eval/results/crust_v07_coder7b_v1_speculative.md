### CRUST-Bench Multi-File C-to-Safe-Rust Migration Scorecard (`vllm/chamfer-qwen2.5-coder-7b-v1`)

| Metric | Value |
| :--- | :--- |
| **C Repositories Evaluated** | `4` |
| **Compile Pass (`cargo check`)** | **`25.0%`** (`1/4`) |
| **Full Test Suite Pass (`cargo test`)** | **`0.0%`** (`0/4`) |
| **100% Safe Rust Verified (`0 unsafe` + Tests Pass)** | **`0.0%`** (`0/4`) |
| **Peak Single-Wave Input Context (`O(1)` Bounded)** | **`8083` tokens** |
| **Total Cumulative Tokens (Avg / Repo)** | `112527` (**`28132` tok/repo**) |
| **Avg Code Quality Score (on Solved)** | **`0.0 / 100`** |

#### Per-Repository Breakdown

| Repository | Modules | Compile | Tests | `0 unsafe` | Peak Wave In | Total Tok | Clippy Warns | Quality |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `leftpad` | `0/1` | FAIL | FAIL | YES | `2991` | `12718` | `0` | `0.0` |
| `CircularBuffer` | `0/1` | PASS | FAIL | YES | `6480` | `27666` | `6` | `0.0` |
| `bitset` | `0/1` | FAIL | FAIL | YES | `6967` | `29605` | `1` | `0.0` |
| `libbeaufort` | `2/4` | FAIL | FAIL | YES | `8083` | `42538` | `15` | `0.0` |

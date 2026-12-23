### CRUST-Bench Multi-File C-to-Safe-Rust Migration Scorecard (`vllm/chamfer-qwen2.5-coder-14b-mixed34`)

| Metric | Value |
| :--- | :--- |
| **C Repositories Evaluated** | `4` |
| **Compile Pass (`cargo check`)** | **`0.0%`** (`0/4`) |
| **Full Test Suite Pass (`cargo test`)** | **`0.0%`** (`0/4`) |
| **100% Safe Rust Verified (`0 unsafe` + Tests Pass)** | **`0.0%`** (`0/4`) |
| **Peak Single-Wave Input Context (`O(1)` Bounded)** | **`11292` tokens** |
| **Total Cumulative Tokens (Avg / Repo)** | `154548` (**`38637` tok/repo**) |
| **Avg Code Quality Score (on Solved)** | **`0.0 / 100`** |

#### Per-Repository Breakdown

| Repository | Modules | Compile | Tests | `0 unsafe` | Peak Wave In | Total Tok | Clippy Warns | Quality |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `leftpad` | `0/1` | FAIL | FAIL | YES | `2351` | `10027` | `0` | `0.0` |
| `CircularBuffer` | `0/1` | FAIL | FAIL | YES | `11292` | `47766` | `0` | `0.0` |
| `bitset` | `0/1` | FAIL | FAIL | YES | `6648` | `29115` | `1` | `0.0` |
| `libbeaufort` | `0/4` | FAIL | FAIL | YES | `6684` | `67640` | `6` | `0.0` |

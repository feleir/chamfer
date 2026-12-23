### CRUST-Bench Multi-File C-to-Safe-Rust Migration Scorecard (`vllm/chamfer-qwen2.5-coder-14b-v2`)

| Metric | Value |
| :--- | :--- |
| **C Repositories Evaluated** | `4` |
| **Compile Pass (`cargo check`)** | **`25.0%`** (`1/4`) |
| **Full Test Suite Pass (`cargo test`)** | **`0.0%`** (`0/4`) |
| **100% Safe Rust Verified (`0 unsafe` + Tests Pass)** | **`0.0%`** (`0/4`) |
| **Peak Single-Wave Input Context (`O(1)` Bounded)** | **`6971` tokens** |
| **Total Cumulative Tokens (Avg / Repo)** | `100158` (**`25040` tok/repo**) |
| **Avg Code Quality Score (on Solved)** | **`0.0 / 100`** |

#### Per-Repository Breakdown

| Repository | Modules | Compile | Tests | `0 unsafe` | Peak Wave In | Total Tok | Clippy Warns | Quality |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `leftpad` | `0/1` | PASS | FAIL | YES | `2521` | `8554` | `1` | `0.0` |
| `CircularBuffer` | `0/1` | FAIL | FAIL | YES | `6233` | `21272` | `0` | `0.0` |
| `bitset` | `0/1` | FAIL | FAIL | YES | `6810` | `22943` | `1` | `0.0` |
| `libbeaufort` | `2/4` | FAIL | FAIL | YES | `6971` | `47389` | `13` | `0.0` |

### CRUST-Bench Multi-File C-to-Safe-Rust Migration Scorecard (`vllm/chamfer-qwen3-coder-30b-k64-healed`)

| Metric | Value |
| :--- | :--- |
| **C Repositories Evaluated** | `4` |
| **Compile Pass (`cargo check`)** | **`50.0%`** (`2/4`) |
| **Full Test Suite Pass (`cargo test`)** | **`0.0%`** (`0/4`) |
| **100% Safe Rust Verified (`0 unsafe` + Tests Pass)** | **`0.0%`** (`0/4`) |
| **Peak Single-Wave Input Context (`O(1)` Bounded)** | **`9169` tokens** |
| **Total Cumulative Tokens (Avg / Repo)** | `99964` (**`24991` tok/repo**) |
| **Avg Code Quality Score (on Solved)** | **`0.0 / 100`** |

#### Per-Repository Breakdown

| Repository | Modules | Compile | Tests | `0 unsafe` | Peak Wave In | Total Tok | Clippy Warns | Quality |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `leftpad` | `0/1` | PASS | FAIL | YES | `1739` | `4582` | `1` | `0.0` |
| `CircularBuffer` | `0/1` | FAIL | FAIL | YES | `9169` | `34336` | `0` | `0.0` |
| `bitset` | `0/1` | PASS | FAIL | YES | `4034` | `10867` | `9` | `0.0` |
| `libbeaufort` | `1/4` | FAIL | FAIL | YES | `7313` | `50179` | `2` | `0.0` |

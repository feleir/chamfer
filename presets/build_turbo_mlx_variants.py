#!/usr/bin/env python3
"""
Local Apple Silicon MLX Quantizer for Chamfer Assistant Turbo (`Qwen3` Pure GQA).

Converts uploaded BF16 checkpoints (`Feleir/chamfer-assistant-4b-turbo-bf16`,
`Feleir/chamfer-assistant-1.7b-turbo-bf16`) freshly into:
  1. Standard 4-bit MLX (`group_size=64`) — 100% drop-in for `vllm-mlx` / `Chamfer.app`
  2. Optional sensitivity-protected `mixed_3_4` MLX (pure-GQA safe! Protects
     `embed_tokens`/`lm_head`, `down_proj`, `v_proj`/`o_proj`, and boundary layers
     [0, 1, N-2, N-1] at 4-bit while packing interior `gate`/`up`/`q`/`k` to 3-bit,
     cutting 4B size ~2.11 -> ~1.72 GiB for ~22% higher decode tok/s!)

Always patches `eos_token_id: [151645, 151643]` in `config.json` & `generation_config.json`.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any, Dict, Optional

from mlx_lm.convert import convert


def patch_config_compat(target_dir: Path) -> None:
    """Ensures both EOS tokens `[151645, 151643]` and top-level `rope_theta` (for transformers v5 -> mlx_lm)."""
    eos_list = [151645, 151643]
    for fname in ("config.json", "generation_config.json"):
        p = target_dir / fname
        if p.is_file():
            data = json.loads(p.read_text(encoding="utf-8"))
            data["eos_token_id"] = eos_list
            if fname == "config.json" and "rope_theta" not in data:
                rp = data.get("rope_parameters")
                if isinstance(rp, dict) and "rope_theta" in rp:
                    data["rope_theta"] = rp["rope_theta"]
            p.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def make_pure_gqa_mixed34_predicate(num_layers: int):
    """Sensitivity-protected mixed_3_4 predicate tailored for pure-GQA `Qwen3ForCausalLM`."""
    boundary = {0, 1, max(num_layers - 2, 0), max(num_layers - 1, 0)}

    def predicate(path: str, module: Any) -> Any:
        if not hasattr(module, "to_quantized"):
            return False
        if "embed_tokens" in path or "lm_head" in path:
            return {"group_size": 64, "bits": 4}
        if ".layers." in path:
            try:
                layer_idx = int(path.split(".layers.")[1].split(".")[0])
            except Exception:
                layer_idx = -1
            if layer_idx in boundary:
                return {"group_size": 64, "bits": 4}
            if any(k in path for k in ("down_proj", "v_proj", "o_proj")):
                return {"group_size": 64, "bits": 4}
            return {"group_size": 64, "bits": 3}
        return {"group_size": 64, "bits": 4}

    return predicate


def build_variant(
    hf_path: str,
    out_dir: Path,
    mode: str,
    num_layers: int,
    upload_repo: Optional[str] = None,
) -> None:
    if out_dir.exists():
        shutil.rmtree(out_dir)

    src_p = Path(hf_path)
    if src_p.is_dir():
        patch_config_compat(src_p)

    if mode == "q4":
        convert(
            hf_path=hf_path,
            mlx_path=str(out_dir),
            quantize=True,
            q_group_size=64,
            q_bits=4,
            upload_repo=None,
        )
    elif mode == "mixed_3_4":
        convert(
            hf_path=hf_path,
            mlx_path=str(out_dir),
            quantize=True,
            q_group_size=64,
            q_bits=4,
            quant_predicate=make_pure_gqa_mixed34_predicate(num_layers),
            upload_repo=None,
        )
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    patch_config_compat(out_dir)
    size_gib = sum(f.stat().st_size for f in out_dir.glob("*.safetensors")) / (1024**3)
    print(f"[OK] Built {out_dir} ({mode}, {size_gib:.3f} GiB)", flush=True)

    if upload_repo:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(repo_id=upload_repo, repo_type="model", exist_ok=True)
        api.upload_folder(
            folder_path=str(out_dir),
            repo_id=upload_repo,
            repo_type="model",
            commit_message=f"Upload fresh {mode} MLX conversion of {hf_path}",
        )
        print(f"[OK] Uploaded -> https://huggingface.co/{upload_repo}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Convert Chamfer Assistant Turbo BF16 checkpoints to 4-bit & mixed_3_4 MLX")
    ap.add_argument("--hf-path", required=True, help="HF repo or local BF16 dir (e.g. Feleir/chamfer-assistant-4b-turbo-bf16)")
    ap.add_argument("--alias", required=True, help="Output alias under ~/.cache/chamfer/fused/<alias>")
    ap.add_argument("--mode", choices=("q4", "mixed_3_4", "both"), default="both")
    ap.add_argument("--num-layers", type=int, default=36, help="36 for Qwen3-4B-2507, 28 for Qwen3-1.7B")
    ap.add_argument("--upload-q4-repo", default=None)
    ap.add_argument("--upload-m34-repo", default=None)
    args = ap.parse_args()

    base_out = Path.home() / ".cache" / "chamfer" / "fused"
    if args.mode in ("q4", "both"):
        build_variant(args.hf_path, base_out / args.alias, "q4", args.num_layers, args.upload_q4_repo)
    if args.mode in ("mixed_3_4", "both"):
        build_variant(args.hf_path, base_out / f"{args.alias}-m34", "mixed_3_4", args.num_layers, args.upload_m34_repo)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""
Builds a unified, strictly benchmark-disjoint Neutrino-2 RLVR distillation dataset for
dense `Qwen3.5-9B` (`4.69 GiB` 3:1 GatedDeltaNet + native `<think>`):

  1. Coding — `SEARCH/REPLACE` ORPO (`23` compiler/UT-verified Neutrino-2 rescues)
  2. Coding — `whole_file` verified SFT (`28` full files derived directly from Neutrino-2's
     verified Rust `rustc --test` & Python `unittest` patches, matching Chamfer's exact
     `FILE: <path>\\n```\\n...\\n```` contract so Polyglot/small-file mode never conflicts!)
  3. Coding — `<think>`-preserved Turn-1 repair + `NEED_CONTEXT:` ORPO (`36` rows from
     `eval/datasets/chamfer_reasoner_orpo_v2.jsonl`, preserving Qwen3.5's native `<think>`!)
  4. Assistant — Two-sided 1:1 balanced ORPO + verified SFT anchors (`18` positive `<tool_call>`
     ORPO + `18` Neutrino-2-rescued abstention/safety/injection ORPO + `24` balanced SFT anchors)
  5. Unified KL-gated Anchor Replay (`6` coding anchors + `6` assistant anchors = `12` anchors)
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent))
import distill_neutrino2_coding_rlvr as coding_d

SYS_SEARCH_REPLACE_PROD = (
    "You are Chamfer, a software coding agent editing files in this local workspace. Emit ONLY plain-text file edits—no prose, no JSON.\n"
    "If a needed file is missing from context, emit ONLY: NEED_CONTEXT: <path_or_path::symbol>\n"
    "For each edit, write the relative file path on its own line followed immediately by:\n"
    "<<<<<<< SEARCH\n"
    "<only the 3-8 changed lines + 2 context lines; never full file>\n"
    "=======\n"
    "<replacement lines>\n"
    ">>>>>>> REPLACE"
)

SYS_WHOLE_FILE_PROD = (
    "You are Chamfer, a software coding agent editing files in this local workspace. Emit ONLY complete file blocks—no prose, no JSON.\n"
    "If a needed file is missing from context, emit ONLY: NEED_CONTEXT: <path_or_path::symbol>\n"
    "For each modified or created file:\n"
    "FILE: <relative_path>\n"
    "```\n"
    "<full idiomatic file source>\n"
    "```"
)


def main() -> int:
    ap = argparse.ArgumentParser(description="Build unified Neutrino-2 RLVR dataset for Qwen3.5-9B")
    ap.add_argument("--coding-jsonl", default="~/.cache/chamfer/neutrino2_distill_coding_orpo.jsonl")
    ap.add_argument("--assistant-jsonl", default="~/.cache/chamfer/neutrino2_distill_assistant_orpo_twosided.jsonl")
    ap.add_argument("--reasoner-jsonl", default="eval/datasets/chamfer_reasoner_orpo_v2.jsonl")
    ap.add_argument("--coding-anchors", default="presets/lora_anchor_replay.jsonl")
    ap.add_argument("--assistant-anchors", default="~/.cache/chamfer/agent_anchor_replay.jsonl")
    ap.add_argument("--out-jsonl", default="~/.cache/chamfer/neutrino2_distill_qwen35_9b_unified_orpo.jsonl")
    ap.add_argument("--out-anchors", default="~/.cache/chamfer/qwen35_9b_unified_anchor_replay.jsonl")
    args = ap.parse_args()

    rng = random.Random(2026)

    # 1. Load the 36 coding tasks by id
    tasks_by_id = {t["id"]: t for t in coding_d.build_coding_rlvr_tasks()}

    # 2. Deduplicate Neutrino-2 verified coding rows (23 ORPO + 5 SFT = 28 unique tasks)
    coding_raw = [
        json.loads(l)
        for l in Path(args.coding_jsonl).expanduser().read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    seen_coding_ids = set()
    sr_orpo_rows: List[Dict[str, Any]] = []
    wf_sft_rows: List[Dict[str, Any]] = []

    for row in coding_raw:
        src = row.get("source", "")
        tid = row.get("id")
        if not src.startswith("neutrino2_coding_") or not tid or tid in seen_coding_ids:
            continue
        task = tasks_by_id.get(tid)
        if not task:
            continue
        seen_coding_ids.add(tid)

        user_prompt = coding_d.make_user_prompt(task)
        chosen_sr = row["chosen"]
        patched, status, _ = coding_d.apply_search_replace(task["starter"], chosen_sr)
        if patched is None:
            raise RuntimeError(f"Verified Neutrino-2 patch failed to apply for {tid}: {status}")

        # (A) SEARCH/REPLACE ORPO row (when we have a real Student failure)
        if row.get("rejected"):
            sr_orpo_rows.append({
                "id": f"{tid}_sr",
                "source": "neutrino2_coding_sr_orpo",
                "prompt_messages": [
                    {"role": "system", "content": SYS_SEARCH_REPLACE_PROD},
                    {"role": "user", "content": user_prompt},
                ],
                "chosen": chosen_sr,
                "rejected": row["rejected"],
            })

        # (B) Matching verified whole_file SFT row (prevents whole_file vs SEARCH/REPLACE conflict!)
        wf_chosen = f"FILE: {task['path']}\n```\n{patched.rstrip()}\n```"
        wf_sft_rows.append({
            "id": f"{tid}_wf",
            "source": "neutrino2_coding_wf_verified_sft",
            "prompt_messages": [
                {"role": "system", "content": SYS_WHOLE_FILE_PROD},
                {"role": "user", "content": user_prompt},
            ],
            "chosen": wf_chosen,
        })

    # 3. Sample 36 verified `<think>`-preserved Turn-1 repair / C->Rust / NEED_CONTEXT ORPO rows
    reasoner_raw = [
        json.loads(l)
        for l in Path(args.reasoner_jsonl).read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    think_pool = [r for r in reasoner_raw if "<think>" in (r.get("chosen") or "") and "</think>" in (r.get("chosen") or "")]
    rng.shuffle(think_pool)
    think_rows: List[Dict[str, Any]] = []
    for idx, r in enumerate(think_pool[:36]):
        think_rows.append({
            "id": f"reasoner_think_{idx:03d}",
            "source": "chamfer_reasoner_think_orpo",
            "prompt_messages": r["prompt_messages"],
            "chosen": r["chosen"],
            "rejected": r.get("rejected"),
        })

    # 4. Balanced Assistant RLVR rows from Neutrino-2 (18 pos-tool ORPO + 18 Neutrino-2 rescued ORPO + 24 balanced SFT)
    asst_raw = [
        json.loads(l)
        for l in Path(args.assistant_jsonl).expanduser().read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    asst_pos_orpo = [r for r in asst_raw if r.get("source") == "when2call_train_pos_orpo"]
    asst_neg_orpo = [r for r in asst_raw if r.get("source") == "neutrino2_onpolicy_rlvr_orpo"]
    asst_sft_tc = [r for r in asst_raw if r.get("source") == "neutrino2_verified_sft_anchor" and "<tool_call>" in (r.get("chosen") or "")]
    asst_sft_txt = [r for r in asst_raw if r.get("source") == "neutrino2_verified_sft_anchor" and "<tool_call>" not in (r.get("chosen") or "")]
    rng.shuffle(asst_sft_tc)
    rng.shuffle(asst_sft_txt)
    asst_sft_balanced = asst_sft_tc[:12] + asst_sft_txt[:12]

    combined = sr_orpo_rows + wf_sft_rows + think_rows + asst_pos_orpo + asst_neg_orpo + asst_sft_balanced
    rng.shuffle(combined)

    out_p = Path(args.out_jsonl).expanduser()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in combined) + "\n", encoding="utf-8")

    # 5. Unified KL-gated anchor replay (coding + assistant)
    anchors: List[Dict[str, Any]] = []
    for apath in (Path(args.coding_anchors), Path(args.assistant_anchors).expanduser()):
        if apath.is_file():
            for line in apath.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    anchors.append(json.loads(line))
    anc_p = Path(args.out_anchors).expanduser()
    anc_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in anchors) + "\n", encoding="utf-8")

    counts = Counter(r.get("source", "unknown") for r in combined)
    n_orpo = sum(1 for r in combined if r.get("rejected"))
    n_sft = len(combined) - n_orpo
    n_think = sum(1 for r in combined if "<think>" in (r.get("chosen") or ""))
    print(json.dumps({
        "dataset_path": str(out_p),
        "anchor_path": str(anc_p),
        "total_rows": len(combined),
        "orpo_rows": n_orpo,
        "sft_rows": n_sft,
        "explicit_think_rows": n_think,
        "unified_anchors": len(anchors),
        "by_source": dict(counts),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

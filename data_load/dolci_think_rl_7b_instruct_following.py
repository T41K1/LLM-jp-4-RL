"""Filter allenai/Dolci-Think-RL-7B for instruction-following rows.

Source dataset:
    allenai/Dolci-Think-RL-7B  (train split, ~102k rows, 4 GB)
    - Mixes math / coding / instruction-following / general chat
    - Filter key: row["dataset"] is a list like ["ifeval"]

Output schema (verl準拠):
    data_source: str
    prompt:       list[{"role": "user", "content": str}]
    ability:      "instruction_following"
    reward_model: {"style": "rule", "ground_truth": str}
    extra_info:   {split, index, custom_id, original_dataset, passrate, ...}

Usage:
    uv run python data_load/dolci_think_rl_7b_instruct_following.py
    uv run python data_load/dolci_think_rl_7b_instruct_following.py \
        --save_dir data/Dolci-Think-RL-7B-instruct-following
    uv run python data_load/dolci_think_rl_7b_instruct_following.py \
        --save_dir data/Dolci-Think-RL-7B-instruct-following --val_ratio 0.1
"""

import argparse
import ast
import json
import os

import datasets

DATA_SOURCE = "allenai/Dolci-Think-RL-7B"

# prompt フィールド先頭に付いている "user: " プレフィックスを取り除く用
USER_PREFIX = "user: "


def _as_list(value):
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def is_instruction_following(example) -> bool:
    ds = example.get("dataset")
    dataset_source = str(example.get("dataset_source") or "")
    return "ifeval" in _as_list(ds) or "IF_multi_constraints" in dataset_source


def normalize_ground_truth(ground_truth) -> str:
    """Keep IF verifier specs as a JSON string when possible."""
    if isinstance(ground_truth, list):
        ground_truth = ground_truth[0] if ground_truth else ""

    if not isinstance(ground_truth, str):
        return json.dumps(ground_truth, ensure_ascii=False)

    try:
        parsed = ast.literal_eval(ground_truth)
    except (SyntaxError, ValueError):
        return ground_truth

    return json.dumps(parsed, ensure_ascii=False)


def build_row(example, idx, split):
    prompt_str = example["prompt"]
    if prompt_str.startswith(USER_PREFIX):
        prompt_str = prompt_str[len(USER_PREFIX):]

    # IF の ground_truth は正解文ではなく、制約 verifier の仕様。
    gt = normalize_ground_truth(example.get("ground_truth"))

    return {
        "data_source": DATA_SOURCE,
        "prompt": [{"role": "user", "content": prompt_str}],
        "ability": "instruction_following",
        "reward_model": {"style": "rule", "ground_truth": gt},
        "extra_info": {
            "split": split,
            "index": idx,
            "custom_id": str(example.get("custom_id") or ""),
            "original_dataset": str(example.get("original_dataset") or ""),
            "dataset_source": str(example.get("dataset_source") or ""),
            "key": str(example.get("key") or ""),
            "constraint_type": str(example.get("constraint_type") or ""),
            "constraint": str(example.get("constraint") or ""),
            "passrate": float(example["passrate"]) if example.get("passrate") is not None else -1.0,
            "total_rollouts": int(example["total_rollouts"]) if example.get("total_rollouts") is not None else -1,
            "total_correct_rollouts": (
                float(example["total_correct_rollouts"])
                if example.get("total_correct_rollouts") is not None
                else -1.0
            ),
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--save_dir", default="data/Dolci-Think-RL-7B-instruct-following")
    parser.add_argument("--train_out_name", default="train.parquet",
                        help="Train output filename")
    parser.add_argument("--val_out_name", default="val.parquet",
                        help="Validation output filename")
    parser.add_argument("--out_name", default=None,
                        help="Deprecated alias for --train_out_name")
    parser.add_argument("--val_ratio", type=float, default=0.1,
                        help="Validation ratio after IF filtering. Set 0 to disable split.")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for train/val split")
    parser.add_argument("--num_proc", type=int, default=8,
                        help="filter/map の並列プロセス数")
    args = parser.parse_args()
    if args.out_name is not None:
        args.train_out_name = args.out_name
    if not 0.0 <= args.val_ratio < 1.0:
        raise ValueError(f"--val_ratio must be in [0, 1), got {args.val_ratio}")

    save_dir = os.path.expanduser(args.save_dir)
    os.makedirs(save_dir, exist_ok=True)

    print(f"Loading {DATA_SOURCE}...")
    ds = datasets.load_dataset(DATA_SOURCE)
    split = "train"
    print(f"  original: {len(ds[split])} rows")

    # Precise Instruction Following 相当の IF/RLVR 行だけ抽出
    if_ds = ds[split].filter(is_instruction_following, num_proc=args.num_proc)
    print(f"  after instruction-following filter: {len(if_ds)} rows")

    if args.val_ratio > 0:
        split_ds = if_ds.train_test_split(
            test_size=args.val_ratio,
            seed=args.seed,
            shuffle=True,
        )
        raw_splits = {"train": split_ds["train"], "val": split_ds["test"]}
    else:
        raw_splits = {"train": if_ds}

    # verl 形式に整形 + 巨大な input_ids / outputs カラムは drop
    formatted = {}
    for out_split, raw_ds in raw_splits.items():
        formatted[out_split] = raw_ds.map(
            lambda ex, idx, out_split=out_split: build_row(ex, idx, out_split),
            with_indices=True,
            remove_columns=raw_ds.column_names,
            num_proc=args.num_proc,
        )

    train_path = os.path.join(save_dir, args.train_out_name)
    formatted["train"].to_parquet(train_path)
    print(f"  {len(formatted['train'])} rows -> {train_path}")
    if "val" in formatted:
        val_path = os.path.join(save_dir, args.val_out_name)
        formatted["val"].to_parquet(val_path)
        print(f"  {len(formatted['val'])} rows -> {val_path}")


if __name__ == "__main__":
    main()

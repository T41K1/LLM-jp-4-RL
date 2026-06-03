"""
Preprocess google/IFEval into verl parquet format.

Schema per row:
    data_source: str
    prompt:       list[{"role": "user", "content": str}]
    ability:      "instruction_following"
    reward_model: {"style": "rule", "ground_truth": str}
    extra_info:   {"split", "index", "key", "instruction_ids", "num_constraints"}

Usage:
    uv run python data_load/ifeval.py --save_dir data/IFEval
"""

import argparse
import json
import os

import datasets

DATA_SOURCE = "google/IFEval"


def _drop_none(value):
    """Remove None values from nested kwargs for compact verifier specs."""
    if isinstance(value, dict):
        return {k: _drop_none(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [_drop_none(v) for v in value]
    return value


def build_row(example, idx, split):
    instruction_ids = list(example["instruction_id_list"])
    kwargs = _drop_none(example["kwargs"])
    ground_truth = json.dumps(
        [{"instruction_id": instruction_ids, "kwargs": kwargs}],
        ensure_ascii=False,
    )

    return {
        "data_source": DATA_SOURCE,
        "prompt": [{"role": "user", "content": example["prompt"]}],
        "ability": "instruction_following",
        "reward_model": {"style": "rule", "ground_truth": ground_truth},
        "extra_info": {
            "split": split,
            "index": idx,
            "key": str(example["key"]),
            "instruction_ids": instruction_ids,
            "num_constraints": len(instruction_ids),
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--save_dir", default="data/IFEval")
    parser.add_argument(
        "--out_name",
        default="test.parquet",
        help="Output filename (val用途なのでtest.parquet既定)",
    )
    args = parser.parse_args()

    save_dir = os.path.expanduser(args.save_dir)
    os.makedirs(save_dir, exist_ok=True)

    print(f"Loading {DATA_SOURCE}...")
    ds = datasets.load_dataset(DATA_SOURCE)
    split = "train"  # google/IFEval provides only 'train' (evaluation prompts)

    formatted = ds[split].map(
        lambda ex, idx: build_row(ex, idx, split),
        with_indices=True,
        remove_columns=ds[split].column_names,
    )

    out_path = os.path.join(save_dir, args.out_name)
    formatted.to_parquet(out_path)
    print(f"  {len(formatted)} rows -> {out_path}")


if __name__ == "__main__":
    main()

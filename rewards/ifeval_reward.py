"""Custom reward function for instruction-following GRPO training with verl.

Usage in training script:
    reward.custom_reward_function.path="rewards/ifeval_reward.py" \
    reward.custom_reward_function.name="compute_score"
"""

from __future__ import annotations

import json
from typing import Any

from rewards.ifeval_verifier import verify_instruction_following


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: Any,
    extra_info: dict | None = None,
    score_scale: float = 10.0,
    **kwargs,
) -> dict:
    """Compute scaled reward for IF/RLVR constraints.

    The unscaled verifier score is the fraction of satisfied constraints.  The
    returned ``score`` is scaled to match the existing math reward convention.
    """
    res = verify_instruction_following(solution_str, ground_truth)
    failed = [item.instruction_id for item in res.constraints if not item.ok]
    errors = {
        item.instruction_id: item.error
        for item in res.constraints
        if item.error is not None
    }
    return {
        "score": res.score * score_scale,
        "acc": res.ok,
        "constraint_score": res.score,
        "satisfied_constraints": res.satisfied,
        "total_constraints": res.total,
        "failed_constraints": ",".join(failed),
        "constraint_errors": json.dumps(errors, ensure_ascii=False, sort_keys=True) if errors else "",
        "method": "ifeval",
        "data_source": data_source,
    }

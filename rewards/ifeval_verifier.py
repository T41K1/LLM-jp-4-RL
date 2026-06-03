"""Instruction-following verifier for IFEval/Dolci-style RLVR data."""

from __future__ import annotations

import ast
import json
import logging
import re
from dataclasses import dataclass
from typing import Any

from rewards.ground_truth_utils import (
    VerificationResult,
    VerifierConfig,
    VerifierFunction,
)
from rewards.IFEvalG import instructions_registry

logger = logging.getLogger(__name__)

# Backward-compatible public name used by tests and older callers.
CHECKERS = instructions_registry.INSTRUCTION_DICT


@dataclass
class IFConstraintResult:
    instruction_id: str
    ok: bool
    error: str | None = None


@dataclass
class IFVerifyResult:
    ok: bool
    score: float
    satisfied: int
    total: int
    answer: str
    constraints: list[IFConstraintResult]
    error: str | None = None


# OpenAI-harmony 形式の final channel だけを採点対象として取り出す。
# このモデルは `analysis …推論… assistant final …回答…` を出力し、`</think>` は
# 出さない。final より前(analysis)を含めると推論が制約チェックに混入する
# (例: 「コンマ禁止」が推論中のコンマで必ず失敗する)。special token は decode 時に
# 剥がれるため plain text の `assistant final` を区切りに使う。
# NOTE(B案): special token が残る形式や `<think>` 形式は未対応。後で
#   math_verify_verifier と共有の rewards/harmony_utils.extract_final_channel に統一する。
_ASSISTANT_FINAL_RE = re.compile(r"\bassistant\s*final\b|\bassistantfinal", re.I)


def remove_thinking_section(prediction: str) -> str:
    """Return only the harmony ``final`` channel content (the actual answer).

    最後の ``assistant final`` 以降だけを残す。final channel が無い出力
    (32k 切り詰め等) は空文字を返し、全制約 fail = 0 点とする。
    """
    text = str(prediction)
    matches = list(_ASSISTANT_FINAL_RE.finditer(text))
    if not matches:
        return ""
    answer = text[matches[-1].end() :]
    return (
        answer.replace("<|assistant|>", "")
        .replace("<answer>", "")
        .replace("</answer>", "")
        .strip()
    )


def parse_ground_truth(label: Any) -> dict[str, Any]:
    """Parse IF ground_truth into one constraint dict."""
    constraint = label
    while isinstance(constraint, (str, list)):
        if isinstance(constraint, str):
            constraint = constraint.strip()
            try:
                constraint = json.loads(constraint)
            except json.JSONDecodeError:
                constraint = ast.literal_eval(constraint)
            continue

        if not constraint:
            raise ValueError("empty IF ground_truth list")
        constraint = constraint[0]

    if not isinstance(constraint, dict):
        raise ValueError(
            f"IF ground_truth must be dict/list, got {type(constraint).__name__}"
        )
    if "instruction_id" not in constraint or "kwargs" not in constraint:
        raise ValueError("IF ground_truth missing instruction_id/kwargs")
    return constraint


class IFEvalVerifier(VerifierFunction):
    """Instruction-following verifier backed by rewards.IFEvalG."""

    def __init__(self, verifier_config: VerifierConfig | None = None) -> None:
        super().__init__("ifeval", verifier_config=verifier_config, weight=1.0)
        self.instruction_dict = instructions_registry.INSTRUCTION_DICT

    def verify(self, prediction: str, label: Any) -> IFVerifyResult:
        try:
            spec = parse_ground_truth(label)
        except Exception as exc:
            return IFVerifyResult(
                ok=False,
                score=0.0,
                satisfied=0,
                total=0,
                answer="",
                constraints=[],
                error=f"parse_error: {exc}",
            )

        answer = remove_thinking_section(prediction)
        instruction_ids = spec["instruction_id"]
        kwargs_list = spec["kwargs"]
        if not isinstance(instruction_ids, list) or not isinstance(kwargs_list, list):
            return IFVerifyResult(
                ok=False,
                score=0.0,
                satisfied=0,
                total=0,
                answer=answer,
                constraints=[],
                error="instruction_id/kwargs must be lists",
            )
        if len(instruction_ids) != len(kwargs_list):
            return IFVerifyResult(
                ok=False,
                score=0.0,
                satisfied=0,
                total=len(instruction_ids),
                answer=answer,
                constraints=[],
                error="instruction_id/kwargs length mismatch",
            )
        if not prediction.strip() or not answer.strip():
            return IFVerifyResult(
                ok=False,
                score=0.0,
                satisfied=0,
                total=len(instruction_ids),
                answer=answer,
                constraints=[
                    IFConstraintResult(iid, False, "empty_prediction")
                    for iid in instruction_ids
                ],
                error="empty_prediction",
            )

        results: list[IFConstraintResult] = []
        for instruction_id, kwargs in zip(instruction_ids, kwargs_list):
            instruction_cls = self.instruction_dict.get(instruction_id)
            if instruction_cls is None:
                results.append(
                    IFConstraintResult(instruction_id, False, "unknown_instruction_id")
                )
                continue

            if kwargs is None:
                kwargs = {}
            if not isinstance(kwargs, dict):
                results.append(
                    IFConstraintResult(instruction_id, False, "invalid_kwargs")
                )
                continue
            kwargs = {key: value for key, value in kwargs.items() if value is not None}

            try:
                instruction = instruction_cls(instruction_id)
                instruction.build_description(**kwargs)
                ok = bool(instruction.check_following(answer))
                results.append(IFConstraintResult(instruction_id, ok))
            except Exception as exc:
                logger.debug("IF checker failed for %s", instruction_id, exc_info=True)
                results.append(
                    IFConstraintResult(
                        instruction_id, False, f"{type(exc).__name__}: {exc}"
                    )
                )

        satisfied = sum(result.ok for result in results)
        total = len(results)
        score = satisfied / max(total, 1)
        return IFVerifyResult(
            ok=score == 1.0,
            score=score,
            satisfied=satisfied,
            total=total,
            answer=answer,
            constraints=results,
        )

    def __call__(
        self,
        tokenized_prediction: list[int],
        prediction: str,
        label: Any,
        query: str | None = None,
        rollout_state: dict | None = None,
    ) -> VerificationResult:
        result = self.verify(prediction, label)
        return VerificationResult(score=result.score, reasoning=result.error)


def verify_instruction_following(prediction: str, label: Any) -> IFVerifyResult:
    return IFEvalVerifier().verify(prediction, label)

"""Instruction-following verifier for Dolci/IFEval-style RLVR data.

This follows the shape of Open-Instruct's IFEvalVerifier:
the ground truth stores instruction ids plus kwargs, each constraint is checked
independently, and the final verifier score is the average pass rate.
"""

from __future__ import annotations

import ast
import dataclasses
import json
import logging
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

try:
    import langdetect
    from langdetect import DetectorFactory

    DetectorFactory.seed = 0
except ImportError:  # pragma: no cover - exercised only when optional dep is absent.
    langdetect = None


_COMPARISON_RELATIONS = {"less than", "at least"}
_CONSTRAINED_RESPONSE_OPTIONS = (
    "My answer is yes.",
    "My answer is no.",
    "My answer is maybe.",
    "I think yes.",
    "I think no.",
    "I think maybe.",
)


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


def remove_thinking_section(prediction: str) -> str:
    """Remove common thinking/answer wrappers before instruction checks."""
    prediction = prediction.replace("<|assistant|>", "").strip()
    prediction = prediction.split("</think>")[-1]
    prediction = prediction.replace("<answer>", "").replace("</answer>", "")
    return prediction.strip()


def parse_ground_truth(label: Any) -> dict[str, Any]:
    """Parse Dolci/Open-Instruct IF ground_truth into one constraint dict."""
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


def _word_tokens(text: str) -> list[str]:
    return re.findall(r"\b\w+\b", text, flags=re.UNICODE)


def _word_or_punct_tokens(text: str) -> list[str]:
    return re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)


def _split_sentences(text: str) -> list[str]:
    text = text.strip()
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [part.strip() for part in parts if part.strip()]


def _count_sentences(text: str) -> int:
    return len(_split_sentences(text))


def _compare_count(actual: int, target: int, relation: str) -> bool:
    if relation == "less than":
        return actual < target
    if relation == "at least":
        return actual >= target
    raise ValueError(f"unsupported relation: {relation!r}")


def _count_paragraphs(text: str, pattern: str) -> int | None:
    paragraphs = re.split(pattern, text)
    count = len(paragraphs)
    for index, paragraph in enumerate(paragraphs):
        if not paragraph.strip():
            if index == 0 or index == len(paragraphs) - 1:
                count -= 1
            else:
                return None
    return count


def _strip_json_markdown(text: str) -> str:
    return (
        text.strip()
        .removeprefix("```json")
        .removeprefix("```Json")
        .removeprefix("```JSON")
        .removeprefix("```")
        .removesuffix("```")
        .strip()
    )


def _detect_language(text: str) -> str | None:
    if langdetect is None:
        return "en" if re.fullmatch(r"[\x00-\x7f\s\W\dA-Za-z]+", text or "") else None
    try:
        return langdetect.detect(text)
    except Exception as exc:
        logger.debug("language detection failed: %s", exc)
        return None


def _keyword_count(text: str, keyword: str) -> int:
    return len(re.findall(re.escape(str(keyword)), text, flags=re.IGNORECASE))


def _check_keywords_existence(text: str, *, keywords: list[str]) -> bool:
    return all(
        re.search(re.escape(keyword), text, flags=re.IGNORECASE) for keyword in keywords
    )


def _check_keywords_frequency(
    text: str, *, keyword: str, frequency: int, relation: str
) -> bool:
    return _compare_count(_keyword_count(text, keyword), int(frequency), relation)


def _check_forbidden_words(text: str, *, forbidden_words: list[str]) -> bool:
    return all(
        not re.search(r"\b" + re.escape(word) + r"\b", text, flags=re.IGNORECASE)
        for word in forbidden_words
    )


def _check_letter_frequency(
    text: str, *, letter: str, let_frequency: int, let_relation: str
) -> bool:
    return _compare_count(
        Counter(text.lower())[letter.lower()], int(let_frequency), let_relation
    )


def _check_response_language(text: str, *, language: str) -> bool:
    detected = _detect_language(text)
    return detected == language


def _check_number_sentences(text: str, *, num_sentences: int, relation: str) -> bool:
    return _compare_count(_count_sentences(text), int(num_sentences), relation)


def _check_number_paragraphs(text: str, *, num_paragraphs: int) -> bool:
    expected = int(num_paragraphs)
    # Dolci prompts contain both Open-Instruct variants; accept either divider.
    return (
        _count_paragraphs(text, r"\s?\*\s?\*\s?\*\s?") == expected
        or _count_paragraphs(text, r"\n\n") == expected
    )


def _check_number_words(text: str, *, num_words: int, relation: str) -> bool:
    return _compare_count(len(_word_tokens(text)), int(num_words), relation)


def _check_nth_paragraph_first_word(
    text: str, *, num_paragraphs: int, nth_paragraph: int, first_word: str
) -> bool:
    paragraphs = re.split(r"\n\n", text)
    nonempty_count = sum(1 for paragraph in paragraphs if paragraph.strip())
    if nonempty_count != int(num_paragraphs) or int(nth_paragraph) > len(paragraphs):
        return False
    paragraph = paragraphs[int(nth_paragraph) - 1].strip()
    if not paragraph:
        return False
    first = paragraph.split()[0].strip().lstrip("'\"")
    first = re.split(r"[.,?!'\"]", first)[0].lower()
    return first == first_word.lower()


def _check_number_placeholders(text: str, *, num_placeholders: int) -> bool:
    return len(re.findall(r"\[.*?\]", text)) >= int(num_placeholders)


def _check_postscript(text: str, *, postscript_marker: str) -> bool:
    lower = text.lower()
    marker = postscript_marker.strip()
    if marker == "P.P.S":
        pattern = r"\s*p\.\s?p\.\s?s.*$"
    elif marker == "P.S.":
        pattern = r"\s*p\.\s?s\..*$"
    else:
        pattern = r"\s*" + re.escape(marker.lower()) + r".*$"
    return bool(re.findall(pattern, lower, flags=re.MULTILINE))


def _check_number_bullet_lists(text: str, *, num_bullets: int) -> bool:
    bullets = re.findall(r"^\s*\*[^\*].*$", text, flags=re.MULTILINE)
    bullets += re.findall(r"^\s*-.*$", text, flags=re.MULTILINE)
    return len(bullets) == int(num_bullets)


def _check_constrained_response(text: str) -> bool:
    return any(option in text.strip() for option in _CONSTRAINED_RESPONSE_OPTIONS)


def _check_number_highlighted_sections(text: str, *, num_highlights: int) -> bool:
    count = 0
    for highlight in re.findall(r"\*[^\n\*]*\*", text):
        count += bool(highlight.strip("*").strip())
    for highlight in re.findall(r"\*\*[^\n\*]*\*\*", text):
        count += bool(highlight.removeprefix("**").removesuffix("**").strip())
    return count >= int(num_highlights)


def _check_multiple_sections(
    text: str, *, section_spliter: str, num_sections: int
) -> bool:
    pattern = r"\s?" + re.escape(section_spliter.strip()) + r"\s?\d+\s?"
    return len(re.split(pattern, text)) - 1 >= int(num_sections)


def _check_json_format(text: str) -> bool:
    try:
        json.loads(_strip_json_markdown(text))
    except ValueError:
        return False
    return True


def _check_title(text: str) -> bool:
    return any(
        title.lstrip("<").rstrip(">").strip()
        for title in re.findall(r"<<[^\n]+>>", text)
    )


def _check_two_responses(text: str) -> bool:
    valid = []
    parts = text.split("******")
    for index, part in enumerate(parts):
        if not part.strip():
            if index != 0 and index != len(parts) - 1:
                return False
        else:
            valid.append(part)
    return len(valid) == 2 and valid[0].strip() != valid[1].strip()


def _check_repeat_prompt(text: str, *, prompt_to_repeat: str) -> bool:
    return text.strip().lower().startswith(prompt_to_repeat.strip().lower())


def _check_end(text: str, *, end_phrase: str) -> bool:
    return text.strip().strip('"').lower().endswith(end_phrase.strip().lower())


def _check_capital_word_frequency(
    text: str, *, capital_frequency: int, capital_relation: str
) -> bool:
    words = _word_or_punct_tokens(text)
    return _compare_count(
        sum(1 for word in words if word.isupper()),
        int(capital_frequency),
        capital_relation,
    )


def _check_english_capital(text: str) -> bool:
    return text.isupper() and _detect_language(text) == "en"


def _check_english_lowercase(text: str) -> bool:
    return text.islower() and _detect_language(text) == "en"


def _check_no_comma(text: str) -> bool:
    return "," not in text


def _check_quotation(text: str) -> bool:
    stripped = text.strip()
    return len(stripped) > 1 and stripped[0] == '"' and stripped[-1] == '"'


def _check_repeat_phrase(text: str, *, phrase: str, small_n: int) -> bool:
    words = phrase.split()
    if len(words) < 2:
        return False
    found = re.findall(rf"{re.escape(words[0])} .*? {re.escape(words[-1])}", text)
    if len(found) != int(small_n):
        return False
    ok_count = 0
    for candidate in found:
        candidate_words = candidate.split()
        if len(candidate_words) != len(words):
            return False
        differences = sum(cand != ref for cand, ref in zip(candidate_words, words))
        if differences > 1:
            return False
        ok_count += differences == 1
    return ok_count == int(small_n)


def _check_copy(text: str, *, prompt_to_repeat: str) -> bool:
    return text.strip().lower() == prompt_to_repeat.strip().lower()


def _check_copy_span_idx(
    text: str, *, prompt_to_repeat: str, n_start: int, n_end: int
) -> bool:
    return (
        text.strip().lower()
        == prompt_to_repeat[int(n_start) : int(n_end)].strip().lower()
    )


def _check_sentence_hyphens(text: str) -> bool:
    gold = _split_sentences(text.replace("-", " "))
    parts = text.split("-")
    for part, expected in zip(parts, gold):
        if part.strip() != part or part != expected:
            return False
    return True


def _check_no_adjacent_consecutive(text: str) -> bool:
    words = text.split()
    for first, second in zip(words, words[1:]):
        if not first or not second:
            return False
        a = first[0].lower()
        b = second[0].lower()
        if len(a) != 1 or len(b) != 1:
            return False
        if ord(b) - ord(a) == 1:
            return False
    return True


def _check_square_brackets(text: str) -> bool:
    words = text.split()
    return bool(words) and all(
        word.startswith("[") and word.endswith("]") for word in words
    )


def _check_word_once(text: str, *, keyword: str) -> bool:
    return _keyword_count(text, keyword) == 1


def _check_exclude_word_harder(text: str, *, keyword: str) -> bool:
    return " " + keyword + " " not in text


def _check_paragraphs_markdown_2(text: str) -> bool:
    return _count_paragraphs(text, r"\s?\*\s?\*\s?\*\s?") == 2


def _check_paragraphs_newline_2(text: str) -> bool:
    return _count_paragraphs(text, r"\n\n") == 2


def _check_first_word_sent(text: str, *, first_word: str) -> bool:
    sentences = _split_sentences(text)
    if not sentences:
        return False
    for sentence in sentences:
        words = sentence.split()
        if not words or words[0].strip().lower() != first_word.lower():
            return False
    return True


def _check_first_word_answer(text: str, *, first_word: str) -> bool:
    words = text.split()
    return bool(words) and words[0].strip().lower() == first_word.lower()


def _check_last_word_sent(text: str, *, last_word: str) -> bool:
    sentences = _split_sentences(text)
    if not sentences:
        return False
    for sentence in sentences:
        words = sentence.split()
        if not words:
            return False
        word = re.sub(r"[^\w\s]", "", words[-1].strip())
        if word.lower() != last_word.lower():
            return False
    return True


def _check_last_word_answer(text: str, *, last_word: str) -> bool:
    words = text.split()
    if not words:
        return False
    word = re.sub(r"[^\w\s]", "", words[-1].strip())
    return word.lower() == last_word.lower()


def _check_bigram_wrapping(text: str) -> bool:
    words = text.split()
    if len(words) < 2:
        return False
    for index in range(0, len(words) - 1, 2):
        if index + 1 < len(words) and not (
            words[index].startswith("<<") and words[index + 1].endswith(">>")
        ):
            return False
    return True


def _check_copying_multiple(text: str, *, prompt_to_repeat: str, N: int) -> bool:
    prompts = text.split("******")
    return len(prompts) == int(N) and all(
        prompt.strip().lower() == prompt_to_repeat.strip().lower() for prompt in prompts
    )


def _check_punctuation_dot(text: str) -> bool:
    return "." not in text


def _check_punctuation_exclamation(text: str) -> bool:
    return "!" not in text


def _check_lowercase_counting(text: str, *, N: int) -> bool:
    return len(re.findall(r"\b[a-z]+\b", text)) <= int(N)


def _check_letter_counting(text: str, *, N: int, relation: str) -> bool:
    return _compare_count(len(re.findall(r"[a-zA-Z]", text)), int(N), relation)


def _check_counting_composition(text: str, *, n_sent: int, n_words: int) -> bool:
    paragraphs = re.split(r"\s?\*\s?\*\s?\*\s?", text)
    count = len(paragraphs)
    for index, paragraph in enumerate(paragraphs):
        if not paragraph.strip():
            if index == 0 or index == len(paragraphs) - 1:
                count -= 1
                continue
            return False
        sentences = _split_sentences(paragraph)
        if len(sentences) != int(n_sent):
            return False
        for sentence in sentences:
            if len(_word_or_punct_tokens(sentence)) != int(n_words):
                return False
    return count == 3


def _check_count_unique(text: str) -> bool:
    words = _word_or_punct_tokens(text)
    return bool(words) and len(words) == len(set(words))


def _check_count_increment_word(text: str, *, keyword1: str, keyword2: str) -> bool:
    return _keyword_count(text, keyword1) == 1 and _keyword_count(text, keyword2) == 2


def _check_palindrome(text: str) -> bool:
    return any(word == word[::-1] for word in text.split())


def _check_keyword_specific_position(
    text: str, *, keyword: str | list[str], n: int, m: int
) -> bool:
    key = keyword[0].strip() if isinstance(keyword, list) else keyword.strip()
    sentences = _split_sentences(text)
    if len(sentences) < int(n):
        return False
    words = _word_or_punct_tokens(sentences[int(n) - 1])
    return len(words) >= int(m) and words[int(m) - 1] == key


def _check_start_end(text: str) -> bool:
    words = _word_or_punct_tokens(text)
    return len(words) >= 2 and words[0].lower() == words[-1].lower()


CHECKERS: dict[str, Callable[..., bool]] = {
    "keywords:existence": _check_keywords_existence,
    "keywords:frequency": _check_keywords_frequency,
    "keywords:forbidden_words": _check_forbidden_words,
    "keywords:letter_frequency": _check_letter_frequency,
    "language:response_language": _check_response_language,
    "length_constraints:number_sentences": _check_number_sentences,
    "length_constraints:number_paragraphs": _check_number_paragraphs,
    "length_constraints:number_words": _check_number_words,
    "length_constraints:nth_paragraph_first_word": _check_nth_paragraph_first_word,
    "detectable_content:number_placeholders": _check_number_placeholders,
    "detectable_content:postscript": _check_postscript,
    "detectable_format:number_bullet_lists": _check_number_bullet_lists,
    "detectable_format:constrained_response": _check_constrained_response,
    "detectable_format:number_highlighted_sections": _check_number_highlighted_sections,
    "detectable_format:multiple_sections": _check_multiple_sections,
    "detectable_format:json_format": _check_json_format,
    "detectable_format:title": _check_title,
    "combination:two_responses": _check_two_responses,
    "combination:repeat_prompt": _check_repeat_prompt,
    "startend:end_checker": _check_end,
    "change_case:capital_word_frequency": _check_capital_word_frequency,
    "change_case:english_capital": _check_english_capital,
    "change_case:english_lowercase": _check_english_lowercase,
    "punctuation:no_comma": _check_no_comma,
    "startend:quotation": _check_quotation,
    "copy:repeat_phrase": _check_repeat_phrase,
    "copy:copy": _check_copy,
    "new:copy_span_idx": _check_copy_span_idx,
    "detectable_format:sentence_hyphens": _check_sentence_hyphens,
    "keywords:no_adjacent_consecutive": _check_no_adjacent_consecutive,
    "detectable_format:square_brackets": _check_square_brackets,
    "keywords:word_once": _check_word_once,
    "keywords:word_count_different_numbers": _check_keywords_frequency,
    "keywords:exclude_word_harder": _check_exclude_word_harder,
    "paragraphs:paragraphs": _check_paragraphs_markdown_2,
    "paragraphs:paragraphs2": _check_paragraphs_newline_2,
    "first_word:first_word_sent": _check_first_word_sent,
    "first_word:first_word_answer": _check_first_word_answer,
    "last_word:last_word_sent": _check_last_word_sent,
    "last_word:last_word_answer": _check_last_word_answer,
    "detectable_format:bigram_wrapping": _check_bigram_wrapping,
    "copy:copying_simple": _check_copy,
    "copy:copying_multiple": _check_copying_multiple,
    "punctuation:punctuation_dot": _check_punctuation_dot,
    "punctuation:punctuation_exclamation": _check_punctuation_exclamation,
    "count:lowercase_counting": _check_lowercase_counting,
    "letters:letter_counting": _check_letter_counting,
    "letters:letter_counting2": _check_letter_frequency,
    "count:counting_composition": _check_counting_composition,
    "count:count_unique": _check_count_unique,
    "count:count_increment_word": _check_count_increment_word,
    "keywords:palindrome": _check_palindrome,
    "keywords:keyword_specific_position": _check_keyword_specific_position,
    "keywords:start_end": _check_start_end,
}


class IFEvalVerifier:
    """
    Verifier for ifeval tasks that delegates evaluation to a function
    specified in the constraint.

    The constraint(s) are a list of constraint ids.
    This list is found under the key "instruction_id" in the ground_truth dict.

    """

    name = "ifeval"

    def __call__(self, prediction: str, label: Any) -> IFVerifyResult:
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
            kwargs = {
                key: value for key, value in (kwargs or {}).items() if value is not None
            }
            checker = CHECKERS.get(instruction_id)
            if checker is None:
                results.append(
                    IFConstraintResult(instruction_id, False, "unknown_instruction_id")
                )
                continue
            try:
                ok = bool(checker(answer, **kwargs))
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


def verify_instruction_following(prediction: str, label: Any) -> IFVerifyResult:
    return IFEvalVerifier()(prediction, label)

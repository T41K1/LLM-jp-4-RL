import json
import unittest

from rewards.ifeval_reward import compute_score
from rewards.ifeval_verifier import CHECKERS, parse_ground_truth, verify_instruction_following


EXPECTED_DOLCI_IF_IDS = {
    "change_case:capital_word_frequency",
    "change_case:english_capital",
    "change_case:english_lowercase",
    "combination:repeat_prompt",
    "combination:two_responses",
    "copy:copy",
    "copy:copying_multiple",
    "copy:copying_simple",
    "copy:repeat_phrase",
    "count:count_increment_word",
    "count:count_unique",
    "count:counting_composition",
    "count:lowercase_counting",
    "detectable_content:number_placeholders",
    "detectable_content:postscript",
    "detectable_format:bigram_wrapping",
    "detectable_format:constrained_response",
    "detectable_format:json_format",
    "detectable_format:multiple_sections",
    "detectable_format:number_bullet_lists",
    "detectable_format:number_highlighted_sections",
    "detectable_format:sentence_hyphens",
    "detectable_format:square_brackets",
    "detectable_format:title",
    "first_word:first_word_answer",
    "first_word:first_word_sent",
    "keywords:exclude_word_harder",
    "keywords:existence",
    "keywords:forbidden_words",
    "keywords:frequency",
    "keywords:keyword_specific_position",
    "keywords:letter_frequency",
    "keywords:no_adjacent_consecutive",
    "keywords:palindrome",
    "keywords:start_end",
    "keywords:word_count_different_numbers",
    "keywords:word_once",
    "language:response_language",
    "last_word:last_word_answer",
    "last_word:last_word_sent",
    "length_constraints:nth_paragraph_first_word",
    "length_constraints:number_paragraphs",
    "length_constraints:number_sentences",
    "length_constraints:number_words",
    "letters:letter_counting",
    "letters:letter_counting2",
    "new:copy_span_idx",
    "paragraphs:paragraphs",
    "paragraphs:paragraphs2",
    "punctuation:no_comma",
    "punctuation:punctuation_dot",
    "punctuation:punctuation_exclamation",
    "startend:end_checker",
    "startend:quotation",
}


def _label(instruction_ids, kwargs):
    return json.dumps([{"instruction_id": instruction_ids, "kwargs": kwargs}])


class IFEvalVerifierCoverageTest(unittest.TestCase):
    def test_all_dolci_instruction_ids_are_registered(self):
        missing = EXPECTED_DOLCI_IF_IDS - set(CHECKERS)
        self.assertEqual(missing, set())


class IFEvalGroundTruthParsingTest(unittest.TestCase):
    def test_parses_json_ground_truth(self):
        parsed = parse_ground_truth(
            '[{"instruction_id": ["detectable_format:json_format"], "kwargs": [null]}]'
        )
        self.assertEqual(parsed["instruction_id"], ["detectable_format:json_format"])

    def test_parses_python_literal_ground_truth_from_original_data(self):
        parsed = parse_ground_truth(
            "[{'instruction_id': ['detectable_format:json_format'], 'kwargs': [None]}]"
        )
        self.assertEqual(parsed["kwargs"], [None])

    def test_parses_nested_list_string_from_raw_shards(self):
        parsed = parse_ground_truth(
            ["[{'instruction_id': ['detectable_format:json_format'], 'kwargs': [None]}]"]
        )
        self.assertEqual(parsed["instruction_id"], ["detectable_format:json_format"])


class IFEvalVerifierScoringTest(unittest.TestCase):
    def test_json_markdown_passes(self):
        result = verify_instruction_following(
            'analysis I will return json.\n\n assistant final ```json\n{"total": 55, "per_person": 11}\n```',
            _label(["detectable_format:json_format"], [None]),
        )
        self.assertTrue(result.ok)
        self.assertEqual(result.score, 1.0)

    def test_partial_credit_is_average_constraint_score(self):
        result = verify_instruction_following(
            "analysis thinking, with commas, here.\n\n assistant final hello, world",
            _label(
                ["keywords:existence", "punctuation:no_comma"],
                [{"keywords": ["hello"]}, None],
            ),
        )
        self.assertFalse(result.ok)
        self.assertEqual(result.satisfied, 1)
        self.assertEqual(result.total, 2)
        self.assertEqual(result.score, 0.5)

    def test_harmony_final_channel_is_extracted_before_checking(self):
        result = verify_instruction_following(
            "analysis draft notes\n\n assistant final <answer>hello world</answer>",
            _label(["keywords:existence"], [{"keywords": ["hello"]}]),
        )
        self.assertTrue(result.ok)
        self.assertEqual(result.answer, "hello world")

    def test_harmony_analysis_commas_excluded_from_no_comma_check(self):
        # analysis はコンマだらけ、final はコンマ無し。final だけ採点されれば PASS。
        # 旧 `split("</think>")` 実装では analysis のコンマで no_comma が必ず失敗していた。
        result = verify_instruction_following(
            "analysis I must avoid commas, truly, no commas.\n\n"
            " assistant final All periods here only no separators",
            _label(["punctuation:no_comma"], [None]),
        )
        self.assertTrue(result.ok)
        self.assertEqual(result.score, 1.0)
        self.assertEqual(result.answer, "All periods here only no separators")

    def test_output_without_final_channel_scores_zero(self):
        # final channel が無い(切り詰め等) → 空 → 全制約 fail = 0 点。
        result = verify_instruction_following(
            "analysis still reasoning but the response was cut off before final",
            _label(["keywords:existence"], [{"keywords": ["hello"]}]),
        )
        self.assertFalse(result.ok)
        self.assertEqual(result.answer, "")
        self.assertEqual(result.score, 0.0)

    def test_malformed_label_returns_zero_without_raising(self):
        result = verify_instruction_following("hello", "not a valid constraint")
        self.assertFalse(result.ok)
        self.assertEqual(result.score, 0.0)
        self.assertIn("parse_error", result.error)


class IFEvalRewardTest(unittest.TestCase):
    def test_compute_score_scales_verifier_score(self):
        result = compute_score(
            data_source="allenai/Dolci-Think-RL-7B",
            solution_str="analysis reasoning, with comma\n\n assistant final hello, world",
            ground_truth=_label(
                ["keywords:existence", "punctuation:no_comma"],
                [{"keywords": ["hello"]}, None],
            ),
        )
        self.assertEqual(result["constraint_score"], 0.5)
        self.assertEqual(result["score"], 5.0)
        self.assertFalse(result["acc"])


if __name__ == "__main__":
    unittest.main()

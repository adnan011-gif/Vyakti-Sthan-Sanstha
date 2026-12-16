"""Unit tests for src/scorer.py and src/data_utils.py entity/normalization helpers."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data_utils import (
    NAAMAPADAM_TAG_NAMES,
    bio_to_entities,
    build_label_feature,
    normalize_text,
    tags_to_names,
)
from src.prompts import (
    FEW_SHOT_EXAMPLES,
    build_inference_messages,
    build_sft_messages,
)
from src.scorer import (
    bootstrap_ci,
    has_complete_json_object,
    paired_bootstrap_test,
    parse_prediction,
    score_predictions,
)


class TestScorerAndDataUtils(unittest.TestCase):
    def test_exact_and_per_type_prf(self) -> None:
        gold = [
            {"entities": [{"text": "वाशिंगटन", "type": "LOC"}, {"text": "रूसी व्यापार संघ", "type": "ORG"}]},
            {"entities": [{"text": "नरेंद्र मोदी", "type": "PER"}]},
            {"entities": []},
        ]
        pred = [
            json.dumps({"entities": [{"text": "वाशिंगटन", "type": "LOC"}, {"text": "रूसी व्यापार संघ", "type": "PER"}]}, ensure_ascii=False),
            json.dumps({"entities": [{"text": "नरेंद्र मोदी", "type": "PER"}]}, ensure_ascii=False),
            '{"entities": []}',
        ]
        res = score_predictions(gold, pred)
        self.assertEqual(res["n_rows"], 3)
        self.assertEqual(res["invalid_json_count"], 0)
        # PER: 1 TP (Modi), 1 FP (wrong type on ORG) -> P=0.5, R=1.0
        self.assertEqual(res["per_type"]["PER"]["tp"], 1)
        self.assertEqual(res["per_type"]["PER"]["fp"], 1)
        self.assertEqual(res["per_type"]["PER"]["fn"], 0)
        self.assertAlmostEqual(res["per_type"]["PER"]["f1"], 2 / 3, places=5)
        # ORG: 0 TP, 0 FP, 1 FN
        self.assertEqual(res["per_type"]["ORG"]["fn"], 1)
        self.assertEqual(res["per_type"]["ORG"]["f1"], 0.0)
        # LOC: 1 TP, 0 FP, 0 FN -> F1=1.0
        self.assertEqual(res["per_type"]["LOC"]["f1"], 1.0)
        # Overall: TP=2, FP=1, FN=1 -> P=2/3, R=2/3, F1=2/3
        self.assertAlmostEqual(res["overall"]["f1"], 2 / 3, places=5)

    def test_nfc_and_whitespace_normalization(self) -> None:
        # Decomposed Devanagari nukta (क + \u093c) vs composed क़ (\u0958)
        gold = [{"entities": [{"text": "\u0958ाबुल", "type": "LOC"}]}]
        pred = [json.dumps({"entities": [{"text": " \u0915\u093cाबुल  ", "type": "LOC"}]}, ensure_ascii=False)]
        res = score_predictions(gold, pred)
        self.assertEqual(res["overall"]["tp"], 1)
        self.assertEqual(res["overall"]["f1"], 1.0)

    def test_multiset_duplicate_handling(self) -> None:
        gold = [
            {"entities": [{"text": "भारत", "type": "LOC"}, {"text": "भारत", "type": "LOC"}]},
        ]
        # Predicting 1 copy -> 1 TP, 1 FN
        pred_one = ['{"entities": [{"text": "भारत", "type": "LOC"}]}']
        res_one = score_predictions(gold, pred_one)
        self.assertEqual(res_one["overall"]["tp"], 1)
        self.assertEqual(res_one["overall"]["fn"], 1)
        self.assertEqual(res_one["overall"]["fp"], 0)

        # Predicting 4 copies -> 2 TP, 2 FP (hallucinated duplicates penalized)
        pred_four = [
            json.dumps(
                {"entities": [{"text": "भारत", "type": "LOC"}] * 4},
                ensure_ascii=False,
            )
        ]
        res_four = score_predictions(gold, pred_four)
        self.assertEqual(res_four["overall"]["tp"], 2)
        self.assertEqual(res_four["overall"]["fp"], 2)
        self.assertEqual(res_four["overall"]["fn"], 0)

    def test_invalid_json_variants_counted_as_empty(self) -> None:
        bad_outputs = [
            "not json at all",
            '```json\n{"entities": []}\n```',
            '{"entities": [], "extra": 1}',
            '{"entities": [{"text": "भारत", "type": "MISC"}]}',
            '{"entities": [{"text": "   ", "type": "LOC"}]}',
            '{"entities": [{"text": "भारत"}]}',
            "",
        ]
        for raw in bad_outputs:
            ok, ents, reason = parse_prediction(raw)
            self.assertFalse(ok, f"Expected invalid for {raw!r}")
            self.assertEqual(ents, [])
            self.assertIsNotNone(reason)

        gold = [{"entities": [{"text": "भारत", "type": "LOC"}]} for _ in bad_outputs]
        res = score_predictions(gold, bad_outputs)
        self.assertEqual(res["invalid_json_count"], len(bad_outputs))
        self.assertAlmostEqual(res["invalid_json_share"], 1.0)
        self.assertEqual(res["overall"]["tp"], 0)
        self.assertEqual(res["overall"]["fn"], len(bad_outputs))
        self.assertEqual(res["overall"]["f1"], 0.0)

    def test_bootstrap_and_paired_test_determinism(self) -> None:
        gold = [
            {"entities": [{"text": "भारत", "type": "LOC"}]},
            {"entities": [{"text": "मोदी", "type": "PER"}]},
            {"entities": [{"text": "भाजपा", "type": "ORG"}]},
            {"entities": []},
        ]
        base = [
            '{"entities": []}',
            '{"entities": [{"text": "मोदी", "type": "PER"}]}',
            '{"entities": []}',
            '{"entities": []}',
        ]
        cand = [
            '{"entities": [{"text": "भारत", "type": "LOC"}]}',
            '{"entities": [{"text": "मोदी", "type": "PER"}]}',
            '{"entities": [{"text": "भाजपा", "type": "ORG"}]}',
            '{"entities": []}',
        ]
        ci1 = bootstrap_ci(gold, cand, n_bootstrap=200, seed=42)
        ci2 = bootstrap_ci(gold, cand, n_bootstrap=200, seed=42)
        self.assertEqual(ci1, ci2)
        self.assertEqual(ci1["overall_f1"]["ci95_high"], 1.0)

        paired = paired_bootstrap_test(gold, base, cand, n_bootstrap=200, seed=42)
        self.assertGreater(paired["observed_delta_f1"], 0.0)
        self.assertLess(paired["one_sided_p_value"], 0.25)

    def test_orphan_i_convention_and_classlabel_mapping(self) -> None:
        tokens = ["महबूबा", "मुफ्ती", "ने", "दिल्ली", "के", "बाद", "पुणे"]
        tags = ["B-PER", "I-PER", "I-LOC", "B-LOC", "I-LOC", "O", "I-LOC"]
        ents, orph = bio_to_entities(tokens, tags)
        self.assertEqual(orph, 2)
        self.assertEqual(
            ents,
            [
                {"text": "महबूबा मुफ्ती", "type": "PER"},
                {"text": "ने", "type": "LOC"},
                {"text": "दिल्ली के", "type": "LOC"},
                {"text": "पुणे", "type": "LOC"},
            ],
        )

        # Verify ClassLabel names round-trip without hard-coded IDs
        feat = build_label_feature()
        ids = [feat.str2int(t) for t in NAAMAPADAM_TAG_NAMES]
        self.assertEqual(tags_to_names(ids, feat), list(NAAMAPADAM_TAG_NAMES))

    def test_normalize_text_for_overlap(self) -> None:
        self.assertEqual(
            normalize_text(["नई", "दिल्ली,", "भारत।"]),
            "नई दिल्ली भारत",
        )
        self.assertEqual(normalize_text([]), "")

    def test_prompts_few_shot_validity(self) -> None:
        for sent, payload in FEW_SHOT_EXAMPLES:
            ok, ents, reason = parse_prediction(json.dumps(payload, ensure_ascii=False))
            self.assertTrue(ok, f"Few-shot example invalid: {reason}")
            for ent in ents:
                self.assertIn(ent["text"], sent)
        msgs_zero = build_inference_messages("भारत एक देश है ।", few_shot=False)
        msgs_few = build_inference_messages("भारत एक देश है ।", few_shot=True)
        msgs_sft = build_sft_messages("भारत एक देश है ।", '{"entities": [{"text": "भारत", "type": "LOC"}]}')
        self.assertEqual(len(msgs_zero), 2)
        self.assertEqual(len(msgs_few), 2 + 2 * len(FEW_SHOT_EXAMPLES))
        self.assertEqual(len(msgs_sft), 3)

    def test_has_complete_json_object(self) -> None:
        self.assertTrue(has_complete_json_object('{"entities": []}'))
        self.assertTrue(has_complete_json_object('  \n{"entities": [{"text": "भारत", "type": "LOC"}]}'))
        # Braces or escaped quotes inside string literals must NOT close early
        self.assertFalse(has_complete_json_object('{"entities": [{"text": "a } b", "type": "PER"'))
        self.assertFalse(has_complete_json_object('{"entities": [{"text": "a \\" } b", "type": "PER"}]'))
        self.assertTrue(has_complete_json_object('{"entities": [{"text": "a \\" } b", "type": "PER"}]}'))
        # Incomplete object or prose prefix returns False
        self.assertFalse(has_complete_json_object('{"entities": ['))
        self.assertFalse(has_complete_json_object('Here is the JSON: {"entities": []}'))
        self.assertFalse(has_complete_json_object(""))


if __name__ == "__main__":
    unittest.main()

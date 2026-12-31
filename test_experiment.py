import io
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from check import dataset, read_rows
from evaluate import score


class ContractTests(unittest.TestCase):
    def test_original_examples(self):
        _, train, val = dataset()
        self.assertEqual((len(train), len(val)), (20, 8))

    def test_prevent_split_overlap(self):
        with patch("check.read_rows", return_value=[
            {"type": "forward", "source": "想吃牛角包", "target": "🥐"},
            {"type": "reverse", "source": "🥐", "target": "想吃牛角包"},
        ]):
            with self.assertRaisesRegex(ValueError, "完全相同"):
                dataset()

    def test_missing_reverse(self):
        with patch("check.read_rows", return_value=[
            {"type": "forward", "source": "一杯热茶", "target": "🍵"},
        ]):
            with self.assertRaisesRegex(ValueError, "反向"):
                dataset()

    def test_utf8_byte_limit_includes_eos(self):
        sample = json.dumps({"type": "reverse", "source": "🌧️", "target": "雨"})
        with patch.object(Path, "open", return_value=io.StringIO(sample)):
            with self.assertRaisesRegex(ValueError, "source"):
                read_rows("fixture", source_limit=7)

    def test_reverse_keeps_text(self):
        result = score([{"target": "早上好", "type": "reverse"}], ["早上好"])
        self.assertEqual(result, {"reverse": {"count": 1, "exact_match": 1.0}})


class MetricTests(unittest.TestCase):
    def test_count_graphemes_not_codepoints(self):
        result = score([{"target": "👩🏽‍💻🌲", "type": "forward"}], ["👩🏽‍💻"])
        self.assertAlmostEqual(result["forward"]["emoji_f1"], 2 / 3)

    def test_repeated_emoji_and_extra_text(self):
        result = score([{"target": "☕", "type": "forward"}], ["☕☕咖啡"])
        self.assertAlmostEqual(result["forward"]["emoji_f1"], 2 / 3)
        self.assertEqual(result["forward"]["emoji_only_rate"], 0.0)
        self.assertEqual(result["forward"]["exact_match"], 0.0)


if __name__ == "__main__":
    unittest.main()

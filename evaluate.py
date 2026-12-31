"""Score free-running generation separately for text and emoji targets."""
import argparse
import json
from collections import Counter
from pathlib import Path

from check import ROOT, read_rows
from infer import predict


def split_emoji(text):
    import emoji
    import regex
    parts = regex.findall(r"\X", text)
    return [part for part in parts if emoji.is_emoji(part)]


def score(rows, predictions):
    if len(rows) != len(predictions):
        raise ValueError("预测条数与样本数不一致")
    result = {}
    for kind in ("forward", "reverse"):
        pairs = [(r["target"], p) for r, p in zip(rows, predictions) if r["type"] == kind]
        if not pairs:
            continue
        size = len(pairs)
        stats = {"count": size, "exact_match": sum(ref == pred for ref, pred in pairs) / size}
        if kind == "forward":
            total_f1 = 0.0
            valid = 0
            for ref, pred in pairs:
                expected = split_emoji(ref)
                if not expected or "".join(expected) != ref:
                    raise ValueError("正向样本的参考答案须为连续的 Emoji")
                actual = split_emoji(pred)
                overlap = sum((Counter(expected) & Counter(actual)).values())
                total_f1 += 2 * overlap / (len(expected) + len(actual))
                valid += bool(actual) and "".join(actual) == pred
            stats.update(emoji_f1=total_f1 / size, emoji_only_rate=valid / size)
        result[kind] = stats
    return result


def main():
    parser = argparse.ArgumentParser(description="分别评估双向生成，保留未经修饰的原始输出。")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=ROOT / "examples/validation.jsonl")
    args = parser.parse_args()
    rows = read_rows(args.data)
    predictions = predict(args.checkpoint, [r["source"] for r in rows])
    for row, prediction in zip(rows, predictions):
        print(json.dumps({**row, "prediction": prediction}, ensure_ascii=False))
    print(json.dumps(score(rows, predictions), indent=2))


if __name__ == "__main__":
    main()

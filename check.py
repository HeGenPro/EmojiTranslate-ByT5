"""Validate the original source/target/type JSONL format without ML dependencies."""
import argparse
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT = ROOT / "config.json"


def read_rows(path, source_limit=128, target_limit=64):
    rows = []
    seen = set()
    with Path(path).open(encoding="utf-8-sig") as fp:
        for n, line in enumerate(fp, 1):
            location = f"{path}:{n}"
            try:
                obj = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"{location} JSON 不完整") from exc
            if not isinstance(obj, dict) or obj.get("type") not in ("forward", "reverse"):
                raise ValueError(f"{location} type 应为 forward 或 reverse")
            for field, limit in (("source", source_limit), ("target", target_limit)):
                value = obj.get(field)
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"{location} {field} 须为非空字符串")
                if len(value.encode("utf-8")) + 1 > limit:
                    raise ValueError(f"{location} {field} 超出 {limit} 个字节 token（含 EOS）")
            key = (obj["source"], obj["target"], obj["type"])
            if key in seen:
                raise ValueError(f"{location} 重复记录")
            seen.add(key)
            rows.append(obj)
    if not rows:
        raise ValueError(f"{path} 没有样本")
    return rows


def dataset(config_path=DEFAULT):
    path = Path(config_path).resolve()
    config = json.loads(path.read_text(encoding="utf-8-sig"))
    splits = []
    for key in ("train_file", "validation_file"):
        rows = read_rows(path.parent / config[key], config["max_source_length"],
                         config["max_target_length"])
        # Match both directions so a reverse example cannot leak into validation.
        pairs = {(r["source"], r["target"], r["type"]) for r in rows}
        for source, target, direction in pairs:
            inverse = "forward" if direction == "reverse" else "reverse"
            if (target, source, inverse) not in pairs:
                raise ValueError(f"{key} 缺少反向记录")
        splits.append(rows)
    train, validation = splits
    if {row["source"] for row in train} & {row["source"] for row in validation}:
        raise ValueError("训练和验证集存在完全相同的输入，请按双向样本分组再切分")
    return config, train, validation


def main():
    parser = argparse.ArgumentParser(description="检查样例格式、字节长度、反向配对与数据集重叠。")
    parser.add_argument("--config", type=Path, default=DEFAULT)
    args = parser.parse_args()
    try:
        _, train, validation = dataset(args.config)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    for label, rows in (("训练集", train), ("验证集", validation)):
        counts = Counter(row["type"] for row in rows)
        print(f"{label}共 {len(rows)} 条，正向 {counts['forward']} 条，反向 {counts['reverse']} 条")
    print("数据结构检查通过。此命令不加载模型，也不评估翻译质量。")


if __name__ == "__main__":
    main()

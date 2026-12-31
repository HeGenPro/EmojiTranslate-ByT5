"""Local CPU inference. Both directions receive raw inputs and raw decodes."""
import argparse
import os
from pathlib import Path


def predict(checkpoint, texts, max_new_tokens=64):
    path = Path(checkpoint)
    if not (path / "config.json").is_file() or not any(path.glob("*.safetensors")):
        raise ValueError("请指定包含 config.json 与 safetensors 权重的本地模型目录")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    import torch
    from transformers import ByT5Tokenizer, T5ForConditionalGeneration

    torch.set_num_threads(min(4, torch.get_num_threads()))
    tokenizer = ByT5Tokenizer.from_pretrained(path, local_files_only=True)
    model = T5ForConditionalGeneration.from_pretrained(
        path, use_safetensors=True, local_files_only=True
    ).eval()
    results = []
    with torch.inference_mode():
        for i in range(0, len(texts), 8):
            inputs = tokenizer(texts[i:i + 8], return_tensors="pt", padding=True)
            outputs = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
            results.extend(tokenizer.batch_decode(outputs, skip_special_tokens=True))
    return results


def main():
    parser = argparse.ArgumentParser(description="使用本地 ByT5 检查点离线生成翻译。")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("texts", nargs="+")
    args = parser.parse_args()
    if any(not s.strip() or len(s.encode("utf-8")) > 127 for s in args.texts):
        parser.error("请输入非空短句，每条不超过 127 个 UTF-8 字节")
    try:
        output = predict(args.checkpoint, args.texts)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    for text, result in zip(args.texts, output):
        print(f"{text} → {result or '（空输出）'}")


if __name__ == "__main__":
    main()

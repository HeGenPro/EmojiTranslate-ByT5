"""ByT5 training adapted from scripts/05_train.py. Tiny mode needs no downloads."""
import argparse
from pathlib import Path

from check import DEFAULT, ROOT, dataset


def encode(rows, tokenizer):
    # The byte-level model saw raw inputs, without any task prefix.
    return [tokenizer(r["source"], text_target=r["target"]) for r in rows]


def main():
    parser = argparse.ArgumentParser(description="微调双向 ByT5 或用微型随机模型检查训练流程。")
    parser.add_argument("--config", type=Path, default=DEFAULT)
    parser.add_argument("--tiny", action="store_true", help="仅在 CPU 上检查训练与导出")
    parser.add_argument("--output", type=Path, help="另存到空目录，默认使用配置中的 output_dir")
    parser.add_argument("--resume", type=Path, help="从自己的本地 Trainer 检查点继续")
    args = parser.parse_args()
    config, train, val = dataset(args.config)
    output = args.output or (ROOT / "runs/tiny" if args.tiny else
                             args.config.resolve().parent / config["output_dir"])
    if args.resume and not (args.resume / "trainer_state.json").is_file():
        parser.error("找不到 Trainer 检查点")
    if not args.resume and output.exists() and any(output.iterdir()):
        parser.error("输出目录已有文件，请用 --output 指定空目录，或用 --resume 恢复训练")

    import torch
    from transformers import (
        ByT5Tokenizer, DataCollatorForSeq2Seq, T5Config, T5ForConditionalGeneration,
        Trainer, TrainingArguments, set_seed,
    )

    settings = config["training"].copy()
    set_seed(settings["seed"])
    if args.tiny:
        torch.set_num_threads(min(4, torch.get_num_threads()))
        tokenizer = ByT5Tokenizer()
        model = T5ForConditionalGeneration(T5Config(
            vocab_size=len(tokenizer), d_model=32, d_ff=64, num_layers=1,
            num_decoder_layers=1, d_kv=8, num_heads=4,
            decoder_start_token_id=tokenizer.pad_token_id,
            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
        ))
        settings.update(num_train_epochs=1, gradient_accumulation_steps=1,
                        gradient_checkpointing=False, use_cpu=True, dataloader_pin_memory=False)
        print("使用随机初始化的微型模型检查流程，输出没有翻译意义。")
    else:
        base = config["model"]
        tokenizer = ByT5Tokenizer.from_pretrained(base)
        model = T5ForConditionalGeneration.from_pretrained(base)
        settings["bf16"] = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    if settings["gradient_checkpointing"]:
        model.config.use_cache = False
    training_args = TrainingArguments(
        output_dir=str(output), eval_strategy="epoch", save_strategy="epoch",
        load_best_model_at_end=True, metric_for_best_model="eval_loss",
        greater_is_better=False, report_to="none", save_safetensors=True, **settings,
    )
    trainer = Trainer(
        model=model, args=training_args,
        train_dataset=encode(train, tokenizer), eval_dataset=encode(val, tokenizer),
        processing_class=tokenizer,
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model, label_pad_token_id=-100),
    )
    trainer.train(resume_from_checkpoint=str(args.resume) if args.resume else None)
    model.config.use_cache = True
    final = output / "final_model"
    trainer.save_model(str(final))
    tokenizer.save_pretrained(final)
    print(f"已保存模型与分词器到 {final}")


if __name__ == "__main__":
    main()

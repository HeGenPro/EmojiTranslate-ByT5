# EmojiTranslate · ByT5 双向翻译实验

**方案一 · 思路验证，效果未达可用标准。** 尝试用同一个 ByT5 模型学习短句与 Emoji 之间的双向映射。模型能生成由表情组成的序列，但经常丢失否定、动作和语境。本仓库保留训练与评估思路，供复盘实验。完整 Android 应用和推理服务属于另一条技术路线。

[查看产品版 Android 与大模型服务](https://github.com/HeGenPro/EmojiTranslate-Android) · [下载本实验源码](https://github.com/HeGenPro/EmojiTranslate-ByT5/archive/refs/heads/main.zip)

## 为什么没有继续产品化

下面是用历史微调权重在本机 CPU 上运行 [evaluate.py](evaluate.py) 的原始输出。输入取自新写的 [4 对验证样例](examples/validation.jsonl)，按原始字符串核对，这 8 个输入均未与原实验保留的训练集和验证集输入完全重合。

| 短句 | 模型生成的 Emoji | 人工提供的反向输入 | 模型生成的文字 |
|---|---|---|---|
| 早晨想喝咖啡 | 📅🌤️☕ | 🌅☕ | I am listening coffee |
| 我不想喝咖啡 | 👤➡️💭☕ | 🚫☕ | She speaks coffee |
| 雨停了，终于可以去骑车 | 👤➡️➡️🏃 | 🌧️🔚🚲😌 | I am learning banana |
| 放下手机，准备睡觉 | 👤😴🍌 | 📱⬇️😴 | 今天天气好 |

- 4 条正向输出都只含 Emoji，逐条计算再平均的 Emoji F1 约为 0.267。模型能抓住咖啡，却漏掉了「不想」。睡觉的例子还多了一根香蕉。
- 正反两个方向与单一参考答案的完全匹配均为 0/4。反向单独使用人工输入，避免前一轮错误影响判断。
- 一句话有多种合理表达。样本很少，完全匹配率和 F1 都不能代表整体语义准确率。这组结果揭示了后续产品需要单独验证的否定、主体、动作和情绪。

## 先看数据流程

下载源码并解压，在仓库根目录使用 Python 3.11。以下命令仅依赖标准库，无需联网、模型或 GPU。

```sh
python -X utf8 check.py
python -X utf8 -m unittest -v test_experiment.ContractTests
```

[训练样例](examples/train.jsonl)含 10 对、20 条记录，验证样例含 4 对、8 条记录。每对写入两个方向，按原文直接编码，不加任务前缀。

```jsonl
{"source":"早晨泡一杯绿茶","target":"🌅🍵","type":"forward"}
{"source":"🌅🍵","target":"早晨泡一杯绿茶","type":"reverse"}
```

[check.py](check.py) 检查字段、重复记录、双向配对、UTF-8 字节长度与跨集合输入重叠。源序列上限 128，目标上限 64，均预留一个结束标记。超长记录会被拦截，避免截断组合表情。配对检查无法发现所有语义相近的样本。

## 在 CPU 上验证训练、导出和推理

建议新建虚拟环境。以下示例使用 Windows PowerShell。首次安装依赖需要联网，PyTorch 安装包较大。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -X utf8 -m unittest -v test_experiment
python -X utf8 train.py --tiny
python -X utf8 infer.py --checkpoint runs/tiny/final_model "早晨想喝咖啡" "🚫☕"
python -X utf8 evaluate.py --checkpoint runs/tiny/final_model
```

安装完成后，`--tiny` 使用随机初始化、单层的小型 T5 和 ByT5 字节分词器，仅训练一轮，不下载预训练模型。这个检查验证了数据加载、训练、验证、导出和本地重新加载。测试中得到空输出，符合这种微型检查的局限。若需重复运行，用 `--output runs/another` 指向新的空目录，并相应替换后续命令的模型路径。

## 使用自己的数据和模型

1. 把有权使用的配对数据放在被忽略的 `local/`，按上面格式准备两个 JSONL 文件。复制 [config.json](config.json) 到 `local/config.json`。配置内的数据路径和输出路径相对于配置文件所在目录。
2. 修改 `train_file`、`validation_file` 和 `output_dir`。运行 `python -X utf8 check.py --config local/config.json`，先排除跨集合重复和缺失配对。
3. 运行 `python -X utf8 train.py --config local/config.json`。默认从 Hugging Face 获取 `google/byt5-small`，需要足够的存储、内存和算力。也可把 `model` 设为可信的本地模型绝对路径。若需恢复训练，附加 `--resume` 和自己生成的 Trainer 检查点路径。
4. 用实际输出目录中的 `final_model` 替换上面的微型模型目录。评估时可追加 `--data local/test.jsonl`。推理和评估只加载本地 safetensors 权重。

### 与原实验的关系

本仓库从原实验中提取并整理了 [训练](train.py)、[批量推理](infer.py) 和 [分方向评估](evaluate.py) 代码。保留了字节级双向输入、动态补齐、梯度累积、标签平滑和断点续训。整理版按轮评估，以验证损失选择检查点，单独对实际生成结果评分，反向译文保留原始文字。正向 F1 使用完整 Emoji 字素簇的多重集计算重合度，忽略顺序，另报纯 Emoji 输出比例。

历史权重、原始语料、第三方词表和训练日志未随仓库分发。这里的样例是专门为检查代码写的小数据集，不能重建历史权重或复现上表的预测。实际验证范围包括 7 项单元测试、一次微型训练及本地模型加载与评估，未重新微调完整的 ByT5 模型。项目仅用于学习和研究。

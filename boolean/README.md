# 🔀 HypoSpace 布尔逻辑任务运行指南

## 本文档总结了项目中用于 **Boolean Genetic Interactions** 任务的三个核心 Python 文件及其执行命令。

---

## 1. 核心文件及其作用

| 文件名称 | 类型 | 作用 |
| :--- | :--- | :--- |
| **`boolean_dataset.py`** | 脚本 | **数据集生成：** 负责创建测试和评估所需的问题集合 (`.json` 文件)。 |
| **`boolean_benchmark.py`** | 脚本 | **基准测试：** 运行 LLM 评估的核心程序，用于跑分和生成最终的性能报告。 |
| **`train_boolean_hypospace.py`** | 脚本 | **优化评估：** 运行高级评估，用于对比模型在“零样本”和“少样本学习”提示工程下的性能差异。 |
| **`config/*.yaml`** | 配置 | 提供模型类型（API 或本地）、API 密钥、模型名称和推理参数（如温度）的设置。 |

---

## 2. 🚀 执行命令序列



## 请确保所有命令都在项目的 **`_HypoSpace/boolean/` 目录**下执行。

### 步骤 A: 运行 `boolean_dataset.py` (生成数据集)

## 此命令是运行所有其他测试的基础，用于生成数据集文件 (`datasets/boolean_2var.json`)。

## 运行 boolean_benchmark.py (正式基准测试)此命令用于评估模型的 Valid Rate、Novelty Rate  和 Recovery Rate  核心指标。

python boolean_dataset.py --operators basic --max-depth 2 --output 'datasets/boolean_2var.json' --seed 33550336

## 运行 train_boolean_hypospace.py (优化评估/少样本学习)
## 此命令用于分析提示工程对性能的提升效果，对比基线和少样本学习模式的结果。

# --num-few-shot 3 表示使用 3 个少样本示例
python train_boolean_hypospace.py --dataset 'datasets/boolean_2var.json' --config 'config/config_gpt4o.yaml' --train-ratio 0.3 --num-queries 4 --num-few-shot 3
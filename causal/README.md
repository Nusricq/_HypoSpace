# Causal Graph Discovery - Mixed Training Framework

A reinforcement learning and knowledge distillation framework for training language models to discover causal graphs from perturbation observations.

## 📁 Project Structure

```
causal/
├── __pycache__/              # Python cache files
├── checkpoints/              # Training checkpoints
├── config/                   # Configuration files
├── datasets/                 # Training datasets
├── KD_RL/                    # Main training module
│   ├── config.yaml           # Training configuration
│   ├── train.py              # Main training script (THIS FILE)
│   └── train.sh              # Training shell script
├── modules/                  # Core modules
├── results/                  # Evaluation results
├── generate_causal_dataset_for_large_graph.py
├── generate_causal_dataset.py
└── run_causal_benchmark.py
```

## 🎯 Overview

This framework trains a student model (e.g., Llama-3.2-1B) to enumerate valid causal DAGs from observations using:

- **Knowledge Distillation (KD)**: Learning from teacher model (GPT-4/Claude)
- **Supervised Fine-Tuning (SFT)**: Learning from ground truth graphs
- **Reinforcement Learning (RL)**: PPO-based policy optimization

Training follows a three-phase curriculum: Pure KD (30%) → KD+SFT (30%) → Full Mixed (40%)

## 📦 Installation

```bash
pip install torch transformers bitsandbytes peft networkx numpy pyyaml
```

## ⚙️ Configuration

Create or Change `config.yaml`:

```yaml
teacher:
  type: openai              # 'openai' or 'ollama'
  model: gpt-4
  api_key: YOUR_API_KEY
  temperature: 0.7

student:
  model: meta-llama/Llama-3.2-1B-Instruct

training:
  learning_rate: 1e-5
  kd_weight: 0.5
  batch_size: 4
  buffer_size: 128
```

## 🚀 Usage

### Single Dataset Training

```bash
python train.py \
  --config config.yaml \
  --dataset datasets/causal_dataset.json \
  --mode mixed \
  --mixed-episodes 500
```

### Multi-Dataset Curriculum Learning

```bash
python train.py \
  --config config.yaml \
  --dataset \
    datasets/stage1_3nodes.json \
    datasets/stage2_5nodes.json \
    datasets/stage3_7nodes.json \
  --mode mixed \
  --mixed-episodes 500
```

### Resume Training

```bash
python train.py \
  --config config.yaml \
  --dataset datasets/causal_dataset.json \
  --resume-from training_checkpoints/checkpoint_Mixed_ep500.pt \
  --resume-skip-completed
```

## 📊 Key Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `--config` | Configuration file path | Required |
| `--dataset` | Dataset path(s) | Required |
| `--mode` | Training mode: mixed/separate/kd_only/rl_only | mixed |
| `--mixed-episodes` | Episodes for mixed training | 500 |
| `--reward-threshold` | RL update threshold | -100.0 |
| `--output-dir` | Output directory | training_outputs |
| `--checkpoint-dir` | Checkpoint directory | training_checkpoints |
| `--save-every` | Save checkpoint every N episodes | 50 |
| `--device` | Training device | cuda |
| `--overwrite` | Overwrite existing directories | False |

## 📈 Training Output

```
training_outputs/
├── best_model_Mixed_ep500/    # Best model checkpoint
└── final_model/                # Final trained model

training_checkpoints/
├── checkpoint_Mixed_ep50.pt
├── checkpoint_Mixed_ep100.pt
└── ...
```

## 📝 Dataset Format

```json
{
  "metadata": {
    "nodes": ["A", "B", "C"],
    "max_edges": 3
  },
  "datasets": [
    {
      "n_observations": 2,
      "n_compatible_graphs": 5,
      "observations": [
        {
          "perturbed_node": "A",
          "effects": {"A": 0, "B": 1, "C": 1},
          "string": "Perturb(A) -> A=0, B=1, C=1"
        }
      ],
      "ground_truth_graphs": [
        {"nodes": ["A", "B", "C"], "edges": [["A", "B"], ["A", "C"]]}
      ]
    }
  ]
}
```

## 🔍 Evaluation

```bash
python run_causal_benchmark.py \
  --dataset "datasets/node03/n3_all_observations.json" \
  --config "config/config_gpt4o.yaml" \ # <- change you model in this file
  --n-samples 30 \
  --query-multiplier 1.0 \
  --seed 33550336
```

## 📄 License

Academic research use only. Please cite appropriately.

---

**For details, see the paper or contact the maintainers.**

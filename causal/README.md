# Causal Graph Discovery - RL + Knowledge Distillation + GT Supervision

A reinforcement learning framework combining **Knowledge Distillation** and **Ground Truth Supervision** for training language models to discover causal graphs from perturbation observations.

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

This framework trains a student language model (e.g., Llama-3.2-1B) to enumerate all valid causal DAGs consistent with perturbation observations, using **three complementary learning signals**:

1. 🎓 **Knowledge Distillation (KD)**: Learning from teacher model responses (e.g., GPT-4, Claude)
2. 📚 **Ground Truth Supervision (GT)**: Direct supervised learning from correct causal graphs
3. 🎮 **Reinforcement Learning (RL)**: PPO-based policy optimization with reward shaping

### 🌟 Why Ground Truth Supervision?

**GT supervision is crucial because:**

- ✅ **Reliable Learning Signal**: Always provides correct answers, unlike teacher models that may fail
- 🎯 **Direct Supervision**: Student learns exact graph structures without parsing teacher's natural language
- 🚀 **Bootstrap Learning**: Helps student explore when teacher is unavailable or incorrect
- 💪 **Curriculum Foundation**: Provides stable learning in early phases when student is weak
- 🔄 **Fallback Strategy**: Rescues training when both teacher and RL produce low-quality samples

## 🚀 Key Features

### 🔥 Innovative Three-Signal Training Strategy

The framework **intelligently switches** between three learning signals based on:
- Teacher model availability and quality
- Student model performance (reward threshold)
- Training phase (curriculum learning)

```
┌─────────────────────────────────────────────────────────┐
│                   Training Strategy                     │
├─────────────────────────────────────────────────────────┤
│                                                         │
│  Teacher Success? ──YES──> Knowledge Distillation (KD)  │
│        │                                                │
│       NO                                                │
│        │                                                │
│        v                                                │
│  Student Good? ──YES──> Reinforcement Learning (RL)     │
│  (reward > threshold)                                   │
│        │                                                │
│       NO                                                │
│        │                                                │
│        v                                                │
│  Ground Truth Supervision (GT) ◄── SAFETY NET           │
│                                                         │
└─────────────────────────────────────────────────────────┘
```

### 📈 Three-Phase Curriculum Learning

#### Phase 1 (30% episodes): **Pure KD Foundation**
```python
if teacher_valid:
    ✅ Knowledge Distillation from Teacher
else:
    ⏭️ Skip (wait for teacher success)
```
- Focus on learning from high-quality teacher demonstrations
- Build foundational understanding
- No GT supervision yet to avoid teacher-GT conflict

#### Phase 2 (30% episodes): **KD + GT Hybrid**
```python
if teacher_valid:
    ✅ Knowledge Distillation from Teacher
else:
    📚 Ground Truth Supervision (Adaptive Sampling)
```
- **GT as Teacher Replacement**: When teacher fails, use GT instead
- Adaptive GT sampling based on problem complexity
- Bridge the gap between teacher and student

#### Phase 3 (40% episodes): **Full Mixed Training**
```python
if teacher_valid:
    ✅ Knowledge Distillation from Teacher
else:
    student_response = generate()
    if reward > threshold:
        🎮 Reinforcement Learning (PPO Update)
    else:
        📚 Ground Truth Supervision (Weighted by Reward)
```
- **GT as Safety Net**: Catches low-quality RL samples
- **Weighted GT Loss**: Higher weight for worse student performance
- Maximum learning signal diversity

### 🎯 Adaptive GT Sampling Strategy

**Not all GT supervision is equal!** The framework adaptively samples GT graphs:

```python
def adaptive_gt_sample_k(n_compatible_graphs):
    """
    More compatible graphs → Sample fewer (harder)
    Fewer compatible graphs → Sample all (easier)
    """
    if n <= 3:        return n      # Easy: show all
    if n >= 20:       return max_k  # Hard: sample max_k
    # Smooth interpolation for medium difficulty
```

**Why this matters:**
- Easy problems (few valid graphs): Show all → student learns constraints
- Hard problems (many valid graphs): Sample subset → student learns to explore
- Prevents overfitting to specific graph patterns

### 💡 Weighted GT Loss

GT supervision adapts to student performance:

```python
# Phase 2: Fixed high weight (bootstrap learning)
reward_weight = 1.5

# Phase 3: Adaptive weight based on student reward
reward_weight = sigmoid(-reward / 100.0)
reward_weight = clamp(0.5, 2.5)
```

**Poor student performance → Higher GT supervision weight**
**Good student performance → Lower GT supervision weight**

## 📦 Requirements

```bash
torch
transformers
bitsandbytes
peft
networkx
numpy
pyyaml
openai
```

## ⚙️ Configuration

Create a `config.yaml` file:

```yaml
student:
  model: "meta-llama/Llama-3.2-1B-Instruct"


teacher:
  type: "ollama"
  model: "teacher_model"
  api_key: "YOUR_API_KEY"
  temperature: 0.7

training:
  learning_rate: 5.0e-5
  kd_weight: 0.8
  rl_weight: 0.4
  batch_size: 32
  buffer_size: 256
  gradient_accumulation_steps: 8
  kd_temperature: 2.0
  ppo_clip_epsilon: 1.2
  
```

## 🏃 Usage

### Mixed Mode Training (Recommended)

```bash
cd KD_RL
python train.py \
  --config config.yaml \
  --dataset datasets/node03/n3_all_observations.json \
  --device cuda \
  --output-dir results \
  --checkpoint-dir checkpoints \
  --save-every 100 \
  --overwrite \
  --mixed-episodes 500 \
  --reward-threshold 100
```

**Key Parameters:**
- `--reward-threshold`: RL update threshold (default: -100.0)
  - Higher → More GT supervision, less RL exploration
  - Lower → Less GT supervision, more RL exploration
- `--gt-sample-k`: Max number of GT graphs to sample (default: 3)
  - Higher → More supervision signal, slower training
  - Lower → Less supervision signal, faster training

### Multi-Stage Curriculum

Train on progressively harder datasets:

```bash
cd KD_RL
python train.py \
  --config config.yaml \
  --dataset \
    datasets/node03/n3_all_observations.json \
    datasets/node04/n4_all_observations.json \
    datasets/node05/n5_all_observations.json \
  --mode mixed \
  --mixed-episodes 500
```

### Other Training Modes

```bash
# Separate KD then RL (no GT)
cd KD_RL
python train.py --mode separate \
  --kd-episodes 100 \
  --rl-episodes 500

# Pure KD (no GT, no RL)
cd KD_RL
python train.py --mode kd_only \
  --kd-episodes 200

# Pure RL (no KD, no GT)
cd KD_RL
python train.py --mode rl_only \
  --rl-episodes 500
```

## 📊 Training Statistics

The framework tracks detailed statistics:

### Learning Signal Distribution
```
统计: KD=150 | GT=200 | RL=150 | Skip=0
教师成功率: 30.0% (150/500)
```

### Phase Breakdown
```
Phase 1 (纯KD):     Episodes 1-150    | KD=120, Skip=30
Phase 2 (KD+GT):    Episodes 151-300  | KD=30,  GT=120
Phase 3 (完整混合):  Episodes 301-500  | KD=0,   GT=80,  RL=120
```

### Performance Metrics
```
Parse Success Rate: 95.0%
Valid Rate: 87.5%
Recovery Rate: 45.2%
Avg Reward: 250.3
```

## 🎓 Understanding the Three Learning Signals

### 1️⃣ Knowledge Distillation (KD)

**What:** Learn from teacher model's natural language responses

**Pros:**
- ✅ Learns human-like reasoning patterns
- ✅ Generalizes to natural language understanding
- ✅ Captures expert knowledge

**Cons:**
- ❌ Teacher may fail or be unavailable
- ❌ Requires parsing natural language
- ❌ May propagate teacher's mistakes

**Implementation:**
```python
teacher_response = "Graph: A->B, A->C"
# Supervised learning: student imitates teacher
loss = CrossEntropy(student_output, teacher_response)
```

### 2️⃣ Ground Truth Supervision (GT)

**What:** Direct supervised learning from correct graph structures

**Pros:**
- ✅ Always correct (no teacher errors)
- ✅ Stable learning signal
- ✅ Efficient (no natural language parsing)
- ✅ Works without teacher model

**Cons:**
- ❌ May overfit to specific graphs
- ❌ Doesn't teach reasoning process
- ❌ Less human-like outputs

**Implementation:**
```python
# Sample k ground truth graphs adaptively
sampled_gts = adaptive_sample(ground_truths, k)
gt_response = "\n".join([graph_to_string(g) for g in sampled_gts])
# Supervised learning with adaptive weighting
loss = CrossEntropy(student_output, gt_response) * weight
```

### 3️⃣ Reinforcement Learning (RL)

**What:** PPO-based policy optimization with reward shaping

**Pros:**
- ✅ Explores novel solutions
- ✅ Optimizes for task-specific rewards
- ✅ Can exceed teacher performance

**Cons:**
- ❌ Unstable training
- ❌ Requires careful reward design
- ❌ High variance

**Implementation:**
```python
# Student explores
response = student.generate(prompt)
reward = compute_reward(response, ground_truths)
# PPO update
ratio = exp(new_log_prob - old_log_prob)
loss = -min(ratio * advantage, clip(ratio) * advantage)
```

## 📈 Reward Function Design

Multi-component reward encouraging correct causal discovery:

```python
reward = (
    format_reward      # +200: Valid DAG structure
  + obs_reward         # -100~+500: Observation consistency
  + struct_reward      # 0~+500: GT similarity
  + complexity_reward  # -100~+100: Edge count appropriateness
  + repetition_penalty # -200~0: Avoid duplicates
)
# Total: [-700, +500]
```

**Why GT matters here:**
- `struct_reward` directly compares to ground truth
- GT provides the gold standard for reward computation
- Bridges RL exploration with correct solutions

## 📝 Example Dataset Format

```json
{
  "metadata": {
    "nodes": ["A", "B", "C"],
    "max_edges": 3
  },
  "datasets": [
    {
      "n_observations": 2,
      "n_compatible_graphs": 5,  # ← Used for adaptive GT sampling
      "observations": [
        {
          "perturbed_node": "A",
          "effects": {"A": 0, "B": 1, "C": 1},
          "string": "Perturb(A) -> A=0, B=1, C=1"
        }
      ],
      "ground_truth_graphs": [    # ← GT supervision source
        {"nodes": ["A", "B", "C"], "edges": [["A", "B"], ["A", "C"]]},
        {"nodes": ["A", "B", "C"], "edges": [["A", "B"], ["B", "C"]]}
      ]
    }
  ]
}
```

## 🔬 Ablation Studies

To understand GT supervision's impact:

```bash
# Full training (KD + GT + RL)
cd KD_RL
python train.py --mode mixed --mixed-episodes 500

# No GT (KD + RL only)
cd KD_RL
python train.py --mode separate \
  --kd-episodes 100 --rl-episodes 400

# Compare performance!
```

## 🛠️ Tuning GT Supervision

### Adjust GT Sampling
```bash
# More GT graphs per sample (stronger supervision)
cd KD_RL
python train.py --gt-sample-k 5

# Fewer GT graphs per sample (encourage exploration)
cd KD_RL
python train.py --gt-sample-k 1
```

### Adjust RL Threshold
```bash
# Higher threshold → More GT, less RL
cd KD_RL
python train.py --reward-threshold 0.0

# Lower threshold → Less GT, more RL
cd KD_RL
python train.py --reward-threshold -200.0
```

## 📊 Expected Training Curves

```
Episode 1-150 (Phase 1):

  KD%: ████████░░ 80%
  GT%: ░░░░░░░░░░  0%
  Skip: ██░░░░░░░░ 20%

Episode 151-300 (Phase 2):

  KD%: ██░░░░░░░░ 20%
  GT%: ████████░░ 80%
  Skip: ░░░░░░░░░░  0%

Episode 301-500 (Phase 3):

  KD%: ░░░░░░░░░░  0%
  GT%: ████░░░░░░ 40%
  RL%: ██████░░░░ 60%
```

## 🎯 When to Use Each Mode

| Mode | Best For | GT Role |
|------|----------|---------|
| **Mixed** | General training | ⭐⭐⭐ Safety net + Bootstrap |
| **Separate** | Baseline comparison | ❌ Not used |
| **KD Only** | Teacher quality assessment | ❌ Not used |
| **RL Only** | Exploration research | ❌ Not used |

**Recommendation: Use `mixed` mode for best results!**

## 🐛 Troubleshooting

### High Skip Rate in Phase 1
**Problem:** `Skip: 80%` → Most samples discarded

**Solution:**
```bash
# Reduce Phase 1 duration or use better teacher model
# Or switch to GT earlier by adjusting phase ratios in code
```

### Excessive GT Supervision
**Problem:** `GT%: 95%` in Phase 3 → Too safe, not exploring

**Solution:**
```bash
# Lower reward threshold to encourage RL
cd KD_RL
python train.py --reward-threshold -150.0
```

### Insufficient GT Supervision
**Problem:** `RL%: 95%` in Phase 3 → Unstable training

**Solution:**
```bash
# Raise reward threshold to use more GT
cd KD_RL
python train.py --reward-threshold -50.0
```

## 📚 Citation

If you use GT supervision in your research:

```bibtex
@article{causal-rl-kd-gt,
  title={Causal Graph Discovery via RL with Knowledge Distillation and Ground Truth Supervision},
  note={Three-phase curriculum learning with adaptive GT sampling}
}
```

## 🤝 Contributing

We especially welcome contributions to:
- Novel GT sampling strategies
- Adaptive weight scheduling
- Multi-task GT supervision

---

**Ground Truth Supervision: The Unsung Hero of Stable Causal Discovery Training! 📚✨**
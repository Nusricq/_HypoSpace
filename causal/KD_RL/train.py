import sys
import json
import argparse
import os
import re
import yaml
import random
import numpy as np
import networkx as nx
from pathlib import Path
from typing import List, Dict, Set, Tuple, Optional, Any
from collections import deque
from datetime import datetime
from textwrap import dedent
import traceback
import shutil
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
import bitsandbytes as bnb
from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training, PeftModel

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

from modules.models import CausalGraph
from modules.llm_interface import LLMInterface, OllamaLLM, OpenAILLM
from generate_causal_dataset import PerturbationObservation, CausalDatasetGenerator


class PPOBuffer:
    def __init__(self, buffer_size: int = 128):
        self.buffer_size = buffer_size
        self.clear()
    
    def clear(self):
        self.prompts = []
        self.responses = []
        self.log_probs = []
        self.rewards = []
        self.advantages = []
        self.returns = []
    
    def add(self, prompt: str, response: str, log_prob: float, reward: float):
        self.prompts.append(prompt)
        self.responses.append(response)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
    
    def compute_advantages(self, gamma: float = 0.99, lambda_: float = 0.95):
        """使用 GAE 计算 advantage"""
        rewards = np.array(self.rewards)
        
        if len(rewards) > 1:
            value_baseline = np.mean(rewards)
        else:
            value_baseline = 0.0
        
        returns = np.zeros_like(rewards)
        returns[-1] = rewards[-1]
        for t in reversed(range(len(rewards) - 1)):
            returns[t] = rewards[t] + gamma * returns[t + 1]
        
        advantages = returns - value_baseline

        if len(advantages) > 1 and np.std(advantages) > 1e-8:
            advantages = (advantages - np.mean(advantages)) / (np.std(advantages) + 1e-8)
            advantages = np.clip(advantages, -10.0, 10.0)
        
        self.advantages = advantages.tolist()
        self.returns = returns.tolist()
    
    def get_batches(self, batch_size: int):
        indices = np.random.permutation(len(self.prompts))
        for start_idx in range(0, len(self.prompts), batch_size):
            end_idx = min(start_idx + batch_size, len(self.prompts))
            batch_indices = indices[start_idx:end_idx]
            yield {
                'prompts': [self.prompts[i] for i in batch_indices],
                'responses': [self.responses[i] for i in batch_indices],
                'old_log_probs': torch.tensor([self.log_probs[i] for i in batch_indices], dtype=torch.float32),
                'advantages': torch.tensor([self.advantages[i] for i in batch_indices], dtype=torch.float32),
                'returns': torch.tensor([self.returns[i] for i in batch_indices], dtype=torch.float32)
            }


def compute_log_prob(model, tokenizer, prompt: str, response: str, device: str) -> torch.Tensor:
    """计算响应的log probability"""
    full_text = prompt + response
    enc_full = tokenizer(full_text, return_tensors="pt", truncation=False, max_length=1024).to(device)
    enc_prompt = tokenizer(prompt, return_tensors="pt", truncation=False, max_length=1024).to(device)
    prompt_len = enc_prompt.input_ids.shape[1]

    with torch.no_grad():
        outputs = model(input_ids=enc_full['input_ids'], attention_mask=enc_full.get('attention_mask', None))
        logits = outputs.logits[0, prompt_len-1:-1, :]
        resp_ids = enc_full['input_ids'][0, prompt_len:]
        log_probs = F.log_softmax(logits, dim=-1)
        token_log_probs = log_probs.gather(1, resp_ids.unsqueeze(-1)).squeeze(-1)
        token_log_probs = torch.nan_to_num(token_log_probs, nan=0.0, posinf=1e3, neginf=-1e3)
    
    return token_log_probs.mean()


def generate_with_log_prob(model, tokenizer, prompt: str, device: str, max_new_tokens: int = 128) -> Tuple[str, float]:
    """生成响应并返回 log probability"""

    was_training = model.training

    model.eval()

    inputs = tokenizer(prompt, return_tensors="pt", truncation=False, max_length=1024).to(device)
    
    if tokenizer.pad_token_id == tokenizer.eos_token_id or tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.unk_token_id or 0

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.3,
            top_p=0.7,
            repetition_penalty=1.0,
            no_repeat_ngram_size=3,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            min_new_tokens=5
        )
    
    full_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    if prompt in full_text:
        response = full_text[len(prompt):].strip()
    else:
        prompt_len = inputs['input_ids'].shape[1]
        response_ids = outputs[0][prompt_len:]
        response = tokenizer.decode(response_ids, skip_special_tokens=True).strip()
    
    try:
        log_prob = compute_log_prob(model, tokenizer, prompt, response, device)
        response_length = len(tokenizer.encode(response, add_special_tokens=False))
        avg_log_prob = log_prob.item() / max(response_length, 1)

        if was_training:
            model.train()

        return response, avg_log_prob
    
    
    except Exception as e:
        print(f"⚠️ Log prob计算失败: {e}")
        if was_training:
            model.train()
        return response, -10.0


def ppo_update(model, tokenizer, optimizer, batch, device: str, clip_eps: float = 0.2):
    model.train()
    valid_losses = []
    policy_losses = []
    ratios_list = []

    old_log_probs = batch['old_log_probs'].to(device)
    advantages = batch['advantages'].to(device)

    accumulation_steps = 2
    optimizer.zero_grad()

    for i, (prompt, response) in enumerate(zip(batch['prompts'], batch['responses'])):
        try:
            if not response or len(response.strip()) == 0:
                continue
                
            full_text = prompt + response
            enc_full = tokenizer(full_text, return_tensors="pt", truncation=False, max_length=1024).to(device)
            enc_prompt = tokenizer(prompt, return_tensors="pt", truncation=False, max_length=1024).to(device)
            prompt_len = enc_prompt.input_ids.shape[1]

            if enc_full['input_ids'].shape[1] <= prompt_len:
                continue

            outputs = model(
                input_ids=enc_full['input_ids'],
                attention_mask=enc_full.get('attention_mask', None)
            )
            logits = outputs.logits[0, prompt_len-1:-1, :]
            resp_ids = enc_full['input_ids'][0, prompt_len:]
            
            if logits.shape[0] != resp_ids.shape[0]:
                continue
            
            log_probs = F.log_softmax(logits, dim=-1)
            token_log_probs = log_probs.gather(1, resp_ids.unsqueeze(-1)).squeeze(-1)
            new_log_prob = token_log_probs.mean()

            log_ratio = new_log_prob - old_log_probs[i]
            ratio = torch.exp(torch.clamp(log_ratio, -10, 10))
            ratio = torch.clamp(ratio, 0.1, 10.0)
            
            ratios_list.append(ratio.item())
            
            if len(ratios_list) > 0 and len(ratios_list) % 10 == 0:
                print(f"  [Debug] ratio范围: [{min(ratios_list):.4f}, {max(ratios_list):.4f}]")

            adv = advantages[i]
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * adv

            policy_loss = -torch.min(surr1, surr2)
            
            entropy = -(log_probs * torch.exp(log_probs)).sum(dim=-1).mean()
            loss = (policy_loss - 0.01 * entropy) / accumulation_steps

            if torch.isnan(loss) or torch.isinf(loss):
                continue

            valid_losses.append(loss.item() * accumulation_steps)
            policy_losses.append(policy_loss.item())
            loss.backward()

            if (i + 1) % accumulation_steps == 0 or (i + 1) == len(batch['prompts']):
                total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()

        except Exception as e:
            print(f"⚠️ PPO update error for sample {i}: {e}")
            continue

    if len(valid_losses) == 0:
        return 0.0, {}
    
    stats = {
        'loss': np.mean(valid_losses),
        'policy_loss': np.mean(policy_losses),
        'ratio_mean': np.mean(ratios_list) if ratios_list else 1.0,
        'ratio_std': np.std(ratios_list) if ratios_list else 0.0
    }
    
    return np.mean(valid_losses), stats


class CausalRLKDTrainer:
    """强化学习 + 知识蒸馏训练器"""
    
    def __init__(
        self,
        student_model_name: str = "meta-llama/Llama-3.2-1B-Instruct",
        teacher_llm: Optional[LLMInterface] = None,
        dataset_path: str = None,
        device: str = "cuda",
        output_dir: str = "training_outputs",
        checkpoint_dir: str = "training_checkpoints",
        max_length: int = 1024,
        learning_rate: float = 1e-5,
        kd_weight: float = 0.5,
        ppo_clip_epsilon: float = 0.2,
        batch_size: int = 4,
        buffer_size: int = 128,
        n_observations_filter: Optional[List[int]] = None,
        gt_filter: Optional[Tuple] = None,
        seed: int = 42,
        save_every: int = 50,
        overwrite: bool = False
    ):
        self.patience = 100
        self.patience_counter = 0
        self.device = device
        self.output_dir = Path(output_dir)
        self.checkpoint_dir = Path(checkpoint_dir)
        self.save_every = save_every
        self.reward_history = deque(maxlen=500)

        self._check_output_directories(overwrite)
        
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # self._set_seed(seed)
        self.dataset_path = dataset_path
        
        print("=" * 60)
        print("加载数据集...")
        if isinstance(dataset_path, str):
            with open(dataset_path, 'r') as f:
                self.complete_dataset = json.load(f)
            self.all_observation_sets = self._load_and_filter_dataset(n_observations_filter, gt_filter)
        else:
            self.complete_dataset = []
            self.all_observation_sets = []
            for path in dataset_path:
                print(f"加载数据集文件: {path}")
                with open(path, 'r') as f:
                    data = json.load(f)
                self.complete_dataset.append(data)
                sets = []
                if 'datasets_by_n_observations' in data:
                    for ds in data['datasets_by_n_observations'].values():
                        sets.extend(ds)
                elif 'datasets' in data:
                    sets = data['datasets']
                self.all_observation_sets.extend(sets)
            print(f"已加载 {len(self.all_observation_sets)} 个 observation sets 来自 {len(dataset_path)} 个文件。")

        self.teacher_llm = teacher_llm
        
        print("\n加载学生模型...")
        self.tokenizer = AutoTokenizer.from_pretrained(student_model_name, padding_side="left")
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        base_model = AutoModelForCausalLM.from_pretrained(
            student_model_name,
            load_in_8bit=True,
            device_map="auto",
            torch_dtype=torch.float16
        )

        base_model = prepare_model_for_kbit_training(
            base_model,
            use_gradient_checkpointing=True
        )

        base_model.gradient_checkpointing_enable()

        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=8,
            lora_alpha=16,
            lora_dropout=0.1,
            target_modules=["q_proj", "v_proj"],
            bias="none"
        )

        self.student_model = get_peft_model(base_model, lora_config)

        self.student_model.config.use_cache = False

        self.student_model.print_trainable_parameters()

        
        if device != "cuda":
            self.student_model = self.student_model.to(device)
        
        self.student_model.train()
        
        self.max_length = max_length
        self.learning_rate = learning_rate
        self.kd_weight = kd_weight
        self.ppo_clip_epsilon = ppo_clip_epsilon
        self.batch_size = batch_size
        self.buffer_size = buffer_size
        
        self.optimizer = bnb.optim.AdamW8bit(
            self.student_model.parameters(), 
            lr=learning_rate, 
            weight_decay=0.01, 
            betas=(0.9, 0.999), 
            eps=1e-8
        )
        self.ppo_buffer = PPOBuffer(buffer_size=buffer_size)
        
        self.global_step = 0
        self.best_metrics = {'valid_rate': 0.0, 'recovery_rate': 0.0, 'parse_success_rate': 0.0}
        self.best_valid_rate = 0.0
        
        self.current_stage = 0
        self.kd_episodes_completed = 0
        self.rl_episodes_completed = 0
        
        print("✓ 训练器初始化完成")
        print("=" * 60)

    def adaptive_gt_sample_k(self, n_compatible_graphs: int, min_k: int = 1, max_k: int = 20, threshold_low: int = 3, threshold_high: int = 20) -> int:
        if max_k < min_k:
            min_k, max_k = max_k, min_k

        if threshold_high <= threshold_low:
            threshold_high = threshold_low + 1

        n = n_compatible_graphs
        min_k = int(min_k)
        max_k = int(max_k)

        if n <= threshold_low:
            return n
        if n >= threshold_high:
            return max_k

        t = (n - threshold_low) / (threshold_high - threshold_low)
        k_float = max_k + (min_k - max_k) * t
        k = round(k_float)

        return max(min_k, min(k, max_k))


    def _check_output_directories(self, overwrite: bool):
        """检查输出目录是否存在文件"""
        dirs_to_check = [self.output_dir, self.checkpoint_dir]
        
        for dir_path in dirs_to_check:
            if dir_path.exists() and any(dir_path.iterdir()):
                if overwrite:
                    print(f"⚠️  目录 {dir_path} 已存在且包含文件, 将被清空...")
                    shutil.rmtree(dir_path)
                    print(f"✓ 已清空 {dir_path}")
                else:
                    print(f"❌ 错误: 目录 {dir_path} 已存在且包含文件")
                    print(f"   请使用 --overwrite 参数来覆盖, 或手动清空该目录")
                    sys.exit(1)
    
    def _set_seed(self, seed: int):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    
    def _load_and_filter_dataset(self, n_observations_filter, gt_filter):
        all_sets = []
        if 'datasets_by_n_observations' in self.complete_dataset:
            for datasets in self.complete_dataset['datasets_by_n_observations'].values():
                all_sets.extend(datasets)
        elif 'datasets' in self.complete_dataset:
            all_sets = self.complete_dataset['datasets']
        
        filtered_sets = all_sets
        
        if n_observations_filter:
            filtered_sets = [s for s in filtered_sets if s.get('n_observations') in n_observations_filter]
            print(f"应用 n_observations 过滤: {len(filtered_sets)} 个样本")
        
        if gt_filter:
            if gt_filter[1] is not None:
                min_gt, max_gt = gt_filter
                filtered_sets = [s for s in filtered_sets if min_gt <= s.get('n_compatible_graphs', 0) <= max_gt]
            else:
                allowed = gt_filter[0] if isinstance(gt_filter[0], list) else []
                filtered_sets = [s for s in filtered_sets if s.get('n_compatible_graphs', 0) in allowed]
            print(f"应用 GT 过滤: {len(filtered_sets)} 个样本")
        
        return filtered_sets

    def create_prompt(self, observations: List[Dict]) -> str:
        """Create structured LLM prompt for enumerating all valid causal DAGs."""
        nodes_str = ", ".join(self.nodes)
        obs_block = "\n".join(obs["string"] for obs in observations)

        mentioned = set()
        for s in observations:
            text = s["string"]
            for n in self.nodes:
                if f"Perturb({n})" in text:
                    mentioned.add(n)

        unmentioned = [n for n in self.nodes if n not in mentioned]

        unconstrained_note = ""
        if unmentioned:
            unconstrained_note = (
                "\nNote:\n"
                f"- The following nodes are NOT mentioned in any observation:\n  {', '.join(unmentioned)}\n"
                "- These nodes have no observational constraints and may freely connect to others, "
                "as long as the graph remains acyclic and within the edge limit."
            )

        constraint_info = ""
        if self.max_edges:
            constraint_info = f"\nConstraint: The graph should have at most {self.max_edges} edges."

        prompt = f"""
        You are given observations from perturbation experiments on a causal system.

        Semantics:
        - When a node is perturbed, the perturbed node takes value 0.
        - A node becomes 1 if it is a downstream descendant of the perturbed node in the causal graph.
        - All other nodes remain 0.

        Task:
        Enumerate **all possible directed acyclic graphs (DAGs)** over the listed nodes
        that are consistent with the observations above.

        Formatting rules:
        1. Use only the listed Nodes ***{nodes_str}***.
        2. The graph must be acyclic (no self-loops or cycles).
        3. Each valid graph must satisfy all observations.
        4. Do NOT include any explanations, comments, or summaries.
        5. There should be no loops (like A->A), and the output should not be a graph like A->B->C or A->B->C->D and so on.
        6. Only characters appearing in Nodes, and "->", "Graph:  ", "Graph: No edges", and " " are allowed. Other characters are not permitted.
        7. In particular, the exclamation mark "!" is absolutely forbidden to be output.
        8. There have some examples.
            Example 1
            Input:
            Nodes: A, B, C
            Observations:
            - Perturb(A) -> A=0, B=1, C=1

            Output:
            Graph: A->B, A->C
            Graph: A->B, A->C, B->C
            Graph: A->B, A->C, C->B

            Example 2
            Input:
            Nodes: X, Y
            Observations:
            - Perturb(X) -> X=0, Y=0
            - Perturb(Y) -> X=0, Y=0

            Output:
            Graph: No edges

        Now produce the output for the current input:    

        <question> Nodes: {nodes_str}{constraint_info}

        Observations:
        {obs_block}

        {unconstrained_note} <question>
        """
        return dedent(prompt).strip()


    
    def parse_llm_response(self, response: str) -> Optional[CausalGraph]:
        """解析LLM响应为因果图"""
        if not isinstance(response, str) or len(response.strip()) == 0:
            return None
        
        s = response.replace("```", "").strip()

        m = re.search(r'(?i)\bgraph\s*:\s*(.+?)(?:\n|$)', s, flags=re.MULTILINE)
        if m:
            line = m.group(1).strip()
        else:
            lines = [l.strip() for l in s.splitlines() if l.strip()]
            if not lines:
                return None
            line = lines[0]
        
        if not line:
            return None

        if (line.startswith('"') and line.endswith('"')) or (line.startswith("'") and line.endswith("'")):
            line = line[1:-1].strip()

        line = line.replace("→", "->").replace("-->", "->").replace("=>", "->")
        line = line.rstrip(" .;,")

        if re.search(r'\b(no\s+edges?|empty|none|null)\b', line, re.I):
            return CausalGraph(nodes=self.nodes, edges=[])

        parts = [p.strip() for p in line.split(",") if p.strip()]
        if not parts:
            return None
        
        edges = []
        for part in parts:
            m = re.fullmatch(r'([A-Za-z0-9_]+)\s*->\s*([A-Za-z0-9_]+)', part)
            if not m:
                return None
            u, v = m.group(1), m.group(2)
            if u not in self.nodes or v not in self.nodes or u == v:
                return None
            edges.append((u, v))

        edges = list(dict.fromkeys(edges))

        if self.max_edges is not None and len(edges) > self.max_edges:
            return None

        G = nx.DiGraph()
        G.add_nodes_from(self.nodes)
        G.add_edges_from(edges)
        if not nx.is_directed_acyclic_graph(G):
            return None
        
        return CausalGraph(nodes=self.nodes, edges=edges)
    
    def validate_hypothesis(self, hypothesis: CausalGraph, observations: List[Dict]) -> bool:
        """验证假设是否满足所有观测"""
        for obs_dict in observations:
            perturbed_node = obs_dict['perturbed_node']
            expected_effects = obs_dict['effects']
            hypothesis_obs = CausalDatasetGenerator.get_perturbation_effects(hypothesis, perturbed_node)
            if hypothesis_obs.effects != expected_effects:
                return False
        return True
    
    def compute_reward(self, hypothesis: Optional[CausalGraph], observations: List[Dict], ground_truths: List[CausalGraph], response: str = "") -> float:

        if hypothesis is None:
            format_reward = -200.0

            if response and "graph" in response.lower():
                format_reward += 50.0
            
            return format_reward

        format_reward = 200.0

        if response and response.strip().startswith("Graph:"):
            format_reward += 50.0

        if response and len(response.strip().split('\n')) == 1:
            format_reward += 60.0

        total_obs = len(observations)
        correct_obs = 0
        
        for obs_dict in observations:
            try:
                hyp_effects = CausalDatasetGenerator.get_perturbation_effects(
                    hypothesis, obs_dict['perturbed_node']
                ).effects
                if hyp_effects == obs_dict['effects']:
                    correct_obs += 1
            except:
                pass
        
        if total_obs > 0:
            obs_accuracy = correct_obs / total_obs
        else:
            obs_accuracy = 0.0

        if obs_accuracy == 1.0:
            obs_reward = 500.0
        elif obs_accuracy >= 0.8:
            obs_reward = 400.0 + 400.0 * (obs_accuracy - 0.8) / 0.2
        elif obs_accuracy >= 0.5:
            obs_reward = 100.0 * (obs_accuracy - 0.5) / 0.3
        elif obs_accuracy >= 0.3:
            obs_reward = -100.0 + 200.0 * (obs_accuracy - 0.3) / 0.2
        else:
            obs_reward = -100.0 + 50.0 * (obs_accuracy / 0.3)

        gt_hashes = {g.get_hash() for g in ground_truths}
        
        if hypothesis.get_hash() in gt_hashes:
            struct_reward = 500.0
        else:
            hyp_edges = set(hypothesis.edges)
            max_overlap = 0.0
            
            for gt in ground_truths:
                if len(gt.edges) > 0:
                    common_edges = len(hyp_edges & set(gt.edges))
                    total_edges = len(hyp_edges | set(gt.edges))
                    if total_edges > 0:
                        overlap = common_edges / total_edges
                        max_overlap = max(max_overlap, overlap)

            struct_reward = max_overlap * 100.0

            if ground_truths:
                avg_gt_edges = np.mean([len(g.edges) for g in ground_truths])
                edge_diff = abs(len(hypothesis.edges) - avg_gt_edges)
                if edge_diff <= 1:
                    struct_reward += 120.0
                elif edge_diff <= 2:
                    struct_reward += 80.0
                elif edge_diff <= 3:
                    struct_reward += 40.0
        
        complexity_reward = 0.0
        
        if self.max_edges and self.max_edges > 0:
            edge_ratio = len(hypothesis.edges) / self.max_edges

            if 0.4 <= edge_ratio <= 0.7:
                complexity_reward = 100.0
            elif 0.2 <= edge_ratio < 0.4:
                complexity_reward = 50.0 + 50.0 * (edge_ratio - 0.2) / 0.2
            elif 0.7 < edge_ratio <= 0.9:
                complexity_reward = 50.0 - 50.0 * (edge_ratio - 0.7) / 0.2
            elif edge_ratio > 1.0:
                complexity_reward = -100.0
            elif edge_ratio < 0.2:
                complexity_reward = -50.0 + 75.0 * (edge_ratio / 0.2)
            else:
                complexity_reward = -25.0 - 25.0 * (edge_ratio - 0.9) / 0.1
        
        repetition_penalty = 0.0
        
        if response:
            graph_lines = re.findall(r'(?i)graph\s*:\s*(.+?)(?:\n|$)', response, flags=re.MULTILINE)
            
            if len(graph_lines) > 1:
                normalized_graphs = []
                for line in graph_lines:
                    normalized = line.replace("→", "->").replace("-->", "->").replace("=>", "->")
                    normalized = normalized.strip().lower()
                    edges = sorted([e.strip() for e in normalized.split(",") if e.strip()])
                    normalized_graphs.append(",".join(edges))
                
                unique_count = len(set(normalized_graphs))
                duplicate_count = len(normalized_graphs) - unique_count
                
                if duplicate_count > 0:
                    repetition_penalty = -min(50 * duplicate_count, 200.0)
        
        total_reward = format_reward + obs_reward + struct_reward + complexity_reward + repetition_penalty
        
        total_reward = np.clip(total_reward, -700.0, 500.0)
        
        return float(total_reward)
    
    def train_kd_phase(self, n_episodes: int = 100, eval_every: int = 10, log_every: int = 5, start_episode: int = 0):
        """知识蒸馏训练阶段 - 纯监督学习"""
        print("\n" + "=" * 60)
        print(f"开始知识蒸馏训练... (从 Episode {start_episode+1} 开始)")
        print("=" * 60)
        
        teacher_success_count = 0
        teacher_total_count = 0
        
        for episode in range(start_episode, n_episodes):
            obs_set = random.choice(self.all_observation_sets)
            prompt = self.create_prompt(obs_set['observations'])
            ground_truths = [CausalGraph.from_dict(g) for g in obs_set['ground_truth_graphs']]

            if not self.teacher_llm:
                print("⚠️ 没有教师模型, 跳过KD训练")
                break
            
            try:
                teacher_response = self.teacher_llm.query(prompt)
                teacher_total_count += 1
            except Exception as e:
                print(f"⚠️ 教师模型查询失败: {e}")
                continue

            teacher_hypothesis = self.parse_llm_response(teacher_response)
            teacher_is_valid = (
                teacher_hypothesis is not None and 
                self.validate_hypothesis(teacher_hypothesis, obs_set['observations'])
            )

            if not teacher_is_valid:
                print(f"Episode {episode + 1}/{n_episodes} | ✗ Teacher Invalid - Skipped")
                continue
            
            teacher_success_count += 1

            full_prompt = prompt + "\n" + teacher_response

            prompt_encoding = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=self.max_length,
            )

            teacher_encoding = self.tokenizer(
                teacher_response,
                return_tensors="pt",
                truncation=True,
                max_length=self.max_length,
            )

            input_ids = torch.cat([prompt_encoding['input_ids'], teacher_encoding['input_ids']], dim=1)
            attention_mask = torch.cat([prompt_encoding['attention_mask'], teacher_encoding['attention_mask']], dim=1)

            labels = input_ids.clone()
            labels[:, :prompt_encoding['input_ids'].size(1)] = -100
            
            try:
                outputs = self.student_model(
                    input_ids=input_ids.to(self.device),
                    attention_mask=attention_mask.to(self.device),
                    labels=labels.to(self.device)
                )

                loss = outputs.loss

                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.student_model.parameters(), 1.0)
                self.optimizer.step()
                
                self.global_step += 1
                self.kd_episodes_completed = episode + 1
                
                if (episode + 1) % log_every == 0:
                    teacher_success_rate = teacher_success_count / teacher_total_count if teacher_total_count > 0 else 0
                    print(f"\nEpisode {episode + 1}/{n_episodes} | ✓ Teacher Valid")
                    print(f"Loss: {loss.item():.4f} | Teacher Success Rate: {teacher_success_rate:.2%}")
                
            except Exception as e:
                print(f"⚠️ 训练更新失败: {e}")
                continue

            if (episode + 1) % eval_every == 0:
                valid_rate = self._evaluate_and_save(episode + 1, phase="KD")
                
                if valid_rate > self.best_valid_rate:
                    self.best_valid_rate = valid_rate
                    self.patience_counter = 0
                else:
                    self.patience_counter += 1
                    print(f"Valid rate 未提升 ({self.patience_counter}/{self.patience})")
                    
                    if self.patience_counter >= self.patience:
                        print(f"早停触发! KD训练在 Episode {episode+1} 停止")
                        break

            if (episode + 1) % self.save_every == 0:
                self._save_checkpoint(episode + 1, phase="KD")
        
        print(f"\n✓ 知识蒸馏训练完成")
        print(f"教师成功率: {teacher_success_count}/{teacher_total_count} = {teacher_success_count/teacher_total_count if teacher_total_count > 0 else 0:.2%}")
    
    def train_rl_phase(self, n_episodes: int = 500, eval_every: int = 25, log_every: int = 10, kd_every: int = 50, ppo_epochs: int = 1, start_episode: int = 0):
        """强化学习训练阶段 - PPO"""
        print("\n" + "=" * 60)
        print(f"开始强化学习训练 (PPO)... (从 Episode {start_episode+1} 开始)")
        print("=" * 60)
        
        episode_rewards = []
        episode_parse_success = []
        
        for episode in range(start_episode, n_episodes):
            obs_set = random.choice(self.all_observation_sets)
            ground_truths = [CausalGraph.from_dict(g) for g in obs_set['ground_truth_graphs']]
            
            prompt = self.create_prompt(obs_set['observations'])

            response, log_prob = generate_with_log_prob(
                self.student_model, self.tokenizer, prompt, self.device, max_new_tokens=32
            )

            hypothesis = self.parse_llm_response(response)
            reward = self.compute_reward(hypothesis, obs_set['observations'], ground_truths, response)
            
            episode_rewards.append(reward)
            episode_parse_success.append(1 if hypothesis is not None else 0)
            self.reward_history.append(reward)

            self.ppo_buffer.add(prompt, response, log_prob, reward)

            if len(self.ppo_buffer.prompts) >= self.buffer_size:
                print(f"\n  [Episode {episode + 1}] 执行 PPO 更新 (Buffer Size: {len(self.ppo_buffer.prompts)})...")
                self.ppo_buffer.compute_advantages()
                
                for ppo_epoch in range(ppo_epochs):
                    epoch_losses = []
                    batch_count = 0
                    
                    for batch in self.ppo_buffer.get_batches(self.batch_size):
                        loss = ppo_update(
                            self.student_model,
                            self.tokenizer,
                            self.optimizer,
                            batch,
                            self.device,
                            self.ppo_clip_epsilon
                        )
                        
                        if loss > 0:
                            epoch_losses.append(loss)
                        batch_count += 1
                    
                    if epoch_losses:
                        avg_loss = np.mean(epoch_losses)
                        print(f"    PPO Epoch {ppo_epoch + 1}/{ppo_epochs} | Loss: {avg_loss:.6f} | Valid Batches: {len(epoch_losses)}/{batch_count}")
                    else:
                        print(f"    PPO Epoch {ppo_epoch + 1}/{ppo_epochs} | No valid loss (all samples failed)")
                
                self.ppo_buffer.clear()
            
            self.global_step += 1
            self.rl_episodes_completed = episode + 1

            if (episode + 1) % kd_every == 0 and self.teacher_llm:
                print(f"\n  [Episode {episode + 1}] 执行知识蒸馏...")
                try:
                    teacher_response = self.teacher_llm.query(prompt)
                    teacher_hypothesis = self.parse_llm_response(teacher_response)
                    
                    if teacher_hypothesis and self.validate_hypothesis(teacher_hypothesis, obs_set['observations']):
                        full_prompt = prompt + "\n" + teacher_response
                        encoding = self.tokenizer(
                            full_prompt, 
                            return_tensors="pt", 
                            truncation=False,
                            max_length=self.max_length, 
                            padding="max_length"
                        ).to(self.device)
                        
                        outputs = self.student_model(
                            input_ids=encoding['input_ids'],
                            attention_mask=encoding['attention_mask'],
                            labels=encoding['input_ids']
                        )
                        
                        kd_loss = outputs.loss
                        self.optimizer.zero_grad()
                        (kd_loss * self.kd_weight).backward()
                        torch.nn.utils.clip_grad_norm_(self.student_model.parameters(), 1.0)
                        self.optimizer.step()
                        print(f"    KD Loss: {kd_loss.item():.4f} ✓")
                    else:
                        print(f"    KD Skipped (Teacher Invalid)")
                except Exception as e:
                    print(f"    KD 失败: {e}")

            if (episode + 1) % log_every == 0:
                avg_reward = np.mean(episode_rewards[-log_every:])
                avg_parse = np.mean(episode_parse_success[-log_every:])
                print(f"\n{'=' * 50}")
                print(f"Episode {episode + 1}/{n_episodes}")
                print(f"Avg Reward: {avg_reward:.2f} | Current: {reward:.2f}")
                print(f"Parse Success Rate: {avg_parse:.2%}")
                print(f"Response: {response[:100]}...")
                print(f"Parsed: {'✓' if hypothesis else '✗'}")
                if hypothesis:
                    is_valid = self.validate_hypothesis(hypothesis, obs_set['observations'])
                    print(f"Valid: {'✓' if is_valid else '✗'}")

            if (episode + 1) % eval_every == 0:
                self._evaluate_and_save(episode + 1, phase="RL")

            if (episode + 1) % self.save_every == 0:
                self._save_checkpoint(episode + 1, phase="RL")
        
        print("\n✓ 强化学习训练完成")
        print(f"最终平均奖励: {np.mean(episode_rewards[-100:]):.2f}")
        print(f"最终解析成功率: {np.mean(episode_parse_success[-100:]):.2%}")
    
    def _evaluate_and_save(self, episode: int, phase: str = ""):
        """评估并保存模型"""
        print(f"\n{'=' * 40}\n评估 (Episode {episode}, Phase: {phase})\n{'=' * 40}")

        self.student_model.eval()
        
        eval_samples = random.sample(self.all_observation_sets, min(10, len(self.all_observation_sets)))
        
        valid_count = parse_success_count = total_recovered = total_gts = 0
        eval_rewards = []
        sample_responses = []

        for i, obs_set in enumerate(eval_samples):
            prompt = self.create_prompt(obs_set['observations'])
            response, _ = generate_with_log_prob(self.student_model, self.tokenizer, prompt, self.device)
            hypothesis = self.parse_llm_response(response)
            
            ground_truths = [CausalGraph.from_dict(g) for g in obs_set['ground_truth_graphs']]
            reward = self.compute_reward(hypothesis, obs_set['observations'], ground_truths, response)
            eval_rewards.append(reward)
            
            if hypothesis:
                parse_success_count += 1
                if self.validate_hypothesis(hypothesis, obs_set['observations']):
                    valid_count += 1
                
                gt_hashes = {g.get_hash() for g in ground_truths}
                if hypothesis.get_hash() in gt_hashes:
                    total_recovered += 1
                total_gts += len(ground_truths)

            if i < 5:
                sample_responses.append({
                    'response': response,
                    'parsed': hypothesis is not None
                })
        
        n = len(eval_samples)
        parse_rate = parse_success_count / n
        valid_rate = valid_count / n
        recovery_rate = total_recovered / total_gts if total_gts > 0 else 0.0
        avg_reward = np.mean(eval_rewards)
        
        print("\n样本响应示例:")
        for i, sample in enumerate(sample_responses):
            print(f"  [{i+1}] Response:\n  {sample['response']}")
            print(f"  [{i+1}] Parsed: {'✓' if sample['parsed'] else '✗'}\n")

        print(f"Parse: {parse_rate:.4f} | Valid: {valid_rate:.4f} | Recovery: {recovery_rate:.4f}")
        print(f"Avg Reward: {avg_reward:.2f}")
        
        if valid_rate > self.best_metrics['valid_rate']:
            self.best_metrics = {
                'valid_rate': valid_rate, 
                'recovery_rate': recovery_rate, 
                'parse_success_rate': parse_rate,
                'avg_reward': avg_reward
            }
            save_path = self.output_dir / f"best_model_{phase}_ep{episode}"
            # self.student_model.save_pretrained(save_path)
            merged_model = self.student_model.merge_and_unload()
            merged_model.save_pretrained(save_path)
            self.tokenizer.save_pretrained(save_path)
            print(f"✓ 保存最佳模型到: {save_path}\n")

        self.student_model.train()

        return valid_rate
    
    def _save_checkpoint(self, episode: int, phase: str = ""):
        """保存检查点"""
        checkpoint = {
            'episode': episode, 
            'phase': phase, 
            'global_step': self.global_step,
            'best_metrics': self.best_metrics,
            'best_valid_rate': self.best_valid_rate,
            'model_state_dict': self.student_model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'current_stage': self.current_stage,
            'kd_episodes_completed': self.kd_episodes_completed,
            'rl_episodes_completed': self.rl_episodes_completed,
        }
        checkpoint_path = self.checkpoint_dir / f"checkpoint_{phase}_ep{episode}.pt"
        torch.save(checkpoint, checkpoint_path)
        print(f"✓ 保存检查点到: {checkpoint_path}")
    
    def load_checkpoint(self, checkpoint_path: str):
        """加载检查点"""
        print(f"加载检查点: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.student_model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.global_step = checkpoint['global_step']
        self.best_metrics = checkpoint['best_metrics']
        self.best_valid_rate = checkpoint.get('best_valid_rate', 0.0)
        self.current_stage = checkpoint.get('current_stage', 0)
        self.kd_episodes_completed = checkpoint.get('kd_episodes_completed', 0)
        self.rl_episodes_completed = checkpoint.get('rl_episodes_completed', 0)
        print(f"Episode: {checkpoint['episode']} | Phase: {checkpoint['phase']}")
        print(f"Current Stage: {self.current_stage}")
        print(f"Best Valid Rate: {self.best_valid_rate:.4f}")
        print("✓ 检查点加载完成")
    
    def train_mixed_phase(self, n_episodes: int = 500, eval_every: int = 25, log_every: int = 10, ppo_epochs: int = 1, start_episode: int = 0, reward_threshold: float = -100.0, gt_sample_k: int = 3):
        print("\n" + "=" * 60)
        print(f"开始混合训练 (三阶段课程学习)... (从 Episode {start_episode+1} 开始)")
        print(f"RL质量门槛: reward > {reward_threshold}")
        print("=" * 60)

        phase_1_end = int(n_episodes * 0.3)
        phase_2_end = int(n_episodes * 0.6)
        
        print(f"\n训练阶段划分: ")
        print(f"  Phase 1 (纯KD): Episodes 1-{phase_1_end}")
        print(f"  Phase 2 (KD+GT): Episodes {phase_1_end+1}-{phase_2_end}")
        print(f"  Phase 3 (完整混合): Episodes {phase_2_end+1}-{n_episodes}\n")
        
        teacher_success_count = 0
        teacher_total_count = 0
        rl_update_count = 0
        gt_supervised_count = 0
        kd_update_count = 0
        phase1_skip_count = 0
        
        episode_rewards = []
        episode_parse_success = []
        kd_losses = []
        gt_losses = []
        
        for episode in range(start_episode, n_episodes):
            obs_set = random.choice(self.all_observation_sets)
            ground_truths = [CausalGraph.from_dict(g) for g in obs_set['ground_truth_graphs']]
            prompt = self.create_prompt(obs_set['observations'])

            strategy = "Unknown"
            reward = 0.0
            hypothesis = None
            response = ""

            teacher_valid = False
            teacher_response = None
            if self.teacher_llm:
                try:
                    teacher_response = self.teacher_llm.query(prompt)
                    teacher_hypothesis = self.parse_llm_response(teacher_response)
                    teacher_total_count += 1
                    teacher_valid = (
                        teacher_hypothesis is not None and 
                        self.validate_hypothesis(teacher_hypothesis, obs_set['observations'])
                    )
                except Exception as e:
                    if (episode + 1) % log_every == 0:
                        print(f"⚠️ 教师查询失败: {e}")

            if teacher_valid:
                strategy = "KD (Teacher)"
                teacher_success_count += 1
                response = teacher_response

                full_text = prompt + "\n\nOutput:\n" + teacher_response

                full_encoding = self.tokenizer(
                    full_text,
                    return_tensors="pt",
                    truncation=True,
                    max_length=self.max_length,
                ).to(self.device)

                prompt_with_marker = prompt + "\n\nOutput:\n"

                prompt_encoding = self.tokenizer(
                    prompt_with_marker,
                    return_tensors="pt",
                    truncation=True,
                    max_length=self.max_length,
                )

                prompt_length = len(prompt_encoding)
                labels = full_encoding['input_ids'].clone()
                labels[:, :prompt_length] = -100
                
                try:
                    outputs = self.student_model(
                        input_ids=full_encoding['input_ids'],
                        attention_mask=full_encoding['attention_mask'],
                        labels=labels
                    )
                    
                    kd_loss = outputs.loss

                    teacher_hypotheses = self.parse_llm_response(teacher_response)
                    reward = self.compute_reward(teacher_hypotheses, obs_set['observations'], ground_truths, teacher_response)

                    reward_weight = torch.sigmoid(torch.tensor(reward / 100.0, device=self.device))
                    reward_weight = torch.clamp(reward_weight, 0.1, 2.0)
                    
                    weighted_loss = kd_loss * reward_weight
                    
                    self.optimizer.zero_grad()
                    weighted_loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.student_model.parameters(), 1.0)
                    self.optimizer.step()
                    
                    kd_update_count += 1
                    kd_losses.append(kd_loss.item())
                    episode_rewards.append(reward)
                    episode_parse_success.append(1)
                    
                    if (episode + 1) % log_every == 0:
                        print(f"  [KD] Loss: {kd_loss.item():.4f} | Weighted: {weighted_loss.item():.4f} | Weight: {reward_weight.item():.3f}")
                    
                except Exception as e:
                    print(f"⚠️ KD更新失败: {e}")
                    reward = -500.0
                    episode_rewards.append(reward)
                    episode_parse_success.append(0)
                    continue
            
            else:
                if episode < phase_1_end:
                    strategy = "Skip (Phase 1: Teacher Only)"
                    phase1_skip_count += 1
                    reward = -500.0
                    episode_rewards.append(reward)
                    episode_parse_success.append(0)
                    
                    if (episode + 1) % log_every == 0:
                        print(f"  [Phase 1] Teacher失败, 跳过样本 (已跳过: {phase1_skip_count})")
                    continue
                
                elif episode < phase_2_end:
                    strategy = "GT Supervised (Phase 2)"
                    
                    n_compatible = obs_set.get('n_compatible_graphs', len(ground_truths))
                    adaptive_k = self.adaptive_gt_sample_k(n_compatible)
                    sampled_gts = random.sample(ground_truths, min(adaptive_k, len(ground_truths)))

                    gt_responses = []
                    for gt in sampled_gts:
                        if len(gt.edges) == 0:
                            gt_responses.append("Graph: No edges")
                        else:
                            edge_strs = [f"{u}->{v}" for u, v in gt.edges]
                            gt_responses.append("Graph: " + ", ".join(edge_strs))

                    full_gt_response = "\n".join(gt_responses)

                    full_text = prompt + "\n\n" + full_gt_response
                    full_encoding = self.tokenizer(
                        full_text,
                        return_tensors="pt",
                        truncation=True,
                        max_length=self.max_length,
                    ).to(self.device)

                    prompt_encoding = self.tokenizer(
                        prompt,
                        return_tensors="pt",
                        truncation=True,
                        max_length=self.max_length,
                    )
                    prompt_length = prompt_encoding['input_ids'].shape[1]

                    labels = full_encoding['input_ids'].clone()
                    labels[:, :prompt_length] = -100

                    try:
                        outputs = self.student_model(
                            input_ids=full_encoding['input_ids'],
                            attention_mask=full_encoding['attention_mask'],
                            labels=labels
                        )
                        
                        gt_loss = outputs.loss

                        reward_weight = torch.tensor(1.5, device=self.device)
                        weighted_loss = gt_loss * reward_weight
                        
                        self.optimizer.zero_grad()
                        weighted_loss.backward()
                        torch.nn.utils.clip_grad_norm_(self.student_model.parameters(), 0.5)
                        self.optimizer.step()
                        
                        gt_losses.append(gt_loss.item())
                        gt_supervised_count += 1

                        reward = self.compute_reward(sampled_gts, obs_set['observations'], ground_truths, full_gt_response)
                        episode_rewards.append(reward)
                        episode_parse_success.append(1)
                        
                        if (episode + 1) % log_every == 0:
                            print(f"  [Phase 2 GT] Loss: {gt_loss.item():.4f} | Weighted: {weighted_loss.item():.4f} | Graphs: {len(sampled_gts)}")

                    except Exception as e:
                        print(f"⚠️ Phase 2 GT更新失败: {e}")
                        reward = -500.0
                        episode_rewards.append(reward)
                        episode_parse_success.append(0)
                        continue
                
                else:
                    strategy = "Student Explore (Phase 3)"
                    
                    response, log_prob = generate_with_log_prob(
                        self.student_model, self.tokenizer, prompt, self.device, max_new_tokens=32
                    )
                    
                    hypotheses = self.parse_llm_response(response)
                    reward = self.compute_reward(hypotheses, obs_set['observations'], ground_truths, response)
                    
                    episode_rewards.append(reward)
                    episode_parse_success.append(1 if hypotheses else 0)
                    self.reward_history.append(reward)
                    
                    if reward > reward_threshold:
                        strategy = "RL Update (Phase 3)"
                        self.ppo_buffer.add(prompt, response, log_prob, reward)
                        rl_update_count += 1
                        
                    else:
                        strategy = "GT Supervised (Phase 3)"
                        
                        n_compatible = obs_set.get('n_compatible_graphs', len(ground_truths))
                        adaptive_k = self.adaptive_gt_sample_k(n_compatible)
                        sampled_gts = random.sample(ground_truths, min(adaptive_k, len(ground_truths)))

                        gt_responses = []
                        for gt in sampled_gts:
                            if len(gt.edges) == 0:
                                gt_responses.append("Graph: No edges")
                            else:
                                edge_strs = [f"{u}->{v}" for u, v in gt.edges]
                                gt_responses.append("Graph: " + ", ".join(edge_strs))

                        full_gt_response = "\n".join(gt_responses)

                        full_text = prompt + "\n\n" + full_gt_response
                        full_encoding = self.tokenizer(
                            full_text,
                            return_tensors="pt",
                            truncation=True,
                            max_length=self.max_length,
                        ).to(self.device)

                        prompt_encoding = self.tokenizer(
                            prompt,
                            return_tensors="pt",
                            truncation=True,
                            max_length=self.max_length,
                        )
                        prompt_length = prompt_encoding['input_ids'].shape[1]

                        labels = full_encoding['input_ids'].clone()
                        labels[:, :prompt_length] = -100

                        try:
                            outputs = self.student_model(
                                input_ids=full_encoding['input_ids'],
                                attention_mask=full_encoding['attention_mask'],
                                labels=labels
                            )
                            
                            gt_loss = outputs.loss

                            reward_weight = torch.sigmoid(torch.tensor(-reward / 100.0, device=self.device))
                            reward_weight = torch.clamp(reward_weight, 0.5, 2.5)
                            
                            weighted_loss = gt_loss * reward_weight
                            
                            self.optimizer.zero_grad()
                            weighted_loss.backward()
                            torch.nn.utils.clip_grad_norm_(self.student_model.parameters(), 0.5)
                            self.optimizer.step()
                            
                            gt_losses.append(gt_loss.item())
                            gt_supervised_count += 1
                            
                            if (episode + 1) % log_every == 0:
                                print(f"  [Phase 3 GT] Loss: {gt_loss.item():.4f} | Weighted: {weighted_loss.item():.4f} | Graphs: {len(sampled_gts)}")
                            
                        except Exception as e:
                            print(f"⚠️ Phase 3 GT更新失败: {e}")
                            continue

            if len(self.ppo_buffer.prompts) >= self.buffer_size:
                print(f"\n  [Episode {episode + 1}] 执行 PPO 更新 (Buffer: {len(self.ppo_buffer.prompts)}, RL样本: {rl_update_count})...")
                self.ppo_buffer.compute_advantages()
                
                for ppo_epoch in range(ppo_epochs):
                    epoch_losses = []
                    epoch_stats = []
                    
                    for batch in self.ppo_buffer.get_batches(self.batch_size):
                        loss, stats = ppo_update(
                            self.student_model,
                            self.tokenizer,
                            self.optimizer,
                            batch,
                            self.device,
                            self.ppo_clip_epsilon
                        )
                        
                        if loss > 0:
                            epoch_losses.append(loss)
                            epoch_stats.append(stats)
                    
                    if epoch_losses:
                        avg_loss = np.mean(epoch_losses)
                        avg_ratio = np.mean([s['ratio_mean'] for s in epoch_stats])
                        print(f"    PPO Epoch {ppo_epoch + 1}/{ppo_epochs} | Loss: {avg_loss:.6f} | Ratio: {avg_ratio:.4f}")
                    else:
                        print(f"    PPO Epoch {ppo_epoch + 1}/{ppo_epochs} | No valid updates")
                
                self.ppo_buffer.clear()
                rl_update_count = 0
            
            self.global_step += 1
            self.rl_episodes_completed = episode + 1
            
            if (episode + 1) % log_every == 0:
                avg_reward = np.mean(episode_rewards[-log_every:]) if len(episode_rewards) >= log_every else np.mean(episode_rewards) if episode_rewards else 0.0
                avg_parse = np.mean(episode_parse_success[-log_every:]) if len(episode_parse_success) >= log_every else np.mean(episode_parse_success) if episode_parse_success else 0.0
                teacher_rate = teacher_success_count / teacher_total_count if teacher_total_count > 0 else 0

                if episode < phase_1_end:
                    current_phase = "Phase 1 (纯KD)"
                elif episode < phase_2_end:
                    current_phase = "Phase 2 (KD+GT)"
                else:
                    current_phase = "Phase 3 (完整混合)"
                
                print(f"\n{'=' * 60}")
                print(f"Episode {episode + 1}/{n_episodes} | {current_phase}")
                print(f"策略: {strategy} | Reward: {reward:.2f}")
                print(f"统计: KD={kd_update_count} | GT={gt_supervised_count} | RL={len(self.ppo_buffer.prompts)} | Skip={phase1_skip_count}")
                print(f"教师成功率: {teacher_rate:.2%} ({teacher_success_count}/{teacher_total_count})")
                print(f"Avg Reward: {avg_reward:.2f} | Parse: {avg_parse:.2%}")
                if kd_losses:
                    print(f"KD Loss (最近): {np.mean(kd_losses[-10:]):.4f}")
                if gt_losses:
                    print(f"GT Loss (最近): {np.mean(gt_losses[-10:]):.4f}")
                print(f"Response Preview: {response[:80]}...")
                print(f"{'=' * 60}\n")
            
            if (episode + 1) % eval_every == 0:
                valid_rate = self._evaluate_and_save(episode + 1, phase="Mixed")
                
                # 早停
                if valid_rate > self.best_valid_rate:
                    self.best_valid_rate = valid_rate
                    self.patience_counter = 0
                else:
                    self.patience_counter += 1
                    print(f"Valid rate 未提升 ({self.patience_counter}/{self.patience})")
                    
                    if self.patience_counter >= self.patience:
                        print(f"早停触发! 混合训练在 Episode {episode+1} 停止")
                        break

            if (episode + 1) % self.save_every == 0:
                self._save_checkpoint(episode + 1, phase="Mixed")

        print("\n" + "=" * 60)
        print("✓ 混合训练完成")
        print(f"总Episodes: {episode + 1}")
        print(f"KD更新: {kd_update_count} ({kd_update_count/(episode+1)*100:.1f}%)")
        print(f"GT监督: {gt_supervised_count} ({gt_supervised_count/(episode+1)*100:.1f}%)")
        print(f"RL样本: {len(self.ppo_buffer.prompts)}")
        print(f"Phase 1 跳过: {phase1_skip_count}")
        teacher_rate = teacher_success_count / teacher_total_count if teacher_total_count > 0 else 0
        print(f"教师成功率: {teacher_success_count}/{teacher_total_count} = {teacher_rate:.2%}")
        print(f"最终平均奖励: {np.mean(episode_rewards[-100:]) if len(episode_rewards) >= 100 else np.mean(episode_rewards) if episode_rewards else 0:.2f}")
        print(f"最终解析成功率: {np.mean(episode_parse_success[-100:]) if len(episode_parse_success) >= 100 else np.mean(episode_parse_success) if episode_parse_success else 0:.2%}")
        print("=" * 60)

    def train(self, mode='mixed', kd_episodes=50, rl_episodes=100, mixed_episodes=500, resume_from=None, resume_skip_completed=False, reward_threshold=-100.0, gt_sample_k=3):
        """
        训练主函数
        Args:
            mode: 训练模式 'mixed'(混合), 'separate'(分离KD+RL), 'kd_only'(仅KD), 'rl_only'(仅RL)
            kd_episodes: KD阶段总episodes数 (仅separate模式)
            rl_episodes: RL阶段总episodes数 (仅separate模式)
            mixed_episodes: 混合训练总episodes数 (仅mixed模式)
            resume_from: 恢复训练的检查点路径
            resume_skip_completed: 是否跳过已完成的阶段
            reward_threshold: RL更新的质量门槛
            gt_sample_k: GT监督学习时采样的GT数量
        """
        if resume_from:
            self.load_checkpoint(resume_from)
            print(f"\n{'=' * 60}")
            print(f"从检查点恢复训练")
            print(f"已完成: Stage {self.current_stage}")
            print(f"跳过已完成阶段: {resume_skip_completed}")
            print(f"{'=' * 60}\n")
        
        dataset_list = (
            [self.dataset_path] if isinstance(self.dataset_path, str)
            else list(self.dataset_path)
        )

        print(f"\n{'=' * 80}")
        print(f"启动训练: 检测到 {len(dataset_list)} 个数据集")
        print(f"训练模式: {mode.upper()}")
        print(f"路径列表: {dataset_list}")
        print(f"{'=' * 80}\n")

        if len(dataset_list) == 1:
            dataset_path = dataset_list[0]
            print(f"\n【单数据集训练】 -> {dataset_path}\n")

            with open(dataset_path, 'r') as f:
                self.complete_dataset = json.load(f)
            self.metadata = self.complete_dataset.get('metadata', {})
            self.nodes = self.metadata.get('nodes', [])
            self.max_edges = self.metadata.get('max_edges', None)
            self.all_observation_sets = self._load_and_filter_dataset(None, None)

            print(f"节点数: {len(self.nodes)} | 样本数: {len(self.all_observation_sets)}")
            print(f"节点名称: {', '.join(self.nodes)}")

            if mode == 'mixed':
                print(f"\n【混合训练模式】")
                self.best_valid_rate = 0.0
                self.train_mixed_phase(
                    n_episodes=mixed_episodes, 
                    start_episode=0,
                    reward_threshold=reward_threshold
                )
                
            elif mode == 'separate':
                print(f"\n【分离训练模式 - KD + RL】")

                kd_start = 0
                if resume_from and resume_skip_completed:
                    if self.kd_episodes_completed >= kd_episodes:
                        print(f"KD阶段已完成, 跳过")
                        kd_start = kd_episodes
                    else:
                        kd_start = self.kd_episodes_completed
                        print(f"从 KD Episode {kd_start+1} 继续")
                
                if kd_start < kd_episodes:
                    print(f"【阶段 1 - KD 训练】")
                    self.best_valid_rate = 0.0
                    self.train_kd_phase(n_episodes=kd_episodes, start_episode=kd_start)

                best_kd_model_path = self.output_dir / f"best_model_KD_ep{self.kd_episodes_completed}"
                if best_kd_model_path.exists():
                    print(f"\n{'=' * 60}")
                    print(f"从KD最优模型恢复: {best_kd_model_path}")
                    print(f"{'=' * 60}")
                    self.student_model = AutoModelForCausalLM.from_pretrained(
                        best_kd_model_path,
                        dtype=torch.float32,
                        device_map="auto" if self.device == "cuda" else None
                    )

                    if self.device != "cuda":
                        self.student_model = self.student_model.to(self.device)
                    self.student_model.train()
                    self.optimizer = bnb.optim.AdamW8bit(
                        self.student_model.parameters(), 
                        lr=self.learning_rate, 
                        weight_decay=0.01, 
                        betas=(0.9, 0.999), 
                        eps=1e-8
                    )

                rl_start = 0
                if resume_from and resume_skip_completed:
                    if self.rl_episodes_completed >= rl_episodes:
                        print(f"RL阶段已完成, 跳过")
                        rl_start = rl_episodes
                    else:
                        rl_start = self.rl_episodes_completed
                        print(f"从 RL Episode {rl_start+1} 继续")
                
                if rl_start < rl_episodes:
                    print(f"【阶段 2 - RL 训练】")
                    self.train_rl_phase(n_episodes=rl_episodes, start_episode=rl_start)
            
            elif mode == 'kd_only':
                print(f"\n【纯KD训练模式】")
                self.best_valid_rate = 0.0
                self.train_kd_phase(n_episodes=kd_episodes, start_episode=0)
            
            elif mode == 'rl_only':
                print(f"\n【纯RL训练模式】")
                self.train_rl_phase(n_episodes=rl_episodes, start_episode=0)
            
            else:
                raise ValueError(f"不支持的训练模式: {mode}")

            print("\n✓ 单数据集训练完成。")

        else:
            print(f"\n【分阶段训练模式】共 {len(dataset_list)} 个阶段")
            
            start_stage = 0
            if resume_from and resume_skip_completed:
                start_stage = self.current_stage
                print(f"从 Stage {start_stage+1} 继续")
            
            for stage in range(start_stage, len(dataset_list)):
                dataset_path = dataset_list[stage]
                self.current_stage = stage
                
                print(f"\n{'#' * 70}")
                print(f"阶段 {stage + 1}/{len(dataset_list)}: {dataset_path}")
                print(f"{'#' * 70}")

                with open(dataset_path, 'r') as f:
                    self.complete_dataset = json.load(f)
                self.metadata = self.complete_dataset.get('metadata', {})
                self.nodes = self.metadata.get('nodes', [])
                self.max_edges = self.metadata.get('max_edges', None)
                self.all_observation_sets = self._load_and_filter_dataset(None, None)

                print(f"节点数: {len(self.nodes)} | 样本数: {len(self.all_observation_sets)}")
                print(f"节点名称: {', '.join(self.nodes)}\n")

                print(f"重置阶段评估指标...")
                self.best_valid_rate = 0.0
                self.best_metrics = {'valid_rate': 0.0, 'recovery_rate': 0.0, 'parse_success_rate': 0.0}
                self.patience_counter = 0
                print(f"✓ 已重置 best_valid_rate = 0.0\n")

                if stage > 0:
                    if mode == 'mixed':
                        prev_best_path = self.output_dir / f"best_model_Mixed_ep{mixed_episodes}"
                    else:
                        prev_best_path = self.output_dir / f"best_model_RL_ep{self.rl_episodes_completed}"
                    
                    if prev_best_path.exists():
                        print(f"从上一阶段最优模型恢复: {prev_best_path}")
                        self.student_model = AutoModelForCausalLM.from_pretrained(
                            prev_best_path,
                            dtype=torch.float32,
                            device_map="auto" if self.device == "cuda" else None
                        )
                        if self.device != "cuda":
                            self.student_model = self.student_model.to(self.device)
                        self.student_model.train()
                        self.optimizer = bnb.optim.AdamW8bit(
                            self.student_model.parameters(), 
                            lr=self.learning_rate, 
                            weight_decay=0.01, 
                            betas=(0.9, 0.999), 
                            eps=1e-8
                        )

                if mode == 'mixed':
                    print(f"【阶段 {stage + 1} - 混合训练】episodes = {mixed_episodes}")
                    self.best_valid_rate = 0.0
                    self.train_mixed_phase(
                        n_episodes=mixed_episodes, 
                        start_episode=0,
                        reward_threshold=reward_threshold
                    )
                    
                elif mode == 'separate':
                    print(f"【阶段 {stage + 1} - KD 训练】episodes = {kd_episodes}")
                    self.best_valid_rate = 0.0
                    self.train_kd_phase(n_episodes=kd_episodes, start_episode=0)
                    
                    print(f"\n【阶段 {stage + 1} - RL 训练】episodes = {rl_episodes}")
                    self.train_rl_phase(n_episodes=rl_episodes, start_episode=0)
                
                self.kd_episodes_completed = 0
                self.rl_episodes_completed = 0

                ckpt_path = self.checkpoint_dir / f"checkpoint_stage{stage+1}_{mode}.pt"
                torch.save({
                    'stage': stage,
                    'dataset_path': dataset_path,
                    'model_state_dict': self.student_model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'best_metrics': self.best_metrics,
                    'global_step': self.global_step,
                    'current_stage': stage + 1,
                }, ckpt_path)
                print(f"✓ 阶段 {stage + 1} 模型已保存至 {ckpt_path}")

            print("\n✓ 多数据集训练完成。")

        final_path = self.output_dir / "final_model"
        self.student_model.save_pretrained(final_path)
        self.tokenizer.save_pretrained(final_path)
        print(f"\n{'=' * 80}")
        print(f"🎉 全部阶段训练完成! 最终模型保存在 {final_path}")
        print(f"{'=' * 80}")


def setup_teacher_llm(config: Dict) -> LLMInterface:
    """设置教师LLM"""
    llm_type = config.get('teacher', {}).get('type', 'ollama')
    
    if llm_type == 'ollama':
        return OllamaLLM(
            model=config['teacher']['model'],
            api_key=config['teacher'].get('api_key') or os.environ.get('OLLAMA_API_KEY'),
            temperature=config['teacher'].get('temperature', 0.7)
        )
    elif llm_type == 'openai':
        return OpenAILLM(
            model=config['teacher']['model'],
            api_key=config['teacher'].get('api_key') or os.environ.get('OPENAI_API_KEY'),
            temperature=config['teacher'].get('temperature', 0.7)
        )
    else:
        raise ValueError(f"不支持的教师模型类型: {llm_type}")


def main():
    parser = argparse.ArgumentParser(description="RL + KD 训练")
    parser.add_argument("--config", required=True, help="配置文件路径")
    parser.add_argument("--dataset", nargs="+", required=True, help="数据集路径 (支持单个或多个)")
    
    parser.add_argument("--mode", default="mixed", choices=['mixed', 'separate', 'kd_only', 'rl_only'], help="训练模式: mixed(混合), separate(分离KD+RL), kd_only(仅KD), rl_only(仅RL)")
    
    parser.add_argument("--mixed-episodes", type=int, default=500, help="混合训练episodes数")
    parser.add_argument("--kd-episodes", type=int, default=100, help="KD训练episodes数 (separate模式)")
    parser.add_argument("--rl-episodes", type=int, default=500, help="RL训练episodes数 (separate模式)")

    parser.add_argument("--reward-threshold", type=float, default=-100.0, help="RL更新的reward门槛 (仅mixed模式有效)")

    parser.add_argument("--resume-from", default=None, help="恢复训练的检查点路径")
    parser.add_argument("--gt-sample-k", type=int, default=3, help="GT监督学习时采样的GT数量 (仅mixed模式有效)")
    parser.add_argument("--resume-skip-completed", action="store_true", help="恢复训练时是否跳过已完成的阶段")
    parser.add_argument("--device", default="cuda", help="训练设备")
    parser.add_argument("--output-dir", default="training_outputs", help="输出目录")
    parser.add_argument("--checkpoint-dir", default="training_checkpoints", help="检查点目录")
    parser.add_argument("--save-every", type=int, default=50, help="每N个episodes保存一次检查点")
    parser.add_argument("--overwrite", action="store_true", help="如果输出目录已存在, 是否覆盖")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    
    args = parser.parse_args()

    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    teacher_llm = setup_teacher_llm(config)

    dataset_path = args.dataset[0] if len(args.dataset) == 1 else args.dataset

    trainer = CausalRLKDTrainer(
        student_model_name=config.get('student', {}).get('model', 'meta-llama/Llama-3.2-1B-Instruct'),
        teacher_llm=teacher_llm,
        dataset_path=dataset_path,
        device=args.device,
        output_dir=args.output_dir,
        checkpoint_dir=args.checkpoint_dir,
        learning_rate=config.get('training', {}).get('learning_rate', 1e-5),
        kd_weight=config.get('training', {}).get('kd_weight', 0.5),
        batch_size=config.get('training', {}).get('batch_size', 4),
        buffer_size=config.get('training', {}).get('buffer_size', 32),
        save_every=args.save_every,
        overwrite=args.overwrite,
        seed=args.seed
    )

    trainer.train(
        mode=args.mode,
        kd_episodes=args.kd_episodes, 
        rl_episodes=args.rl_episodes,
        mixed_episodes=args.mixed_episodes,
        resume_from=args.resume_from,
        resume_skip_completed=args.resume_skip_completed,
        reward_threshold=args.reward_threshold
    )


if __name__ == "__main__":
    main()
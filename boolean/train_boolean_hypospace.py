"""
HypoSpace Training for Boolean Benchmark
使用少样本学习和提示优化来提升模型在布尔函数推理上的表现
"""

import sys
import json
import random
import argparse
import yaml
from pathlib import Path
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass, asdict
import re

# Add parent directory to path if needed
sys.path.append(str(Path(__file__).parent))

from modules.llm_interface import LLMInterface, OpenRouterLLM, OpenAILLM, AnthropicLLM


def load_config(config_path: str) -> Dict:
    """加载配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def get_llm(config: Dict) -> LLMInterface:
    """根据配置创建 LLM 实例"""
    llm_config = config['llm']
    llm_type = llm_config['type']
    
    if llm_type == 'openrouter':
        return OpenRouterLLM(
            model=llm_config['models']['openrouter'],
            api_key=llm_config['api_keys']['openrouter'],
            temperature=llm_config.get('temperature', 0.7)
        )
    elif llm_type == 'openai':
        return OpenAILLM(
            model=llm_config['models']['openai'],
            api_key=llm_config['api_keys']['openai'],
            temperature=llm_config.get('temperature', 0.7)
        )
    elif llm_type == 'anthropic':
        return AnthropicLLM(
            model=llm_config['models']['anthropic'],
            api_key=llm_config['api_keys']['anthropic'],
            temperature=llm_config.get('temperature', 0.7)
        )
    else:
        raise ValueError(f"Unknown LLM type: {llm_type}")


@dataclass
class TrainingExample:
    """训练示例数据结构"""
    observations: List[Dict[str, Any]]
    ground_truths: List[str]
    variables: List[str]
    
    def to_prompt_format(self) -> str:
        """转换为提示格式"""
        obs_str = "\n".join([
            f"  Input: x={obs['inputs']['x']}, y={obs['inputs']['y']}, Output: {obs['output']}"
            for obs in self.observations
        ])
        gt_str = ", ".join(self.ground_truths[:2])  # 只显示前2个
        return f"Observations:\n{obs_str}\nCorrect hypotheses: {gt_str}"


class BooleanHypoSpaceTrainer:
    """Boolean HypoSpace 训练器"""
    
    def __init__(self, config_path: str, dataset_path: str, seed: int = 42):
        self.config = load_config(config_path)
        self.dataset_path = dataset_path
        self.seed = seed
        random.seed(seed)
        
        # 加载数据集
        with open(dataset_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 扁平化数据集
        self.dataset = []
        for n_obs, obs_sets in data['datasets_by_n_observations'].items():
            self.dataset.extend(obs_sets)
        
        self.variables = data['metadata']['variables']
        self.operators = data['metadata']['operators']
        
        print(f"✓ 加载数据集: {len(self.dataset)} 个观察集")
        print(f"✓ 变量: {', '.join(self.variables)}")
        print(f"✓ 操作符: {', '.join(self.operators)}")
    
    def create_training_split(self, train_ratio: float = 0.3) -> Tuple[List, List]:
        """
        创建训练/测试分割
        
        Args:
            train_ratio: 训练集比例
            
        Returns:
            (training_set, test_set)
        """
        dataset_copy = self.dataset.copy()
        random.shuffle(dataset_copy)
        
        split_idx = int(len(dataset_copy) * train_ratio)
        train_set = dataset_copy[:split_idx]
        test_set = dataset_copy[split_idx:]
        
        print(f"\n📊 数据分割:")
        print(f"  训练集: {len(train_set)} 个样本 ({train_ratio*100:.0f}%)")
        print(f"  测试集: {len(test_set)} 个样本 ({(1-train_ratio)*100:.0f}%)")
        
        return train_set, test_set
    
    def create_enhanced_prompt(self, observations: List[Dict], 
                              few_shot_examples: List[TrainingExample],
                              num_examples: int = 3) -> str:
        """
        创建增强的提示，包含少样本示例
        
        Args:
            observations: 当前观察
            few_shot_examples: 少样本示例列表
            num_examples: 使用的示例数量
        """
        # 系统提示
        system_prompt = f"""You are an expert in Boolean logic and hypothesis generation.

Task: Given observations of a Boolean function, generate diverse hypotheses that explain the data.

Rules:
1. Variables: {', '.join(self.variables)}
2. Operators: {', '.join(self.operators)}
3. Use parentheses to group operations
4. Each hypothesis MUST be VALID: test it mentally against ALL observations before including it
5. Generate DIVERSE hypotheses covering different complexity levels:
   - Simple (single variable or negation)
   - Medium (one operator: AND, OR, XOR)
   - Complex (nested operations with parentheses)
6. Aim for 5-10 distinct, valid hypotheses

CRITICAL: Only output hypotheses that you have verified are consistent with ALL observations!

Output Format (one hypothesis per line, no explanations):
- hypothesis 1
- hypothesis 2
...
"""

        # 添加少样本示例
        few_shot_prompt = "\n" + "="*60 + "\nEXAMPLES OF GOOD HYPOTHESES:\n" + "="*60 + "\n\n"
        
        selected_examples = random.sample(few_shot_examples, min(num_examples, len(few_shot_examples)))
        
        for i, example in enumerate(selected_examples, 1):
            few_shot_prompt += f"Example {i}:\n{example.to_prompt_format()}\n\n"
        
        # 当前任务
        obs_str = "\n".join([
            f"  Input: x={obs['inputs']['x']}, y={obs['inputs']['y']}, Output: {obs['output']}"
            for obs in observations
        ])
        
        task_prompt = "="*60 + "\nYOUR TASK:\n" + "="*60 + f"\n\nObservations:\n{obs_str}\n\nGenerate hypotheses:"
        
        return system_prompt + few_shot_prompt + task_prompt
    
    def extract_hypotheses(self, response: str) -> List[str]:
        """从 LLM 响应中提取假设"""
        hypotheses = []
        
        # 匹配以 - 开头的行
        for line in response.strip().split('\n'):
            line = line.strip()
            if line.startswith('-'):
                hyp = line[1:].strip()
                if hyp:
                    hypotheses.append(hyp)
        
        return hypotheses
    
    def validate_hypothesis(self, hypothesis: str, observations: List[Dict]) -> bool:
        """验证假设是否与观察一致"""
        try:
            # 简单的语法检查
            allowed_chars = set('xyXYANDORNOT() ')
            if not all(c in allowed_chars for c in hypothesis.replace(',', '')):
                return False
            
            # 尝试评估
            for obs in observations:
                x = obs['inputs']['x']
                y = obs['inputs']['y']
                expected = obs['output']
                
                # 替换变量
                expr = hypothesis.replace('NOT', 'not').replace('AND', 'and').replace('OR', 'or')
                expr = expr.replace('x', str(x)).replace('y', str(y))
                
                try:
                    result = eval(expr)
                    result = 1 if result else 0
                    
                    if result != expected:
                        return False
                except:
                    return False
            
            return True
        except:
            return False
    
    def evaluate_on_sample(self, llm, observation_set: Dict, 
                          few_shot_examples: List[TrainingExample],
                          num_queries: int, use_few_shot: bool = True,
                          debug: bool = False) -> Dict:
        """
        在单个样本上评估
        
        Args:
            llm: 语言模型
            observation_set: 观察集
            few_shot_examples: 少样本示例
            num_queries: 查询次数
            use_few_shot: 是否使用少样本学习
            debug: 是否输出调试信息
        """
        observations = observation_set['observations']
        ground_truths = set([expr['formula'] for expr in observation_set['ground_truth_expressions']])
        
        all_hypotheses = set()
        valid_hypotheses = set()
        
        # 准备观察字符串用于调试
        obs_str = "\n".join([
            f"  Input: x={obs['inputs']['x']}, y={obs['inputs']['y']}, Output: {obs['output']}"
            for obs in observations
        ])
        
        for query_idx in range(num_queries):
            if use_few_shot:
                prompt = self.create_enhanced_prompt(observations, few_shot_examples)
            else:
                # 基线提示（不使用少样本）
                prompt = f"Generate Boolean hypotheses for:\n{obs_str}\n\nHypotheses:"
            
            response = llm.query(prompt)
            hypotheses = self.extract_hypotheses(response)
            
            # 调试输出
            if debug and query_idx == 0:
                print(f"\n{'='*60}")
                print(f"🔍 调试信息 - {'少样本' if use_few_shot else '基线'}")
                print(f"{'='*60}")
                print(f"观察:\n{obs_str}")
                print(f"\nLLM 原始响应:\n{response}")
                print(f"\n提取的假设: {hypotheses}")
                print(f"有效假设数: {sum(1 for h in hypotheses if self.validate_hypothesis(h, observations))}")
                print(f"{'='*60}\n")
            
            for hyp in hypotheses:
                all_hypotheses.add(hyp)
                if self.validate_hypothesis(hyp, observations):
                    valid_hypotheses.add(hyp)
        
        # 计算指标
        recovered = valid_hypotheses & ground_truths
        novel = valid_hypotheses - ground_truths
        
        valid_rate = len(valid_hypotheses) / len(all_hypotheses) if all_hypotheses else 0
        novelty_rate = len(novel) / len(valid_hypotheses) if valid_hypotheses else 0
        recovery_rate = len(recovered) / len(ground_truths) if ground_truths else 0
        
        return {
            'valid_rate': valid_rate,
            'novelty_rate': novelty_rate,
            'recovery_rate': recovery_rate,
            'num_all': len(all_hypotheses),
            'num_valid': len(valid_hypotheses),
            'num_ground_truths': len(ground_truths),
            'num_recovered': len(recovered)
        }
    
    def train_and_evaluate(self, train_ratio: float = 0.3, 
                          num_queries: int = 4,
                          num_few_shot: int = 3,
                          debug: bool = False) -> Dict:
        """
        训练并评估
        
        Args:
            train_ratio: 训练集比例
            num_queries: 每个样本的查询次数
            num_few_shot: 少样本示例数量
            debug: 是否输出调试信息（显示 LLM 原始响应）
        """
        print("\n" + "="*60)
        print("开始 HypoSpace 训练与评估")
        print("="*60)
        
        # 1. 数据分割
        train_set, test_set = self.create_training_split(train_ratio)
        
        # 2. 准备少样本示例
        print(f"\n📚 准备少样本示例...")
        few_shot_examples = []
        for item in train_set:
            example = TrainingExample(
                observations=item['observations'],
                ground_truths=[expr['formula'] for expr in item['ground_truth_expressions']],
                variables=self.variables
            )
            few_shot_examples.append(example)
        
        print(f"✓ 准备了 {len(few_shot_examples)} 个少样本示例")
        
        # 3. 初始化 LLM
        print(f"\n🤖 初始化语言模型...")
        llm = get_llm(self.config)
        print(f"✓ 使用模型: {llm}")
        
        # 4. 基线评估（不使用少样本）
        print(f"\n📊 基线评估（无少样本学习）...")
        print(f"  测试集大小: {len(test_set)}")
        print(f"  每个样本查询: {num_queries} 次")
        
        baseline_results = []
        for i, obs_set in enumerate(test_set, 1):
            if not debug:
                print(f"  评估 {i}/{len(test_set)}...", end='\r')
            result = self.evaluate_on_sample(
                llm, obs_set, few_shot_examples, 
                num_queries, use_few_shot=False,
                debug=(debug and i == 1)  # 只在第一个样本时调试
            )
            baseline_results.append(result)
        
        # 5. HypoSpace 评估（使用少样本）
        print(f"\n\n✨ HypoSpace 评估（使用 {num_few_shot} 个少样本示例）...")
        
        hypospace_results = []
        for i, obs_set in enumerate(test_set, 1):
            if not debug:
                print(f"  评估 {i}/{len(test_set)}...", end='\r')
            result = self.evaluate_on_sample(
                llm, obs_set, few_shot_examples, 
                num_queries, use_few_shot=True,
                debug=(debug and i == 1)  # 只在第一个样本时调试
            )
            hypospace_results.append(result)
        
        print("\n")
        
        # 6. 统计结果
        return self.compute_statistics(baseline_results, hypospace_results, test_set, llm)
    
    def compute_statistics(self, baseline_results: List[Dict], 
                          hypospace_results: List[Dict],
                          test_set: List[Dict],
                          llm) -> Dict:
        """计算并显示统计结果"""
        
        def avg(results, key):
            return sum(r[key] for r in results) / len(results) if results else 0
        
        print("\n" + "="*60)
        print("📊 评估结果对比")
        print("="*60)
        
        metrics = ['valid_rate', 'novelty_rate', 'recovery_rate']
        metric_names = {
            'valid_rate': 'Valid Rate (有效率)',
            'novelty_rate': 'Novelty Rate (新颖率)',
            'recovery_rate': 'Recovery Rate (恢复率)'
        }
        
        improvements = {}
        
        for metric in metrics:
            baseline_avg = avg(baseline_results, metric)
            hypospace_avg = avg(hypospace_results, metric)
            
            # 计算改进：如果基线为0，使用绝对差值
            if baseline_avg > 0:
                improvement = ((hypospace_avg - baseline_avg) / baseline_avg * 100)
            else:
                # 基线为0时，直接显示绝对提升
                improvement = hypospace_avg * 100 if hypospace_avg > 0 else 0
            
            improvements[metric] = {
                'baseline': baseline_avg,
                'hypospace': hypospace_avg,
                'improvement': improvement,
                'absolute_diff': hypospace_avg - baseline_avg
            }
            
            print(f"\n{metric_names[metric]}:")
            print(f"  基线:     {baseline_avg:.4f}")
            print(f"  HypoSpace: {hypospace_avg:.4f}")
            
            # 显示改进
            abs_diff = hypospace_avg - baseline_avg
            if baseline_avg == 0 and hypospace_avg > 0:
                print(f"  ✅ 提升:   从 0 → {hypospace_avg:.4f} (绝对提升 +{abs_diff:.4f})")
            elif improvement > 0:
                print(f"  ✅ 提升:   +{improvement:.2f}% (绝对提升 +{abs_diff:.4f})")
            elif improvement < 0:
                print(f"  ❌ 下降:   {improvement:.2f}% (绝对下降 {abs_diff:.4f})")
            else:
                print(f"  ➖ 无变化:  0.00%")
        
        # 总结
        print("\n" + "="*60)
        print("📈 总结")
        print("="*60)
        
        # 计算平均绝对提升
        avg_absolute_improvement = sum(imp['absolute_diff'] for imp in improvements.values()) / len(improvements)
        
        print(f"测试样本数: {len(test_set)}")
        print(f"平均绝对提升: {avg_absolute_improvement:.4f}")
        
        # 判断效果
        all_baseline_zero = all(imp['baseline'] == 0 for imp in improvements.values())
        
        if all_baseline_zero:
            if avg_absolute_improvement > 0.5:
                print("✅ HypoSpace 方法显著提升了模型性能！")
            elif avg_absolute_improvement > 0.3:
                print("✅ HypoSpace 方法提升了模型性能")
            elif avg_absolute_improvement > 0:
                print("⚡ HypoSpace 方法有一定效果，但还有改进空间")
            else:
                print("⚠️  HypoSpace 方法未能提升性能，需要调整参数")
        else:
            total_improvement = sum(imp['improvement'] for imp in improvements.values()) / len(improvements)
            print(f"平均相对提升: {total_improvement:.2f}%")
            if total_improvement > 5:
                print("✅ HypoSpace 方法显著提升了模型性能！")
            elif total_improvement > 0:
                print("✅ HypoSpace 方法提升了模型性能")
            else:
                print("⚠️  HypoSpace 方法未能提升性能，可能需要调整参数")
        
        # 保存结果
        results = {
            'config': {
                'model': str(llm),
                'dataset': self.dataset_path,
                'seed': self.seed,
                'test_samples': len(test_set)
            },
            'baseline': {
                metric: improvements[metric]['baseline'] 
                for metric in metrics
            },
            'hypospace': {
                metric: improvements[metric]['hypospace'] 
                for metric in metrics
            },
            'improvements': {
                metric: improvements[metric]['improvement'] 
                for metric in metrics
            },
            'detailed_results': {
                'baseline': baseline_results,
                'hypospace': hypospace_results
            }
        }
        
        return results


def main():
    parser = argparse.ArgumentParser(description='HypoSpace Training for Boolean Benchmark')
    parser.add_argument('--dataset', type=str, default='datasets/boolean_extended_depth1.json', 
                       help='Path to dataset JSON file')
    parser.add_argument('--config', type=str, default='config/config_llama.yaml', 
                       help='Path to config YAML file')
    parser.add_argument('--train-ratio', type=float, default=0.3, 
                       help='Training set ratio (default: 0.3)')
    parser.add_argument('--num-queries', type=int, default=3,
                       help='Number of queries per sample (default: 3)')
    parser.add_argument('--num-few-shot', type=int, default=3,
                       help='Number of few-shot examples (default: 3)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--output', type=str, default='results/hypospace_training_results.json',
                       help='Output file path')
    parser.add_argument('--debug', action='store_true',
                       help='Enable debug mode to see LLM responses')
    
    args = parser.parse_args()
    
    # 创建训练器
    trainer = BooleanHypoSpaceTrainer(
        config_path=args.config,
        dataset_path=args.dataset,
        seed=args.seed
    )
    
    # 训练并评估
    results = trainer.train_and_evaluate(
        train_ratio=args.train_ratio,
        num_queries=args.num_queries,
        num_few_shot=args.num_few_shot,
        debug=args.debug
    )
    
    # 保存结果
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n✅ 结果已保存到: {output_path}")


if __name__ == '__main__':
    main()


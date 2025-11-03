import traceback
import random

import numpy as np
import requests
from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Any, Tuple
import re
from .models import CausalGraph


def _extract_text(resp) -> str:
    # 1) Responses API convenience
    t = getattr(resp, "output_text", None)
    if t:
        return t

    # 2) Responses API: walk output -> message -> content
    try:
        pieces = []
        for item in getattr(resp, "output", []) or []:
            if getattr(item, "type", None) == "message":
                for c in getattr(item, "content", []) or []:
                    ctype = getattr(c, "type", None) or (isinstance(c, dict) and c.get("type"))
                    if ctype in ("output_text", "text"):
                        # pydantic object or dict
                        text = getattr(c, "text", None) if hasattr(c, "text") else c.get("text")
                        if text:
                            pieces.append(text)
        if pieces:
            return "".join(pieces)
    except Exception:
        pass

    # 3) Chat Completions fallback (if you switch endpoints)
    try:
        return resp.choices[0].message.content
    except Exception:
        pass

    return str(resp)


def _extract_usage(resp):
    u = getattr(resp, "usage", None)
    if not u:
        return 0, 0, 0
    # Responses API names
    input_tokens = getattr(u, "input_tokens", getattr(u, "prompt_tokens", 0))
    output_tokens = getattr(u, "output_tokens", getattr(u, "completion_tokens", 0))
    total_tokens = getattr(u, "total_tokens", input_tokens + output_tokens)
    return input_tokens, output_tokens, total_tokens

import re
from typing import List, Tuple

def parse_llm_response(response: str):
    """Parse LLM response to extract 3D structure, handling reasoning text."""
    if not isinstance(response, str):
        return None

    try:
        lines = response.strip().split('\n')

        # Find where structure specification starts
        # Look for "Structure:" as the main indicator
        structure_start = -1
        for i, line in enumerate(lines):
            if 'Structure:' in line:
                structure_start = i
                break

        # Fallback: look for "Layer 1:" if no "Structure:" found
        if structure_start == -1:
            for i, line in enumerate(lines):
                # More strict check - must start with "Layer 1:"
                if line.strip().startswith('Layer 1:'):
                    structure_start = i
                    break

        if structure_start == -1:
            return []

        # Parse layers
        layers = []
        current_layer = []
        in_layer = False
        layer_num = 0

        for line in lines[structure_start:]:
            line = line.strip()

            # Skip empty lines and obvious reasoning/explanation lines
            if not line or line.startswith('Note:') or line.startswith('Reasoning:') or line.startswith('Explanation:'):
                continue

            # Check for layer header (e.g., "Layer 1:", "Layer 2:")
            if line.startswith('Layer '):
                # Extract layer number to ensure proper ordering
                match = re.match(r'Layer\s+(\d+)', line)
                if match:
                    new_layer_num = int(match.group(1))
                    # Only process if it's the expected next layer
                    if new_layer_num == layer_num + 1 or (new_layer_num == 1 and layer_num == 0):
                        if current_layer:
                            layers.append(current_layer)
                            current_layer = []
                        in_layer = True
                        layer_num = new_layer_num
                    else:
                        # Stop if we encounter an out-of-order layer
                        break
            elif in_layer and line:
                # Stop parsing if we hit reasoning text after structure
                reasoning_indicators = ['therefore', 'because', 'since', 'thus', 'hence',
                                        'reasoning:', 'explanation:', 'note:', 'this means',
                                        'this structure', 'the structure', 'i chose', 'i created']
                if any(indicator in line.lower() for indicator in reasoning_indicators):
                    # We've likely hit reasoning text, stop parsing
                    break

                # Try to parse row - handle multiple formats
                try:
                    # Skip lines that are clearly not data rows
                    if len(line) > 100:  # Likely explanation text
                        continue

                    # Handle different separator formats
                    if ',' in line:
                        # Comma-separated: "1,0,1,0,0,0,0,0,0" or "1, 0, 1, 0"
                        parts = [x.strip() for x in line.split(',')]
                    elif '|' in line:
                        # Pipe-separated: "1|0|1|0|0|0|0|0|0"
                        parts = [x.strip() for x in line.split('|')]
                    elif any(c in line for c in ['[', ']']):
                        # List format: "[1 0 1 0 0 0 0 0 0]" or "[1, 0, 1, 0]"
                        line = line.strip('[]')
                        if ',' in line:
                            parts = [x.strip() for x in line.split(',')]
                        else:
                            parts = line.split()
                    else:
                        # Space-separated (original format): "1 0 1 0 0 0 0 0 0"
                        parts = line.split()

                    # Convert to integers - must all be 0 or 1
                    row = []
                    for x in parts:
                        if x.strip():
                            val = int(x)
                            if val not in [0, 1]:
                                # Not a binary value, skip this line
                                break
                            row.append(val)

                    if row and len(row) > 0:  # Valid non-empty row
                        current_layer.append(row)
                except:
                    # If parsing fails, skip this line
                    pass

        # Don't forget last layer
        if current_layer:
            layers.append(current_layer)

        if layers:
            return layers

    except Exception as e:
        print(f"Error parsing response: {e}")

    return None

def validate_structure(layers, max_height, observation) -> Tuple[bool, List[str]]:
    """ check whether structure matches physics rules. """
    if not isinstance(layers, list):
        return False, ["No structure found"]

    issues = []

    # 1. Layer 1 shouldn't be empty
    empty_flag = True
    for r in range(len(layers[0])):
        if 1 in layers[0][r]:
            empty_flag = False
            break
    if empty_flag:
        issues.append("Bottom layer empty")

    # 2. Layer count
    if len(layers) > max_height:
        issues.append("Too many layers")

    # 3. Layer size
    check_for_match = True
    standard_grid = len(observation)
    for z in range(len(layers)):
        if len(layers[z]) != standard_grid or len(layers[z][0]) != standard_grid:
            check_for_match = False
            issues.append(f"Layer {z+1} should be {standard_grid} x {standard_grid}")

    # 4. Physical support
    combined = layers[0]
    if check_for_match:
        for z in range(1, len(layers)):
            current = layers[z]
            below = layers[z - 1]
            # Every block in current layer must have at least one block below it
            for r in range(len(current)):
                for c in range(len(current[r])):
                    combined[r][c] = combined[r][c] + current[r][c]
                    if current[r][c] == 1 and below[r][c] != 1:
                        issues.append(f"Floating blocks in layer {z+1}")

    # 5. Matches observation:
    #   observation[r][c] == 1 -> combined[r][c] >= 1;
    #   observation[r][c] == 0 -> combined[r][c] == 0
    if check_for_match:
        for r in range(len(combined)):
            for c in range(len(combined[r])):
                if observation[r][c] == 1 and combined[r][c] == 0:
                    issues.append("Missing blocks required by observation")
                elif observation[r][c] == 0 and combined[r][c] >= 1:
                    issues.append("Unnecessary blocks violating observation")


    return len(issues)==0, issues




class LLMInterface(ABC):
    """Abstract interface for LLM interaction."""
    
    @abstractmethod
    def query(self, prompt: str, max_height: int, observation: np.array) -> str:
        """
        Query the LLM with a prompt and return response.
        
        Args:
            prompt: The prompt to send to the LLM
            max_height: The maximum height of the structure
            observation: The observation that the LLM should take
        
        Returns:
            The LLM's response as a string
        """
        pass
    
    def query_with_usage(self, prompt: str, max_height: int, observation: np.array) -> Dict[str, Any]:
        """Query the LLM and return response with usage stats."""
        # Default implementation for backward compatibility
        return {
            'response': self.query(prompt, max_height, observation),
            'usage': {'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0},
            'cost': 0.0
        }
    
    @abstractmethod
    def get_name(self) -> str:
        """Get the name/identifier of the LLM."""
        pass
    
    def get_model_pricing(self) -> Dict[str, float]:
        """Get pricing per 1M tokens for this model."""
        # Default pricing (can be overridden by subclasses)
        return {'input': 0.0, 'output': 0.0}
    
    def reset(self):
        """Reset any internal state (optional)."""
        pass


class OpenRouterLLM(LLMInterface):
    """
    OpenRouter API interface for various LLM models.
    
    OpenRouter provides access to multiple models through a single API.
    """
    
    def __init__(
        self,
        model: str = "anthropic/claude-3.5-sonnet",
        api_key: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 40960,
        base_url: str = "https://openrouter.ai/api/v1"
    ):
        """
        Initialize OpenRouter LLM interface.
        
        Args:
            model: Model identifier (e.g., "anthropic/claude-3.5-sonnet", "openai/gpt-4")
            api_key: OpenRouter API key
            temperature: Sampling temperature
            max_tokens: Maximum tokens in response
            base_url: OpenRouter API base URL
        """
        if not api_key:
            raise ValueError("OpenRouter API key is required")
        
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.base_url = base_url
        self.headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
            # "HTTP-Referer":"http://localhost:3000",  # Required by OpenRouter
            # "X-Title": "Cre ativity Benchmark"  # Optional, for OpenRouter dashboard
        }
    
    def query(self, prompt: str, max_height: int, observation: np.array) -> str:
        """Query OpenRouter API."""
        result = self.query_with_usage(prompt, max_height, observation)
        return result['response']
    
    def query_with_usage(self, prompt: str, max_height: int, observation: np.array) -> Dict[str, Any]:
        """Query OpenRouter API with usage tracking."""
        try:
            url = f"{self.base_url}/chat/completions"
            payload = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": "You are an expert in causal inference and graph theory."},
                    {"role": "user", "content": prompt}
                ],
                "temperature": self.temperature,
                "max_tokens": self.max_tokens
            }
            
            response = requests.post(url, headers=self.headers, json=payload)
            response.raise_for_status()
            # print('result0',response)
            result = response.json()
            # print('result1',result['choices'][0]['message']['content'])
            # print('result2',result)
            # Extract usage information
            usage = result.get('usage', {})
            usage_data = {
                'prompt_tokens': usage.get('prompt_tokens', 0),
                'completion_tokens': usage.get('completion_tokens', 0),
                'total_tokens': usage.get('total_tokens', 0)
            }
            
            # Calculate cost based on model pricing
            pricing = self.get_model_pricing()
            cost = (usage_data['prompt_tokens'] * pricing['input'] + 
                   usage_data['completion_tokens'] * pricing['output']) / 1_000_000
            
            return {
                'response': result['choices'][0]['message']['content'],
                'usage': usage_data,
                'cost': cost
            }
            
        except requests.exceptions.RequestException as e:
            return {
                'response': f"Error querying OpenRouter: {str(e)}",
                'usage': {'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0},
                'cost': 0.0
            }
        except (KeyError, IndexError) as e:
            return {
                'response': f"Error parsing OpenRouter response: {str(e)}",
                'usage': {'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0},
                'cost': 0.0
            }
    
    def get_name(self) -> str:
        """Get the model name."""
        return f"OpenRouter({self.model})"
    
    def get_model_pricing(self) -> Dict[str, float]:
        """Get pricing per 1M tokens for common models."""
        # Pricing in dollars per 1M tokens
        pricing_map = {
            'anthropic/claude-3.5-sonnet': {'input': 3.0, 'output': 15.0},
            'anthropic/claude-3-opus': {'input': 15.0, 'output': 75.0},
            'openai/gpt-4o': {'input': 2.5, 'output': 10.0},
            'meta-llama/llama-3.3-70b-instruct': {'input': 0.038, 'output': 0.12},
            'google/gemini-2.5-pro': {'input': 1.25, 'output': 10.0},
            'deepseek/deepseek-r1': {'input': 0.4, 'output': 2},
        }
        return pricing_map.get(self.model, {'input': 1.0, 'output': 1.0})


class OpenAILLM(LLMInterface):
    """
    OpenAI API interface for GPT models.
    
    Requires openai package and API key.
    """
    
    def __init__(
        self, 
        model: str = "gpt-4",
        api_key: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 40960
    ):
        """
        Initialize OpenAI LLM interface.
        
        Args:
            model: OpenAI model to use
            api_key: OpenAI API key (uses environment variable if not provided)
            temperature: Sampling temperature
            max_tokens: Maximum tokens in response
        """
        try:
            import openai
        except ImportError:
            raise ImportError("Please install openai package: pip install openai")
        
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        
        if not api_key:
            import os
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OpenAI API key must be provided or set as OPENAI_API_KEY environment variable")
        
        self.client = openai.OpenAI(api_key=api_key)
    
    def query(self, prompt: str, max_height: int, observation: np.array) -> str:
        """Query OpenAI API."""
        result = self.query_with_usage(prompt, max_height, observation)
        return result['response']
    
    def query_with_usage(self, prompt: str, max_height: int, observation: np.array) -> Dict[str, Any]:
        try:
            # print(self.max_tokens)
            resp = self.client.responses.create(
                model=self.model,
                input=[
                    {"role": "system", "content": "You are an expert in causal inference and graph theory."},
                    {"role": "user", "content": prompt},
                ],
                reasoning={"effort": "medium"},
                max_output_tokens=self.max_tokens
            )

            text = _extract_text(resp)
            in_tok, out_tok, tot_tok = _extract_usage(resp)

            pricing = self.get_model_pricing()
            cost = (in_tok * pricing['input'] + out_tok * pricing['output']) / 1_000_000

            # print(text)
            return {
                "response": text,
                "usage": {
                    "prompt_tokens": in_tok,
                    "completion_tokens": out_tok,
                    "total_tokens": tot_tok,
                },
                "cost": cost,
            }
        except Exception as e:
            traceback.print_exc()
            return {
                "response": f"Error querying OpenAI: {str(e)}",
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                "cost": 0.0,
            }
    
    def get_name(self) -> str:
        """Get the model name."""
        return f"OpenAI({self.model})"
    
    def get_model_pricing(self) -> Dict[str, float]:
        """Get pricing per 1M tokens for OpenAI models."""
        # Pricing in dollars per 1M tokens
        pricing_map = {
            'gpt-4o': {'input': 2.5, 'output': 10.0},
            'gpt-4o-mini': {'input': 0.15, 'output': 0.6},
            'gpt-5': {'input': 1.25, 'output': 10.0}
        }
        return pricing_map.get(self.model, {'input': 10.0, 'output': 30.0})


class AnthropicLLM(LLMInterface):
    """
    Anthropic Claude API interface.
    
    Requires anthropic package and API key.
    """
    
    def __init__(
        self,
        model: str = "claude-3-opus-20240229",
        api_key: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 500
    ):
        """
        Initialize Anthropic LLM interface.
        
        Args:
            model: Anthropic model to use
            api_key: Anthropic API key (uses environment variable if not provided)
            temperature: Sampling temperature
            max_tokens: Maximum tokens in response
        """
        try:
            import anthropic
        except ImportError:
            raise ImportError("Please install anthropic package: pip install anthropic")
        
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        
        self.client = anthropic.Anthropic(api_key=api_key)
    
    def query(self, prompt: str, max_height: int, observation: np.array) -> str:
        """Query Anthropic API."""
        result = self.query_with_usage(prompt, max_height, observation)
        return result['response']
    
    def query_with_usage(self, prompt: str, max_height: int, observation: np.array) -> Dict[str, Any]:
        """Query Anthropic API with usage tracking."""
        try:
            response = self.client.messages.create(
                model=self.model,
                # max_tokens=self.max_tokens,
                temperature=self.temperature,
                messages=[
                    {"role": "user", "content": prompt}
                ]
            )
            
            # Extract usage information
            usage = {
                'prompt_tokens': response.usage.input_tokens if hasattr(response, 'usage') else 0,
                'completion_tokens': response.usage.output_tokens if hasattr(response, 'usage') else 0,
                'total_tokens': (response.usage.input_tokens + response.usage.output_tokens) if hasattr(response, 'usage') else 0
            }
            
            # Calculate cost
            pricing = self.get_model_pricing()
            cost = (usage['prompt_tokens'] * pricing['input'] + 
                   usage['completion_tokens'] * pricing['output']) / 1_000_000
            
            return {
                'response': response.content[0].text,
                'usage': usage,
                'cost': cost
            }
        except Exception as e:
            return {
                'response': f"Error querying Anthropic: {str(e)}",
                'usage': {'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0},
                'cost': 0.0
            }
    
    def get_name(self) -> str:
        """Get the model name."""
        return f"Anthropic({self.model})"
    
    def get_model_pricing(self) -> Dict[str, float]:
        """Get pricing per 1M tokens for Anthropic models."""
        # Pricing in dollars per 1M tokens
        pricing_map = {
            'claude-3-opus-20240229': {'input': 15.0, 'output': 75.0},
            'claude-3-sonnet-20240229': {'input': 3.0, 'output': 15.0},
            'claude-3-haiku-20240307': {'input': 0.25, 'output': 1.25},
            'claude-3.5-sonnet-20241022': {'input': 3.0, 'output': 15.0},
        }
        return pricing_map.get(self.model, {'input': 3.0, 'output': 15.0})


class HuggingFaceLLM(LLMInterface):
    """
    HuggingFace Chat Completion API interface
    following OpenAI-compatible message format.
    """

    def __init__(
            self,
            model: str = "meta-llama/Llama-3.2-1B",
            api_key: Optional[str] = None,
            temperature: float = 0.7,
            max_tokens: int = 1024,
            base_url: str = "https://router.huggingface.co/v1"
    ):
        if not api_key:
            raise ValueError("HuggingFace API key is required")

        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.base_url = base_url.rstrip("/")
        self.url = f"{self.base_url}/chat/completions"

        self.headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }

    def query(self, prompt: str, max_height: int, observation: np.array) -> str:
        result = self.query_with_usage(prompt, max_height, observation)
        return result["response"]

    def query_with_usage(self, prompt: str, max_height: int, observation: np.array) -> Dict[str, Any]:
        messages = [
            {"role": "user", "content": prompt}
        ]

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens
        }

        try:
            retries = 2
            ori_prompt = prompt
            for _ in range(retries + 1):
                response = requests.post(
                    self.url,
                    headers=self.headers,
                    json=payload,
                    timeout=60
                )
                response.raise_for_status()
                result = response.json()

                # Extract model reply
                text = result["choices"][0]["message"]["content"]
                # print("[DEBUG] response text: ", text)

                # HuggingFace usage follows OpenAI format
                usage_data = result.get("usage", {
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0
                })

                # No pricing data → set 0
                cost = 0.0

                # check whether the response is validating
                parsed_layers = parse_llm_response(text)
                valid, issues = validate_structure(parsed_layers, max_height, observation)

                if valid:
                    break

                # retry with targeted correction
                string_layers = ""
                for z in range(len(parsed_layers)):
                    string_layers += f"Layer {z+1}: \n"
                    for r in range(len(parsed_layers[z])):
                        string_layers += ("".join(f"{val } " for val in parsed_layers[z][r])) + "\n"
                    string_layers += "\n"

                correction_prompt = (
                    ori_prompt +
                    "\nThe previous structure is\n" + string_layers +
                    "\nIt was invalid due to:\n"
                    +"\n".join(f"- {issue}" for issue in issues) +
                    "\nFix the above issues and provide a corrected structure.\n"
                    "Do NOT add new problems.\n"
                )
                prompt = correction_prompt

            return {
                "response": text,
                "usage": usage_data,
                "cost": cost
            }

        except Exception as e:
            err_msg = str(e)

            # ✅ 检测 “list index out of range” 等结构崩溃错误
            if "list index out of range" in err_msg:
                print("\n[ERROR] Indexing failure detected!")
                print("-------- PROMPT BEGIN --------")
                print(prompt)
                print("-------- PROMPT END --------")
                print("-------- MODEL RAW RESPONSE --------")
                try:
                    print(text)  # 原始内容
                except:
                    print("[No response captured]")
                print("-----------------------------------\n")

            # ✅ 避免卡死，仍让上层能记录这次调用失败
            return {
                "response": f"Error querying HuggingFace API: {str(e)}",
                "usage": {'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0},
                "cost": 0.0
            }

    def get_name(self) -> str:
        return f"HuggingFace({self.model})"

    def get_model_pricing(self) -> Dict[str, float]:
        # Free endpoint → benchmark treat cost = 0
        return {"input": 0.0, "output": 0.0}


from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
import torch
from peft import PeftModel
import os

class LocalFinetunedLLM(LLMInterface):
    """使用本地finetune后模型的接口类"""

    def __init__(
            self,
            model: str = "meta-llama/Llama-3.2-1B",
            adapter_path: str = "./3d-reconstruct-finetune",
            api_key: Optional[str] = None,
            temperature: float = 0.7,
            max_tokens: int = 1024,
            base_url: str = "https://router.huggingface.co/v1"
    ):
        self.base_model = model
        self.adapter_path = adapter_path
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.url = f"{self.base_url}/chat/completions"

        # 加载tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            adapter_path if adapter_path else model,
            token=self.api_key
        )

        # 先加载基础模型
        self.model = AutoModelForCausalLM.from_pretrained(
            self.base_model,
            torch_dtype=torch.float16,
            device_map="auto",
            token=self.api_key
        )

        # 再加载 lora adapter（如果有的话）
        if self.adapter_path and os.path.exists(self.adapter_path):
            self.model = PeftModel.from_pretrained(
                self.model,
                self.adapter_path,
            )

        self.pipe = pipeline(
            "text-generation",
            model=self.model,
            tokenizer=self.tokenizer,
            torch_dtype=torch.float16,
            device_map="auto",
            max_new_tokens=self.max_tokens
        )

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cuda":
            self.model.to(self.device)

        self.model.eval()

    def query(self, prompt: str, max_height: int, observation: np.array) -> str:
        try:
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_tokens,
                    temperature=self.temperature,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id
                )
            decoded = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            # print("[DEBUG] Result: ", decoded.strip())
            return decoded.strip()

        except Exception as e:
            return f"Error querying LocalFinetunedLLM: {str(e)}"

    def query_with_usage(self, prompt: str, max_height: int, observation: np.array) -> Dict[str, Any]:
        resp = self.query(prompt, max_height, observation)
        return {
            "response": resp,
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "cost": 0.0
        }

    def get_name(self) -> str:
        return f"LocalFinetunedLLM({self.base_model})"



class ResponseParser:
    """Parser for extracting causal graphs from LLM responses."""
    
    @staticmethod
    def parse_response(response: str) -> Optional[CausalGraph]:
        """
        Parse LLM response to extract causal graph.
        
        Handles various response formats and edge notations.
        
        Args:
            response: The LLM's response text
        
        Returns:
            CausalGraph if successfully parsed, None otherwise
        """
        try:
            # Extract nodes
            nodes = ResponseParser._extract_nodes(response)
            if not nodes:
                return None
            
            # Extract edges
            edges = ResponseParser._extract_edges(response)
            if not edges:
                # Try alternative extraction methods
                edges = ResponseParser._extract_edges_alternative(response)
            
            if nodes and edges:
                # Validate that edge nodes are in the node list
                edge_nodes = set()
                for src, dst in edges:
                    edge_nodes.add(src)
                    edge_nodes.add(dst)
                
                # Add any missing nodes
                for node in edge_nodes:
                    if node not in nodes:
                        nodes.append(node)
                
                return CausalGraph(nodes=sorted(nodes), edges=edges)
            
        except Exception as e:
            print(f"Error parsing response: {e}")
        
        return None
    
    @staticmethod
    def _extract_nodes(response: str) -> Optional[List[str]]:
        """Extract node list from response."""
        # Try different patterns
        patterns = [
            r'nodes?\s*\[([^\]]+)\]',
            r'nodes?\s*:\s*\[([^\]]+)\]',
            r'nodes?\s+(?:are\s+)?(\w+(?:,\s*\w+)*)',
            r'variables?\s*\[([^\]]+)\]',
            r'variables?\s+(?:are\s+)?(\w+(?:,\s*\w+)*)'
        ]
        
        for pattern in patterns:
            match = re.search(pattern, response, re.IGNORECASE)
            if match:
                nodes_str = match.group(1)
                # Clean and split
                nodes = [n.strip().strip("'\"") for n in nodes_str.split(',')]
                return [n for n in nodes if n]  # Filter empty strings
        
        return None
    
    @staticmethod
    def _extract_edges(response: str) -> List[tuple]:
        """Extract edges from response."""
        edges = []
        
        # Edge patterns to look for
        edge_patterns = [
            r'(\w+)\s*->\s*(\w+)',
            r'(\w+)\s*→\s*(\w+)',
            r'(\w+)\s+causes?\s+(\w+)',
            r'(\w+)\s+affects?\s+(\w+)',
            r'(\w+)\s+influences?\s+(\w+)'
        ]
        
        for pattern in edge_patterns:
            matches = re.findall(pattern, response, re.IGNORECASE)
            for match in matches:
                src, dst = match[0].strip(), match[1].strip()
                if src and dst and src != dst:  # Avoid self-loops
                    edges.append((src, dst))
        
        # Remove duplicates while preserving order
        seen = set()
        unique_edges = []
        for edge in edges:
            if edge not in seen:
                seen.add(edge)
                unique_edges.append(edge)
        
        return unique_edges
    
    @staticmethod
    def _extract_edges_alternative(response: str) -> List[tuple]:
        """Alternative method for extracting edges."""
        edges = []
        
        # Look for edges in format "edges: A->B, C->D, ..."
        edges_match = re.search(r'edges?:?\s*([^.]+)', response, re.IGNORECASE)
        if edges_match:
            edges_str = edges_match.group(1)
            
            # Split by comma and parse each edge
            edge_parts = edges_str.split(',')
            for part in edge_parts:
                # Try to extract edge from each part
                edge_match = re.search(r'(\w+)\s*(?:->|→)\s*(\w+)', part)
                if edge_match:
                    edges.append((edge_match.group(1), edge_match.group(2)))
        
        return edges

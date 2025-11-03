import os
import json
import jsonlines
from pathlib import Path
from typing import List
from run_3d_benchmark import Benchmark3D


def reshape_layer(layer_str: str, grid_size: int) -> List[List[int]]:
    """Convert flat compact layer string into 2D grid list."""
    layer = []
    for i in range(grid_size):
        row = [int(layer_str[i * grid_size + j]) for j in range(grid_size)]
        layer.append(row)
    return layer


def format_reply(layers: List[List[List[int]]]) -> str:
    """Convert layers to reply display format."""
    lines = []
    for i, layer in enumerate(layers):
        lines.append(f"Layer {i + 1}:")
        for row in layer:
            lines.append(" ".join(str(x) for x in row))
    return "\n".join(lines)


def main():
    dataset_dir = "./datasets"
    output_file = "finetune_datasets/finetune_short_dataset.jsonl"

    writer = jsonlines.open(output_file, mode='w')

    dataset_files = [f for f in os.listdir(dataset_dir) if f.endswith(".json")]
    print(f"发现 {len(dataset_files)} 个数据集文件")

    total = 0

    for ds in dataset_files:
        path = os.path.join(dataset_dir, ds)
        print(f"\n加载数据集: {path}")
        benchmark = Benchmark3D(path)
        grid_size = benchmark.metadata.get("grid_size", 3)

        for obs in benchmark.all_observation_sets:
            observation = obs.get("observation", obs.get("observations"))
            if observation is None:
                continue

            prompt, _, _ = benchmark.create_prompt(observation)
            short_prompt = benchmark.create_short_prompt(observation)

            gt_structs = obs.get("ground_truth_structures", [])
            for gt in gt_structs:
                layers = [reshape_layer(L, grid_size) for L in gt["layers"]]
                reply = format_reply(layers)

                # now: generate short prompt
                record = {
                    "messages": [
                        {"role": "user", "content": short_prompt},
                        {"role": "assistant", "content": reply}
                    ]
                }

                writer.write(record)
                total += 1

    writer.close()
    print(f"\n✅ 生成完毕: {output_file} 共 {total} 条数据")


if __name__ == "__main__":
    main()

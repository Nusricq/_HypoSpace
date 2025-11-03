import json
import jsonlines
import random
from collections import defaultdict

TARGET_SIZE = 6000
PATH = "finetune_datasets/"
INPUT = PATH + "finetune_short_dataset.jsonl"
OUTPUT = PATH + f"finetune_short_dataset_{TARGET_SIZE}.jsonl"
SEED = 16

random.seed(SEED)


def extract_observation_id(prompt: str) -> str:
    for line in prompt.split("\n"):
        if "ID:" in line:
            return line.split("ID:")[-1].strip()
    return "unknown"


def main():
    print(f"读取 {INPUT} ...")

    buckets = defaultdict(list)
    total_data = []

    with jsonlines.open(INPUT, "r") as reader:
        for obj in reader:
            messages = obj["messages"]
            prompt = messages[0]["content"]
            obs_id = extract_observation_id(prompt)
            buckets[obs_id].append(obj)
            total_data.append(obj)

    print(f"发现 {len(total_data)} 条数据，{len(buckets)} 个 observation_id 分组")

    sampled = []

    for obs_id, group in buckets.items():
        prop = len(group) / len(total_data)
        n = min(int(round(prop * TARGET_SIZE)), len(group))
        sampled.extend(random.sample(group, n))

    # 如果还不够，随机补满
    if len(sampled) < TARGET_SIZE:
        sampled.extend(random.sample(total_data, TARGET_SIZE - len(sampled)))

    # 裁切为刚好2000
    sampled = sampled[:TARGET_SIZE]

    print(f"最终抽样: {len(sampled)} 条")

    with jsonlines.open(OUTPUT, mode="w") as writer:
        for item in sampled:
            writer.write(item)

    print(f"✅ 保存完成: {OUTPUT}")


if __name__ == "__main__":
    main()

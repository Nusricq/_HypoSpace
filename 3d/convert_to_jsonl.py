import json
import jsonlines

PATH = "./datasets/"
INPUT = PATH + "finetune_dataset_small.json"
OUTPUT = PATH + "finetune_dataset_small.jsonl"

def main():
    print(f"加载原始文件: {INPUT}")
    with open(INPUT, "r", encoding="utf-8") as f:
        data = json.load(f)

    print(f"共 {len(data)} 条训练数据，开始转为 JSONL 格式...")

    with jsonlines.open(OUTPUT, mode="w") as writer:
        for entry in data:
            # entry 是 [ {role,content}, {role,content} ]
            writer.write({"text": entry})

    print(f"✅ 已成功写入: {OUTPUT}")
    print("现在 HuggingFace AutoTrain 会乖乖把它当作 JSONL 处理啦！")

if __name__ == "__main__":
    main()

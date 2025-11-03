import json

input_file = "./finetune_datasets/finetune_short_dataset_6000.jsonl"
output_file = "finetune_datasets/train/train.jsonl"

cutting_date = "December 2023"
today_date = "03 Oct 2024"

system_prompt = f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: {cutting_date}\nToday Date: {today_date}\n\n<|eot_id|>"

with open(input_file, "r", encoding="utf-8") as fin, \
        open(output_file, "w", encoding="utf-8") as fout:
    for line in fin:
        data = json.loads(line)
        messages = data.get("messages", [])

        # 提取 user & assistant 内容
        user_msg = ""
        assistant_msg = ""

        for m in messages:
            if m.get("role") == "user":
                user_msg = m.get("content", "").strip()
            elif m.get("role") == "assistant":
                assistant_msg = m.get("content", "").strip()

        # 格式封装
        merged_text = (
                system_prompt +
                "<|start_header_id|>user<|end_header_id|>\n\n" +
                user_msg +
                "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n" +
                assistant_msg +
                "<|eot_id|>"
        )

        fout.write(json.dumps({"text": merged_text}, ensure_ascii=False) + "\n")

print("✅ 转换完成！已输出到：", output_file)

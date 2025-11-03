import os
import json
import random


def load_data_from_files(directory):
    """
    从指定目录加载所有JSON文件
    """
    data = []
    for filename in os.listdir(directory):
        if filename.endswith(".json"):
            filepath = os.path.join(directory, filename)
            with open(filepath, "r", encoding="utf-8") as f:
                content = json.load(f)
                data.extend(content.get("observation_sets", []))
    return data


def sample_data(data, n):
    """
    从数据中随机抽取n条数据
    """
    return random.sample(data, n)


def save_sampled_data(sampled_data, output_file):
    """
    将抽取的数据保存到指定文件
    """
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump({"observation_sets": sampled_data}, f, indent=2, ensure_ascii=False)


def create_test_dataset(input_directory, output_file, n):
    """
    创建检验用的数据集
    """
    # 从所有文件加载数据
    data = load_data_from_files(input_directory)

    # 随机抽取n条数据
    sampled_data = sample_data(data, n)

    # 保存到新的JSON文件
    save_sampled_data(sampled_data, output_file)
    print(f"已成功生成 {output_file}，包含 {n} 条数据。")


# 使用示例
input_directory = "path_to_your_datasets"  # 数据集文件存储的目录
output_file = "test_dataset.json"  # 输出检验用数据集的文件名
n = 100  # 抽取的条数

create_test_dataset(input_directory, output_file, n)

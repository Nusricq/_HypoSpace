运行方式：
进入3d目录下，在命令行中运行python run_3d_benchmark.py   --dataset "datasets/3d_grid3_h2_2.json"   --config "config/config_local.yaml"   --n-samples 36   --query-multiplier 1.0   --seed 33640597

目录解说：
3d-reconstruct-finetune：存储模型微调结果，以及微调中间过程。
config：存储调用模型的config文件。
datasets：存储调用模型可直接传入的数据集。
finetune_datasets：存储供模型微调使用的数据集，以及调用auto train进行微调的config。
modules：组成模型本体的重要代码。
results：模型运行结果显示。
run_3d_benchmark.py：模型自带的benchmark文件。
其余代码：在训练模型的过程中使用的辅助代码，无需过多关心。
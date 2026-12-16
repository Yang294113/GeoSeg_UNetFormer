# Potsdam 与 Vaihingen 对比实验

在 GeoSeg-main 根目录执行。沿用 pyramidmamba-r18 分支已经切好的数据，切换 `-c` 即可。每个模型在 config/potsdam 和 config/vaihingen 下各有一份独立配置，日志和 checkpoint 按数据集、模型、主干和裁剪大小隔离。

| 模型 | 编码器 | 实现与原版的关系 |
| --- | --- | --- |
| [CMTFNet](geoseg/models/CMTFNet.py) | ResNet-50 | 保留原 512 通道多尺度 Transformer 解码器、加权融合和 MAF。 |
| [EaNet](geoseg/models/EaNet.py) | ResNet-101 | 采用配套源码默认结构，最后阶段膨胀率 2、输出步长 16，保留并行 LKPP、全局池化和多级解码器。用 PyTorch BN 和 LeakyReLU 代替旧 InPlaceABNSync 扩展，不做跨卡 BN 同步。源码中的私有预训练路径换成官方 ImageNet 权重。 |
| [RS3Mamba](geoseg/models/RS3Mamba.py) | ResNet-18 + [VMamba-Tiny](geoseg/models/rs3mamba_vssm.py) | 保留双编码器、四级融合、解码器。VSS 块训练时启用梯度检查点节省显存。VMamba 跳过分类头、末端归一化及输入已改变的 patch embedding，其余层严格加载。 |
| [DeepLabV3+](geoseg/models/DeepLabV3Plus.py) | ResNet-50 | 移植所附 DeepLabV3Plus-Pytorch 的 DeepLabHeadV3Plus 与 ASPP，OS=16，空洞率 6/12/18，浅层投影到 48 通道。 |
| [PSPNet](geoseg/models/PSPNet.py) | ResNet-50S | 对照所附 Caffe PSPNet50 结构和作者的 PyTorch 实现移植，三层 3×3 输入卷积，OS=8，池化格数 1/2/3/6。训练时使用辅助头，验证与测试仅输出主预测。 |

各配置文件中的 `weights_name` 控制实验名。默认情况下，`weights_path`、`test_weights_name` 和 `log_name` 随它变化。只改日志目录时编辑 `log_name`，日志保存在 `lightning_logs/` 下。测试时如需读取同目录的 `last.ckpt`，设置 `test_weights_name = "last"`，无需写扩展名。

## 训练超参数

十组实验均训练 45 轮，训练裁剪为 768 × 768。各入口配置显式指定 max_epoch 和 crop_size，学习率、优化器、损失及批量按模型区分。

| 模型 | 初始学习率（含主干） | 优化器 | 权重衰减 | 损失 | 调度 | 每卡训练批量 | 训练上限 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CMTFNet | 0.0001 | AdamW | 0.01 | CE | 每轮 Poly，幂 0.9 | 8 | 45 轮 |
| EaNet | 0.01 | SGD，动量 0.9 | 0.0005 | CE + 0.5 × 边缘 Dice 损失 | 每步 Poly，幂 0.9 | 10 | 45 轮 |
| RS3Mamba | 0.01 | SGD，动量 0.9 | 0.0005 | CE | 第 25、35、45 轮起各乘 0.1 | 10 | 45 轮 |
| DeepLabV3+ | 主干 0.001，分割头 0.01 | SGD，动量 0.9 | 0.0001 | CE | 每步 Poly，幂 0.9 | 16 | 45 轮 |
| PSPNet | 主干 0.01，池化和预测头 0.1 | SGD，动量 0.9 | 0.0001 | 主 CE + 0.4 × 辅助 CE | 每步 Poly，幂 0.9 | 16 | 45 轮 |

DeepLabV3+ 使用本地 PyTorch 版 main.py 的优化器默认值和主干 BN 动量 0.01，原论文的 0.007 初始学习率未采用。PSPNet 使用[作者的训练脚本](https://github.com/hszhao/semseg/blob/master/tool/train.py)中的十倍头部学习率，采用普通 BN，单卡批量 16。两者均按本项目 45 轮计算 Poly 步数，忽略标签 6。两者的全局池化分支都使用 BN，训练时每卡至少 2 张图，显存不足时可降低 train_batch_size。

前三个模型默认使用全网单一学习率。可在对应文件中单独调整 backbone_lr 和 backbone_weight_decay。RS3Mamba 的主干分组包括 ResNet 和 VMamba。新实验名以 `v2-768crop-e45` 结尾，避免与旧版同名权重混用。

- CMTFNet 论文第 6 页给出 AdamW、初始学习率、权重衰减、交叉熵、Poly 和批量。[作者仓库](https://github.com/DrWuHonglin/CMTFNet) 未提供训练脚本。论文写最大训练次数 200，未明确 Poly 更新频率或单独的主干学习率。本次统一为 45 轮，每轮更新，主干同学习率。
- EaNet 采用论文第 3.3、4.1、4.3 节的遥感设置。配套的 `EaNet-master/configs/configurations.py` 是 19 类 Cityscapes 配置，其中的 1e-4、预热和 OHEM 未用于本实验。边缘项沿用 `EaNet-master/loss.py` 的 3×3 拉普拉斯、逐图 Dice 求和和加一平滑，按论文设 α=1、边缘系数 0.5。屏蔽标签 6 以及受其影响的边缘邻域。Poly 按 Lightning 估算的 45 轮总优化步数衰减，取消固定的 40000 步上限。
- RS3Mamba 依据论文第 3 页和 `RS3Mamba/train_Mamba.py`、`utils_Mamba.py`。原代码创建了半学习率列表，但 SGD 实际接收 `net.parameters()`。所有类别权重为 1。原脚本在每轮开始时调用调度器，这里已对齐 Lightning 的轮末调用时机。
- EaNet 和 RS3Mamba 没有提供 Potsdam 专属训练超参数，因此 Potsdam 复用各自的 Vaihingen 方案。批量按单卡实现，多卡时全局批量会相应增加。基线的 768 裁剪比两篇论文采用的裁剪更大，运行前需确认显存。

## 服务器准备

1. 复用能运行当前分支的环境。RS3Mamba 在 GPU 上使用 `mamba_ssm.ops.selective_scan_interface.selective_scan_fn`，需匹配服务器的 PyTorch 和 CUDA。CPU 实现用于小规模检查。无需 MONAI 或旧版 InPlaceABN。若旧版 Lightning 导入时报缺少 `pkg_resources`，需使用包含它的 setuptools（如 80.9.0）。
2. 将五份权重放入项目根目录的 `pretrain_weights/`。Git 忽略了 `*.pth`，单独拉代码不会带上权重。权重缺失或结构不匹配会直接报错，无联网下载或随机回退。
3. 沿用基线的切片，每个划分下包含 `images_1024/*.tif` 和 `masks_1024/*.png`。Linux 路径区分大小写，使用小写数据集目录。

| 数据集 | 训练 | 验证 | 测试 | 实际训练裁剪 |
| --- | --- | --- | --- | --- |
| Potsdam | data/potsdam/train | data/potsdam/val | data/potsdam/test | 768 × 768 |
| Vaihingen | data/vaihingen/train | data/vaihingen/test | data/vaihingen/test | 768 × 768 |

Vaihingen 基线中 `VaihingenDataset(transform=val_aug)` 默认读取 test。为保持可比性，这里也用 test 的 val_F1 选择最佳权重，因此该测试集参与了模型选择。五个对比模型均显式传入 768。

沿用各自基线的 train_aug、val_aug 和 0.25 Mosaic。验证批量为 8，4 个 worker。每轮验证并保留最佳 val_F1 和 last。

## 训练

仅检查新增模型可执行 `python -m tools.check_comparisons --device cuda --models deeplabv3plus pspnet`。

可先运行 `python -m tools.check_comparisons --device cuda`，逐个检查十份配置、离线加载、反向传播和验证输出。只准备好一个数据集时可追加 `--dataset vaihingen` 或 `--dataset potsdam`。检查仅截取增强后的 64 × 64 区域，不保存权重，不能据此估计正式训练的显存。

```bash
python train_supervision.py -c config/potsdam/cmtfnet.py
python train_supervision.py -c config/potsdam/eanet.py
python train_supervision.py -c config/potsdam/rs3mamba.py
python train_supervision.py -c config/potsdam/deeplabv3plus.py
python train_supervision.py -c config/potsdam/pspnet.py

python train_supervision.py -c config/vaihingen/cmtfnet.py
python train_supervision.py -c config/vaihingen/eanet.py
python train_supervision.py -c config/vaihingen/rs3mamba.py
python train_supervision.py -c config/vaihingen/deeplabv3plus.py
python train_supervision.py -c config/vaihingen/pspnet.py
```

## 测试

用相同的配置文件读取最佳 checkpoint。下面的循环会逐个测试已完成训练的十个实验。

```bash
for dataset in potsdam vaihingen; do
  for model in cmtfnet eanet rs3mamba deeplabv3plus pspnet; do
    python "${dataset}_test.py" -c "config/$dataset/$model.py" -o "fig_results/$dataset/$model" --rgb
  done
done
```

## 离线权重校验

在项目根目录执行 `sha256sum -c pretrain_weights/SHA256SUMS`。ResNet-18 来自本项目基线，VMamba-Tiny 来自随附 RS3Mamba/pretrain。ResNet-50 和 ResNet-101 使用 torchvision 的 ImageNet-1K V1 权重，来源为 [PyTorch ResNet-50](https://download.pytorch.org/models/resnet50-0676ba61.pth) 和 [PyTorch ResNet-101](https://download.pytorch.org/models/resnet101-63fe2227.pth)。

PSPNet 使用 timm resnet50s 对应的 [Gluon ResNet50 v1s](https://github.com/rwightman/pytorch-pretrained-gluonresnet/releases/download/v0.1/gluon_resnet50_v1s-1762acc0.pth) ImageNet 权重。DeepLabV3+ 复用已有的 resnet50-0676ba61.pth。

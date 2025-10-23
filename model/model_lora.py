import torch
from torch import optim, nn


class LoRA(nn.Module):
    """LoRA (Low-Rank Adaptation) 网络结构

    通过低秩分解实现参数高效微调，核心思想是:
    W = W_original + BA，其中B和A是低秩矩阵

    特性:
        1. 显著减少微调参数量
        2. 保持原始模型权重不变
        3. 可与原始模型权重并行计算
    """
    def __init__(self, in_features, out_features, rank):
        """
        初始化LoRA层
        Args:
            in_features: 输入特征维度
            out_features: 输出特征维度
            rank: 低秩矩阵的秩，控制模型容量和参数量
        """
        super().__init__()
        self.rank = rank  # 低秩矩阵的秩，影响模型容量和参数量
        self.A = nn.Linear(in_features, rank, bias=False)  # 低秩矩阵A [in_features, rank]
        self.B = nn.Linear(rank, out_features, bias=False)  # 低秩矩阵B [rank, out_features]

        # 初始化策略
        self.A.weight.data.normal_(mean=0.0, std=0.02)  # 矩阵A高斯初始化
        self.B.weight.data.zero_()  # 矩阵B零初始化，初始时BA=0不影响原始输出

    def forward(self, x):
        """前向传播
        Args:
            x: 输入张量 [..., in_features]

        Returns:
            输出张量 [..., out_features]
        """
        return self.B(self.A(x))  # BAx


def apply_lora(model, rank=8):
    """将LoRA适配器应用到模型的线性层

    遍历模型的所有模块，为符合条件的线性层添加LoRA适配器

    Args:
        model: 要应用LoRA的模型
        rank: LoRA的秩，默认为8

    注意:
        1. 仅对输入输出维度相同的线性层应用LoRA
        2. 保持原始权重不变，仅添加适配器
        3. 修改前向传播逻辑为: output = original(x) + lora(x)
    """
    for name, module in model.named_modules():
        # 仅对输入输出维度相同的线性层应用LoRA
        if isinstance(module, nn.Linear) and module.weight.shape[0] == module.weight.shape[1]:  # MiniMind线性层多为方阵，便于直接插入LoRA
            # 创建LoRA适配器并移动到相同设备
            lora = LoRA(module.weight.shape[0], module.weight.shape[1], rank=rank).to(model.device)  # 保证LoRA权重与原层处于同一设备
            setattr(module, "lora", lora)  # 将LoRA适配器附加到模块

            # 保存原始前向传播方法
            original_forward = module.forward  # 记录原始forward，避免直接覆盖后无法复原

            # 定义新的前向传播方法(显式绑定变量避免闭包问题)
            def forward_with_lora(x, layer1=original_forward, layer2=lora):
                """组合原始输出和LoRA适配器输出"""
                return layer1(x) + layer2(x)  # 原始权重保持冻结，仅叠加低秩增量

            # 替换前向传播方法
            module.forward = forward_with_lora  # 动态猴子补丁，将LoRA输出与原层输出相加


def load_lora(model, path):
    """加载LoRA适配器权重

    Args:
        model: 已应用LoRA的模型
        path: LoRA权重文件路径

    注意:
        1. 仅加载模型中存在的LoRA适配器权重
        2. 自动匹配设备位置
        3. 忽略原始模型权重，仅更新LoRA部分
    """
    # 加载状态字典到模型所在设备
    state_dict = torch.load(path, map_location=model.device)  # map_location确保LoRA权重加载到目标设备

    # 遍历模型，为每个LoRA适配器加载对应权重
    for name, module in model.named_modules():
        if hasattr(module, 'lora'):
            # 提取与当前模块相关的LoRA权重
            lora_state = {
                k.replace(f'{name}.lora.', ''): v  # 去掉前缀匹配nn.Module内部state_dict命名
                for k, v in state_dict.items()
                if f'{name}.lora.' in k
            }
            # 加载权重
            module.lora.load_state_dict(lora_state)  # 仅更新LoRA增量矩阵，原层权重保持不变


def save_lora(model, path):
    """保存LoRA适配器权重

    Args:
        model: 已应用LoRA的模型
        path: 保存路径

    注意:
        1. 仅保存LoRA适配器权重，不保存原始模型权重
        2. 使用模块全名作为键前缀，便于后续加载
        3. 文件格式为PyTorch state_dict
    """
    state_dict = {}  # 汇总所有LoRA权重，存成扁平字典
    # 收集所有LoRA适配器的状态字典
    for name, module in model.named_modules():
        if hasattr(module, 'lora'):
            # 为每个LoRA权重添加模块名前缀
            lora_state = {
                f'{name}.lora.{k}': v  # 记录原始模块路径，方便load时反查
                for k, v in module.lora.state_dict().items()
            }
            state_dict.update(lora_state)

    # 保存到指定路径
    torch.save(state_dict, path)  # 仅保存LoRA增量，主模型权重可复用原checkpoint

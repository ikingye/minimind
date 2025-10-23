# 导入必要的库和模块
import os
import sys

# 设置包名和路径
__package__ = "scripts"  # 设置当前包名
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))  # 添加项目根目录到Python路径

# 导入深度学习相关库
import torch
import warnings
from transformers import AutoTokenizer, AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

# 忽略UserWarning类别的警告
warnings.filterwarnings('ignore', category=UserWarning)


def convert_torch2transformers_minimind(torch_path, transformers_path, dtype=torch.bfloat16):
    """
    将PyTorch格式的MiniMind模型转换为Transformers格式

    Args:
        torch_path: PyTorch模型权重文件路径
        transformers_path: 转换后保存的Transformers格式路径
        dtype: 模型权重数据类型，默认为bfloat16
    """
    # 注册MiniMind配置和模型类，使其可以被AutoClass识别
    MiniMindConfig.register_for_auto_class()
    MiniMindForCausalLM.register_for_auto_class("AutoModelForCausalLM")  # 让Transformers的Auto类识别自定义模型

    # 初始化MiniMind模型
    lm_model = MiniMindForCausalLM(lm_config)

    # 自动检测设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 加载PyTorch模型权重
    state_dict = torch.load(torch_path, map_location=device)
    lm_model.load_state_dict(state_dict, strict=False)  # 允许存在冗余键，兼容不同版本权重

    # 转换模型权重精度
    lm_model = lm_model.to(dtype)  # 统一权重量化精度，方便推理部署

    # 计算并打印模型参数量
    model_params = sum(p.numel() for p in lm_model.parameters() if p.requires_grad)
    print(f'模型参数: {model_params / 1e6} 百万 = {model_params / 1e9} B (Billion)')

    # 保存为Transformers格式
    lm_model.save_pretrained(transformers_path, safe_serialization=False)

    # 加载并保存tokenizer
    tokenizer = AutoTokenizer.from_pretrained('../model/')  # 复制原始tokenizer以保持词表一致
    tokenizer.save_pretrained(transformers_path)

    print(f"模型已保存为 Transformers-MiniMind 格式: {transformers_path}")


def convert_torch2transformers_llama(torch_path, transformers_path, dtype=torch.bfloat16):
    """
    将PyTorch格式的MiniMind模型转换为Llama兼容的Transformers格式

    Args:
        torch_path: PyTorch模型权重文件路径
        transformers_path: 转换后保存的Transformers格式路径
        dtype: 模型权重数据类型，默认为bfloat16
    """
    # 自动检测设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 加载PyTorch模型权重
    state_dict = torch.load(torch_path, map_location=device)

    # 创建Llama兼容的配置
    llama_config = LlamaConfig(
        vocab_size=lm_config.vocab_size,  # 词表大小
        hidden_size=lm_config.hidden_size,  # 隐藏层维度
        intermediate_size=64 * ((int(lm_config.hidden_size * 8 / 3) + 64 - 1) // 64),  # 中间层维度
        num_hidden_layers=lm_config.num_hidden_layers,  # 隐藏层数量
        num_attention_heads=lm_config.num_attention_heads,  # 注意力头数
        num_key_value_heads=lm_config.num_key_value_heads,  # KV头数
        max_position_embeddings=lm_config.max_seq_len,  # 最大序列长度
        rms_norm_eps=lm_config.rms_norm_eps,  # RMSNorm的epsilon
        rope_theta=lm_config.rope_theta,  # RoPE旋转位置编码的theta参数
    )

    # 初始化Llama模型
    llama_model = LlamaForCausalLM(llama_config)

    # 加载权重
    llama_model.load_state_dict(state_dict, strict=False)

    # 转换模型权重精度
    llama_model = llama_model.to(dtype)  # 与主模型保持相同精度

    # 保存为Transformers格式
    llama_model.save_pretrained(transformers_path)

    # 计算并打印模型参数量
    model_params = sum(p.numel() for p in llama_model.parameters() if p.requires_grad)
    print(f'模型参数: {model_params / 1e6} 百万 = {model_params / 1e9} B (Billion)')

    # 加载并保存tokenizer
    tokenizer = AutoTokenizer.from_pretrained('../model/')
    tokenizer.save_pretrained(transformers_path)

    print(f"模型已保存为 Transformers-Llama 格式: {transformers_path}")


def convert_transformers2torch(transformers_path, torch_path):
    """
    将Transformers格式的模型转换回PyTorch格式

    Args:
        transformers_path: Transformers格式模型路径
        torch_path: 转换后保存的PyTorch格式路径
    """
    # 从Transformers加载模型
    model = AutoModelForCausalLM.from_pretrained(transformers_path, trust_remote_code=True)  # 允许加载自定义结构

    # 保存为PyTorch格式
    torch.save(model.state_dict(), torch_path)

    print(f"模型已保存为 PyTorch 格式: {torch_path}")


if __name__ == '__main__':
    # 初始化MiniMind配置
    lm_config = MiniMindConfig(
        hidden_size=768,  # 隐藏层维度
        num_hidden_layers=16,  # 隐藏层数量
        max_seq_len=8192,  # 最大序列长度
        use_moe=False  # 是否使用MoE结构
    )

    # 定义输入输出路径
    torch_path = f"../out/full_sft_{lm_config.hidden_size}{'_moe' if lm_config.use_moe else ''}.pth"
    transformers_path = '../MiniMind2'

    # 执行转换
    convert_torch2transformers_minimind(torch_path, transformers_path)

    # 注释掉的代码 - 反向转换示例
    # convert_transformers2torch(transformers_path, torch_path)

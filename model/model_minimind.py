# 📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘
#                                             MiniMind Config
# 📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘

from transformers import PretrainedConfig


class MiniMindConfig(PretrainedConfig):
    """MiniMind 模型的配置类，定义了模型的所有可配置参数

    属性:
        model_type: 模型类型标识，用于HuggingFace模型库
        dropout: dropout概率，用于防止过拟合
        bos_token_id: 句子开始token的ID
        eos_token_id: 句子结束token的ID
        hidden_act: 隐藏层激活函数，默认为SiLU
        hidden_size: 隐藏层维度大小
        intermediate_size: FFN中间层维度，未设置时自动计算
        max_position_embeddings: 最大位置编码长度
        num_attention_heads: 注意力头的数量
        num_hidden_layers: Transformer层的数量
        num_key_value_heads: KV头的数量(用于分组注意力)
        vocab_size: 词表大小
        rms_norm_eps: RMSNorm的epsilon值
        rope_theta: RoPE旋转位置编码的theta参数
        flash_attn: 是否使用Flash Attention加速
        use_moe: 是否使用MoE结构
        num_experts_per_tok: 每个token选择的专家数量
        n_routed_experts: 路由专家的总数
        n_shared_experts: 共享专家的数量
        scoring_func: 专家评分函数
        aux_loss_alpha: 辅助损失权重
        seq_aux: 是否在序列级别计算辅助损失
        norm_topk_prob: 是否对top-k概率进行归一化
    """
    model_type = "minimind"  # 模型类型标识，用于HuggingFace模型库

    def __init__(
            self,
            dropout: float = 0.0,  # dropout概率，用于防止过拟合
            bos_token_id: int = 1,  # 句子开始token的ID
            eos_token_id: int = 2,  # 句子结束token的ID
            hidden_act: str = 'silu',  # 隐藏层激活函数，默认为SiLU
            hidden_size: int = 512,  # 隐藏层维度大小
            intermediate_size: int = None,  # FFN中间层维度，未设置时自动计算
            max_position_embeddings: int = 32768,  # 最大位置编码长度
            num_attention_heads: int = 8,  # 注意力头的数量
            num_hidden_layers: int = 8,  # Transformer层的数量
            num_key_value_heads: int = 2,  # KV头的数量(用于分组注意力)
            vocab_size: int = 6400,  # 词表大小
            rms_norm_eps: float = 1e-05,  # RMSNorm的epsilon值
            rope_theta: int = 1000000.0,  # RoPE旋转位置编码的theta参数
            flash_attn: bool = True,  # 是否使用Flash Attention加速
            use_moe: bool = False,  # 是否使用MoE结构
            num_experts_per_tok: int = 2,  # 每个token选择的专家数量
            n_routed_experts: int = 4,  # 路由专家的总数
            n_shared_experts: int = 1,  # 共享专家的数量
            scoring_func: str = 'softmax',  # 专家评分函数
            aux_loss_alpha: float = 0.1,  # 辅助损失权重
            seq_aux: bool = True,  # 是否在序列级别计算辅助损失
            norm_topk_prob: bool = True,  # 是否对top-k概率进行归一化
            **kwargs
    ):
        super().__init__(**kwargs)
        # 基础配置参数
        self.dropout = dropout
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.hidden_act = hidden_act
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.max_position_embeddings = max_position_embeddings
        self.num_attention_heads = num_attention_heads
        self.num_hidden_layers = num_hidden_layers
        self.num_key_value_heads = num_key_value_heads
        self.vocab_size = vocab_size
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = rope_theta
        self.flash_attn = flash_attn

        # MoE相关配置参数
        self.use_moe = use_moe
        self.num_experts_per_tok = num_experts_per_tok  # 每个token选择的专家数量
        self.n_routed_experts = n_routed_experts  # 路由专家的总数
        self.n_shared_experts = n_shared_experts  # 共享专家的数量
        self.scoring_func = scoring_func  # 专家评分函数，影响专家选择机制
        self.aux_loss_alpha = aux_loss_alpha  # 控制专家负载均衡的辅助损失权重
        self.seq_aux = seq_aux  # 序列级别辅助损失可以更好地平衡长序列中的专家使用
        self.norm_topk_prob = norm_topk_prob  # 归一化top-k概率使专家选择更稳定


# 📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘
#                                             MiniMind Model
# 📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘

import math
import torch
from torch import nn
from transformers.activations import ACT2FN
from typing import Optional, Tuple, List, Union
import torch.nn.functional as F
from transformers import PreTrainedModel, GenerationMixin, PretrainedConfig
from transformers.modeling_outputs import CausalLMOutputWithPast


class RMSNorm(torch.nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x):
        # 以向量的均方根为尺度进行归一化，避免方差随维度变化
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        return self.weight * self._norm(x.float()).type_as(x)


def precompute_freqs_cis(dim: int, end: int = int(32 * 1024), theta: float = 1e6):
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))  # 为每个偶数维度生成旋转频率
    t = torch.arange(end, device=freqs.device)  # 位置索引
    freqs = torch.outer(t, freqs).float()  # 构造所有位置的旋转角
    # cos/sin各复制一份给奇偶维度，实现复数旋转的实部与虚部
    freqs_cos = torch.cat([torch.cos(freqs), torch.cos(freqs)], dim=-1)
    freqs_sin = torch.cat([torch.sin(freqs), torch.sin(freqs)], dim=-1)
    return freqs_cos, freqs_sin


def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    def rotate_half(x):
        return torch.cat((-x[..., x.shape[-1] // 2:], x[..., : x.shape[-1] // 2]), dim=-1)  # 前后半区互换并取负，等价于复数乘以i

    # 在给定维度扩展cos/sin到形状兼容的长度，实现对多头/批次的广播
    q_embed = (q * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(q) * sin.unsqueeze(unsqueeze_dim))
    k_embed = (k * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(k) * sin.unsqueeze(unsqueeze_dim))
    return q_embed, k_embed


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """torch.repeat_interleave(x, dim=2, repeats=n_rep)"""
    bs, slen, num_key_value_heads, head_dim = x.shape
    if n_rep == 1:
        return x
    # 将较少的KV头复制到查询头数量，维持Grouped-Query-Attention的可兼容接口
    return (
        x[:, :, :, None, :]
        .expand(bs, slen, num_key_value_heads, n_rep, head_dim)  # 在头维上复制KV，随后reshape回连续头
        .reshape(bs, slen, num_key_value_heads * n_rep, head_dim)  # 展平复制后的头，匹配注意力头数
    )


class Attention(nn.Module):
    """实现分组注意力机制，支持Flash Attention和KV缓存

    特性:
        - 支持旋转位置编码(RoPE)
        - 支持KV缓存用于高效推理
        - 自动选择Flash Attention或标准注意力实现
        - 支持分组注意力(heads > kv_heads)
    """
    def __init__(self, args: MiniMindConfig):
        """
        初始化注意力层
        Args:
            args: MiniMind配置参数
        """
        super().__init__()
        # 分组注意力配置
        self.num_key_value_heads = args.num_attention_heads if args.num_key_value_heads is None else args.num_key_value_heads
        assert args.num_attention_heads % self.num_key_value_heads == 0, "num_attention_heads必须能被num_key_value_heads整除"

        # 注意力头相关参数
        self.n_local_heads = args.num_attention_heads  # 总注意力头数
        self.n_local_kv_heads = self.num_key_value_heads  # KV头数
        self.n_rep = self.n_local_heads // self.n_local_kv_heads  # 每个KV头重复次数
        self.head_dim = args.hidden_size // args.num_attention_heads  # 每个头的维度

        # 投影矩阵
        self.q_proj = nn.Linear(args.hidden_size, args.num_attention_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(args.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(args.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(args.num_attention_heads * self.head_dim, args.hidden_size, bias=False)

        # Dropout配置
        self.attn_dropout = nn.Dropout(args.dropout)  # 注意力分数dropout
        self.resid_dropout = nn.Dropout(args.dropout)  # 输出dropout
        self.dropout = args.dropout  # 基础dropout率

        # 是否能走PyTorch原生Flash Attention的快速实现
        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention') and args.flash_attn  # 同时满足PyTorch支持和配置开关

    def forward(self,
                x: torch.Tensor,
                position_embeddings: Tuple[torch.Tensor, torch.Tensor],
                past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
                use_cache=False,
                attention_mask: Optional[torch.Tensor] = None):
        """前向传播

        Args:
            x: 输入张量 [batch_size, seq_len, hidden_size]
            position_embeddings: 旋转位置编码的cos和sin值
            past_key_value: 缓存的KV值，用于增量解码
            use_cache: 是否缓存当前KV值
            attention_mask: 注意力掩码

        Returns:
            output: 注意力输出 [batch_size, seq_len, hidden_size]
            past_kv: 缓存的KV值(如果use_cache=True)
        """
        bsz, seq_len, _ = x.shape

        # 1. 线性投影得到QKV
        xq, xk, xv = self.q_proj(x), self.k_proj(x), self.v_proj(x)

        # 2. 重塑张量形状为多头形式
        xq = xq.view(bsz, seq_len, self.n_local_heads, self.head_dim)
        xk = xk.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)
        xv = xv.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)

        # 3. 应用旋转位置编码
        cos, sin = position_embeddings
        xq, xk = apply_rotary_pos_emb(xq, xk, cos[:seq_len], sin[:seq_len])

        # 4. KV缓存处理
        if past_key_value is not None:
            xk = torch.cat([past_key_value[0], xk], dim=1)  # 拼接缓存的K和当前K
            xv = torch.cat([past_key_value[1], xv], dim=1)  # 拼接缓存的V和当前V
        past_kv = (xk, xv) if use_cache else None  # 决定是否返回当前KV用于缓存

        # 5. 调整张量维度并重复KV头以匹配Q头数量
        xq, xk, xv = (
            xq.transpose(1, 2),  # [bsz, n_heads, seq_len, head_dim]
            repeat_kv(xk, self.n_rep).transpose(1, 2),  # 重复KV头以匹配Q头数量
            repeat_kv(xv, self.n_rep).transpose(1, 2)
        )

        # 6. 注意力计算
        if self.flash and seq_len != 1:  # 使用Flash Attention加速
            dropout_p = self.dropout if self.training else 0.0  # 推理阶段强制关闭注意力dropout，避免随机性
            attn_mask = None
            if attention_mask is not None:
                # Flash Attention 期望传入 bool 掩码，维度需展开到 [batch, head, query, key]
                attn_mask = attention_mask.view(bsz, 1, 1, -1).expand(bsz, self.n_local_heads, seq_len, -1)
                attn_mask = attn_mask.bool()

            # Flash Attention核心计算
            output = F.scaled_dot_product_attention(
                xq, xk, xv,
                attn_mask=attn_mask,
                dropout_p=dropout_p,
                is_causal=True
            )
        else:  # 标准注意力实现
            # 6.1 计算注意力分数
            scores = (xq @ xk.transpose(-2, -1)) / math.sqrt(self.head_dim)  # 点积注意力并按维度缩放

            # 6.2 应用因果掩码
            scores = scores + torch.triu(
                torch.full((seq_len, seq_len), float("-inf"), device=scores.device),
                diagonal=1
            ).unsqueeze(0).unsqueeze(0)  # 上三角填充 -inf，强制注意力遵循自回归顺序

            # 6.3 应用额外注意力掩码(如padding mask)
            if attention_mask is not None:
                extended_attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)  # 插入head与query维度，方便广播到scores
                extended_attention_mask = (1.0 - extended_attention_mask) * -1e9  # 将padding位置置为-1e9，softmax后近似0权重
                scores = scores + extended_attention_mask

            # 6.4 softmax和dropout
            scores = F.softmax(scores.float(), dim=-1).type_as(xq)  # 先转float32提升数值稳定性，再转回原dtype
            scores = self.attn_dropout(scores)  # 训练时对注意力权重进行dropout

            # 6.5 加权求和
            output = scores @ xv

        # 7. 输出处理
        output = output.transpose(1, 2).reshape(bsz, seq_len, -1)  # 合并多头
        output = self.resid_dropout(self.o_proj(output))  # 输出投影和dropout

        return output, past_kv


class FeedForward(nn.Module):
    """实现门控线性单元(Gated Linear Unit)风格的前馈网络

    采用SwiGLU激活函数，计算流程为：
    output = dropout(down_proj(act_fn(gate_proj(x)) * up_proj(x)))

    这种结构相比传统FFN能更好地捕获非线性特征，同时保持计算效率
    """
    def __init__(self, config: MiniMindConfig):
        """
        初始化前馈网络
        Args:
            config: MiniMind配置参数
        """
        super().__init__()
        # 自动计算中间层维度(如果未指定)
        if config.intermediate_size is None:
            intermediate_size = int(config.hidden_size * 8 / 3)  # 原始维度
            config.intermediate_size = 64 * ((intermediate_size + 64 - 1) // 64)  # 对齐到64的倍数

        # 三个线性投影层
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)  # 门控投影
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)  # 降维投影
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)  # 上投影

        # 正则化配置
        self.dropout = nn.Dropout(config.dropout)  # 输出dropout

        # 激活函数(默认为SiLU)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        """前向传播
        Args:
            x: 输入张量 [batch_size, seq_len, hidden_size]

        Returns:
            前馈网络输出 [batch_size, seq_len, hidden_size]
        """
        # 1. 门控投影和上投影
        gate = self.act_fn(self.gate_proj(x))  # 应用激活函数
        up = self.up_proj(x)  # 上投影

        # 2. 门控相乘和降维
        output = gate * up  # 门控机制
        output = self.down_proj(output)  # 降维到原始hidden_size

        # 3. 应用dropout
        return self.dropout(output)


class MoEGate(nn.Module):
    """MoE (Mixture of Experts) 门控机制，负责为每个token选择top-k专家

    主要功能:
        1. 计算每个token对各个专家的评分
        2. 选择top-k专家
        3. 计算辅助损失(用于专家负载均衡)
    """
    def __init__(self, config: MiniMindConfig):
        """
        初始化MoE门控
        Args:
            config: MiniMind配置参数
        """
        super().__init__()
        self.config = config
        self.top_k = config.num_experts_per_tok  # 每个token选择的专家数量
        self.n_routed_experts = config.n_routed_experts  # 路由专家总数

        # 评分和损失相关配置
        self.scoring_func = config.scoring_func  # 评分函数类型(目前仅支持softmax)
        self.alpha = config.aux_loss_alpha  # 辅助损失权重
        self.seq_aux = config.seq_aux  # 是否在序列级别计算辅助损失

        # 门控参数
        self.norm_topk_prob = config.norm_topk_prob  # 是否对top-k概率归一化
        self.gating_dim = config.hidden_size  # 门控输入维度
        self.weight = nn.Parameter(torch.empty((self.n_routed_experts, self.gating_dim)))  # 门控权重矩阵
        self.reset_parameters()  # 初始化权重

    def reset_parameters(self) -> None:
        """使用Kaiming均匀分布初始化门控权重"""
        import torch.nn.init as init
        init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, hidden_states):
        """前向传播
        Args:
            hidden_states: 输入隐藏状态 [batch_size, seq_len, hidden_size]

        Returns:
            topk_idx: 选择的专家索引 [batch_size*seq_len, top_k]
            topk_weight: 对应的专家权重 [batch_size*seq_len, top_k]
            aux_loss: 辅助损失值(训练时非零)
        """
        bsz, seq_len, h = hidden_states.shape
        hidden_states = hidden_states.view(-1, h)  # 展平batch和sequence维度，一次线性层即可获得所有token的专家得分

        # 1. 计算专家评分
        logits = F.linear(hidden_states, self.weight, None)  # [bsz*seq_len, n_routed_experts]

        # 2. 应用评分函数(目前仅支持softmax)
        if self.scoring_func == 'softmax':
            scores = logits.softmax(dim=-1)  # 归一化为概率分布
        else:
            raise NotImplementedError(f'insupportable scoring function for MoE gating: {self.scoring_func}')

        # 3. 选择top-k专家
        topk_weight, topk_idx = torch.topk(scores, k=self.top_k, dim=-1, sorted=False)  # 仅保留最可能的专家

        # 4. 可选: 对top-k权重归一化
        if self.top_k > 1 and self.norm_topk_prob:
            denominator = topk_weight.sum(dim=-1, keepdim=True) + 1e-20  # 添加极小值防止除零
            topk_weight = topk_weight / denominator  # 归一化后权重之和为1

        # 5. 计算辅助损失(仅在训练时)
        if self.training and self.alpha > 0.0:
            scores_for_aux = scores  # 记录完整概率分布供负载均衡使用
            aux_topk = self.top_k
            topk_idx_for_aux_loss = topk_idx.view(bsz, -1)  # [bsz, seq_len*top_k]，便于按样本统计专家使用量

            if self.seq_aux:  # 序列级别辅助损失
                scores_for_seq_aux = scores_for_aux.view(bsz, seq_len, -1)
                ce = torch.zeros(bsz, self.n_routed_experts, device=hidden_states.device)  # 统计序列内专家使用频率
                # 计算每个专家的token分配频率
                ce.scatter_add_(1, topk_idx_for_aux_loss,
                              torch.ones(bsz, seq_len * aux_topk, device=hidden_states.device)).div_(
                    seq_len * aux_topk / self.n_routed_experts)
                # 计算辅助损失
                aux_loss = (ce * scores_for_seq_aux.mean(dim=1)).sum(dim=1).mean() * self.alpha
            else:  # token级别辅助损失
                mask_ce = F.one_hot(topk_idx_for_aux_loss.view(-1), num_classes=self.n_routed_experts)
                ce = mask_ce.float().mean(0)  # 专家选择频率
                Pi = scores_for_aux.mean(0)    # 专家评分均值
                fi = ce * self.n_routed_experts  # 归一化因子
                aux_loss = (Pi * fi).sum() * self.alpha  # 辅助损失
        else:
            aux_loss = 0  # 推理时不计算辅助损失

        return topk_idx, topk_weight, aux_loss


class MOEFeedForward(nn.Module):
    """MoE (Mixture of Experts) 前馈网络实现

    特性:
        1. 包含多个专家网络(FeedForward)和一个门控网络(MoEGate)
        2. 支持共享专家机制
        3. 训练和推理使用不同的计算路径
        4. 自动计算辅助损失用于专家负载均衡
    """
    def __init__(self, config: MiniMindConfig):
        """
        初始化MOEFeedForward
        Args:
            config: MiniMind配置参数
        """
        super().__init__()
        self.config = config
        # 初始化路由专家
        self.experts = nn.ModuleList([
            FeedForward(config) for _ in range(config.n_routed_experts)
        ])
        # 初始化门控网络
        self.gate = MoEGate(config)
        # 初始化共享专家(如果配置)
        if config.n_shared_experts > 0:
            self.shared_experts = nn.ModuleList([
                FeedForward(config) for _ in range(config.n_shared_experts)
            ])

    def forward(self, x):
        """前向传播
        Args:
            x: 输入张量 [batch_size, seq_len, hidden_size]

        Returns:
            经过MoE处理后的输出 [batch_size, seq_len, hidden_size]
        """
        identity = x  # 保存原始输入用于残差连接
        orig_shape = x.shape
        bsz, seq_len, _ = x.shape

        # 1. 通过门控网络选择专家
        topk_idx, topk_weight, aux_loss = self.gate(x)
        x = x.view(-1, x.shape[-1])  # 展平batch和sequence维度，方便逐token路由到专家
        flat_topk_idx = topk_idx.view(-1)  # 每个token实际选择到的专家编号

        # 2. 训练和推理使用不同计算路径
        if self.training:
            # 训练路径: 显式计算所有专家的输出
            x = x.repeat_interleave(self.config.num_experts_per_tok, dim=0)  # 为每个token复制top-k份输入，使同一专家的token连在一起
            y = torch.empty_like(x, dtype=torch.float16)  # 预先分配专家输出缓冲，节省重复拼接
            for i, expert in enumerate(self.experts):
                y[flat_topk_idx == i] = expert(x[flat_topk_idx == i]).to(y.dtype)  # 仅对被路由的token前向
            y = (y.view(*topk_weight.shape, -1) * topk_weight.unsqueeze(-1)).sum(dim=1)  # 按权重聚合专家输出
            y = y.view(*orig_shape)
        else:
            # 推理路径: 使用优化的moe_infer方法
            y = self.moe_infer(x, flat_topk_idx, topk_weight.view(-1, 1)).view(*orig_shape)

        # 3. 添加共享专家输出(如果配置)
        if self.config.n_shared_experts > 0:
            for expert in self.shared_experts:
                y = y + expert(identity)

        # 4. 保存辅助损失用于反向传播
        self.aux_loss = aux_loss
        return y

    @torch.no_grad()
    def moe_infer(self, x, flat_expert_indices, flat_expert_weights):
        """优化的推理路径实现

        Args:
            x: 展平的输入张量 [batch_size*seq_len, hidden_size]
            flat_expert_indices: 展平的专家索引 [batch_size*seq_len*top_k]
            flat_expert_weights: 展平的专家权重 [batch_size*seq_len*top_k, 1]

        Returns:
            专家输出的加权和 [batch_size*seq_len, hidden_size]
        """
        expert_cache = torch.zeros_like(x)  # 收集所有专家的加权输出
        idxs = flat_expert_indices.argsort()  # 按专家ID排序便于批量处理
        tokens_per_expert = flat_expert_indices.bincount().cpu().numpy().cumsum(0)  # 前缀和表示每位专家的token区间边界
        token_idxs = idxs // self.config.num_experts_per_tok  # 还原排序后对应的token位置

        # 按专家分组处理
        for i, end_idx in enumerate(tokens_per_expert):
            start_idx = 0 if i == 0 else tokens_per_expert[i - 1]  # 当前专家负责的token范围左边界
            if start_idx == end_idx:
                continue

            expert = self.experts[i]
            exp_token_idx = token_idxs[start_idx:end_idx]  # 该专家当前负责的token索引
            expert_tokens = x[exp_token_idx]  # 切出该专家需要处理的token子集

            # 计算专家输出并加权
            expert_out = expert(expert_tokens).to(expert_cache.dtype)
            expert_out.mul_(flat_expert_weights[idxs[start_idx:end_idx]])  # 直接乘以对应的路由权重

            # 累加到专家缓存
            expert_cache.scatter_add_(
                0,
                exp_token_idx.view(-1, 1).repeat(1, x.shape[-1]),  # 将结果累积到原token位置
                expert_out
            )

        return expert_cache


class MiniMindBlock(nn.Module):
    """MiniMind 的单个Transformer层，包含自注意力机制和前馈网络

    结构:
        1. 输入层归一化(RMSNorm)
        2. 自注意力机制(支持KV缓存)
        3. 残差连接
        4. 后注意力层归一化(RMSNorm)
        5. 前馈网络(标准FFN或MoE)
        6. 残差连接
    """
    def __init__(self, layer_id: int, config: MiniMindConfig):
        """
        初始化Transformer层
        Args:
            layer_id: 层ID，用于调试和可视化
            config: MiniMind配置参数
        """
        super().__init__()
        # 注意力头相关参数
        self.num_attention_heads = config.num_attention_heads
        self.hidden_size = config.hidden_size
        self.head_dim = config.hidden_size // config.num_attention_heads

        # 核心组件
        self.self_attn = Attention(config)  # 自注意力机制
        self.layer_id = layer_id  # 层标识

        # 归一化层
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)  # 注意力前归一化
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)  # FFN前归一化

        # 前馈网络(根据配置选择标准FFN或MoE)
        self.mlp = FeedForward(config) if not config.use_moe else MOEFeedForward(config)

    def forward(self, hidden_states, position_embeddings, past_key_value=None, use_cache=False, attention_mask=None):
        """前向传播
        Args:
            hidden_states: 输入隐藏状态 [batch_size, seq_len, hidden_size]
            position_embeddings: 旋转位置编码的cos和sin值
            past_key_value: 缓存的KV值，用于增量解码
            use_cache: 是否缓存当前KV值
            attention_mask: 注意力掩码

        Returns:
            hidden_states: 输出隐藏状态 [batch_size, seq_len, hidden_size]
            present_key_value: 当前层的KV缓存(如果use_cache=True)
        """
        # 1. 保存残差连接
        residual = hidden_states  # 保存输入以便后续残差回加

        # 2. 自注意力计算
        hidden_states, present_key_value = self.self_attn(
            self.input_layernorm(hidden_states),  # 输入归一化
            position_embeddings,
            past_key_value,
            use_cache,
            attention_mask
        )

        # 3. 第一次残差连接
        hidden_states += residual  # 残差连接：将注意力子层输出回加到原输入

        # 4. 前馈网络计算
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))

        return hidden_states, present_key_value


class MiniMindModel(nn.Module):
    """MiniMind 的核心模型实现，包含完整的Transformer架构

    特性:
        1. 支持旋转位置编码(RoPE)
        2. 支持KV缓存用于高效推理
        3. 可配置的MoE专家系统
        4. 兼容HuggingFace的PretrainedModel接口
    """
    def __init__(self, config: MiniMindConfig):
        """
        初始化MiniMind模型
        Args:
            config: MiniMind配置参数
        """
        super().__init__()
        self.config = config
        # 基础参数
        self.vocab_size = config.vocab_size  # 词表大小
        self.num_hidden_layers = config.num_hidden_layers  # Transformer层数

        # 核心组件
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)  # token嵌入
        self.dropout = nn.Dropout(config.dropout)  # 输入dropout，训练时随机屏蔽一部分嵌入特征
        self.layers = nn.ModuleList([  # Transformer层堆叠
            MiniMindBlock(layer_id=l, config=config)
            for l in range(self.num_hidden_layers)
        ])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)  # 输出归一化

        # 预计算旋转位置编码
        freqs_cos, freqs_sin = precompute_freqs_cis(
            dim=config.hidden_size // config.num_attention_heads,
            end=config.max_position_embeddings,
            theta=config.rope_theta
        )
        # 注册为buffer(不参与训练)
        self.register_buffer("freqs_cos", freqs_cos, persistent=False)  # 注册为buffer，参与设备迁移但不计入梯度
        self.register_buffer("freqs_sin", freqs_sin, persistent=False)

    def forward(self,
                input_ids: Optional[torch.Tensor] = None,
                attention_mask: Optional[torch.Tensor] = None,
                past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
                use_cache: bool = False,
                **kwargs):
        """前向传播
        Args:
            input_ids: 输入token IDs [batch_size, seq_len]
            attention_mask: 注意力掩码 [batch_size, seq_len]
            past_key_values: 缓存的KV值列表，每个元素对应一个层的KV缓存
            use_cache: 是否缓存当前KV值用于增量解码

        Returns:
            hidden_states: 最后一层的隐藏状态 [batch_size, seq_len, hidden_size]
            presents: 当前层的KV缓存(如果use_cache=True)
            aux_loss: MoE辅助损失总和(如果使用MoE)
        """
        batch_size, seq_length = input_ids.shape

        # 1. 初始化KV缓存
        past_key_values = past_key_values or [None] * len(self.layers)  # 若未传入缓存，构造与层数一致的占位列表
        # 若传入缓存，start_pos用于在RoPE表中对齐历史序列的末尾
        start_pos = past_key_values[0][0].shape[1] if past_key_values[0] is not None else 0  # 已缓存序列长度，用于在RoPE表中对齐当前窗口

        # 2. token嵌入和dropout
        hidden_states = self.dropout(self.embed_tokens(input_ids))  # 词嵌入后立即加dropout，缓解过拟合

        # 3. 准备位置编码
        position_embeddings = (
            self.freqs_cos[start_pos:start_pos + seq_length],
            self.freqs_sin[start_pos:start_pos + seq_length]
        )  # 从RoPE查表中切片出当前序列所需的cos/sin值

        # 4. 逐层计算
        presents = []  # 收集各层最新的KV缓存，供后续解码复用
        for layer_idx, (layer, past_key_value) in enumerate(zip(self.layers, past_key_values)):
            hidden_states, present = layer(
                hidden_states,
                position_embeddings,
                past_key_value=past_key_value,
                use_cache=use_cache,
                attention_mask=attention_mask
            )
            # 当use_cache=True时，present包含当前层最新的KV对；否则为None节省存储
            presents.append(present)

        # 5. 输出归一化
        hidden_states = self.norm(hidden_states)

        # 6. 计算MoE辅助损失总和(如果使用MoE)
        aux_loss = sum(
            layer.mlp.aux_loss
            for layer in self.layers
            if isinstance(layer.mlp, MOEFeedForward)
        )  # 聚合所有MoE层的负载均衡损失，作为正则项回传

        return hidden_states, presents, aux_loss


class MiniMindForCausalLM(PreTrainedModel, GenerationMixin):
    """MiniMind 的因果语言模型实现，继承自HuggingFace的PreTrainedModel

    特性:
        1. 兼容HuggingFace的generate接口
        2. 支持增量解码
        3. 可配置的MoE专家系统
        4. 共享输入输出嵌入权重
    """
    config_class = MiniMindConfig  # 指定配置类

    def __init__(self, config: MiniMindConfig = None):
        """
        初始化语言模型
        Args:
            config: MiniMind配置参数，未提供时使用默认配置
        """
        self.config = config or MiniMindConfig()
        super().__init__(self.config)

        # 核心模型
        self.model = MiniMindModel(self.config)  # 主干Transformer，负责堆叠注意力与FFN

        # 语言模型头(与输入嵌入共享权重)
        self.lm_head = nn.Linear(self.config.hidden_size, self.config.vocab_size, bias=False)
        self.model.embed_tokens.weight = self.lm_head.weight  # 权重共享，等价于典型的权重绑定(weight tying)

        # 输出容器
        self.OUT = CausalLMOutputWithPast()  # 复用Transformers标准输出结构，便于下游调用

    def forward(self,
                input_ids: Optional[torch.Tensor] = None,
                attention_mask: Optional[torch.Tensor] = None,
                past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
                use_cache: bool = False,
                logits_to_keep: Union[int, torch.Tensor] = 0,
                **args):
        """前向传播
        Args:
            input_ids: 输入token IDs [batch_size, seq_len]
            attention_mask: 注意力掩码 [batch_size, seq_len]
            past_key_values: 缓存的KV值列表
            use_cache: 是否缓存当前KV值
            logits_to_keep: 保留的logits数量(用于高效解码)

        Returns:
            CausalLMOutputWithPast: 包含以下字段的输出对象:
                - last_hidden_state: 最后一层的隐藏状态
                - logits: 语言模型预测分数
                - past_key_values: KV缓存
                - aux_loss: MoE辅助损失
        """
        # 1. 通过模型获取隐藏状态
        # 调用底层Transformer主体，获取隐状态/缓存以及MoE辅助损失
        h, past_kvs, aux_loss = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
            **args
        )

        # 2. 计算logits(可选择只计算最后几个token的logits以节省计算)
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep  # logits_to_keep=0时等价于保留全部
        logits = self.lm_head(h[:, slice_indices, :])

        # 3. 组装输出
        self.OUT.__setitem__('last_hidden_state', h)  # 与Transformers接口保持一致，便于下游复用
        self.OUT.__setitem__('logits', logits)  # 语言模型得分，用于计算loss或采样
        self.OUT.__setitem__('aux_loss', aux_loss)  # 记录MoE负载均衡损失，外部训练循环可直接加权
        self.OUT.__setitem__('past_key_values', past_kvs)  # 缓存增量KV，推理/生成阶段复用

        return self.OUT

# 导入必要的库和模块
import os  # 操作系统接口
import sys  # 系统相关参数和函数

# 设置包名和路径
__package__ = "trainer"  # 设置当前包名
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))  # 添加项目根目录到Python路径

import argparse  # 用于解析命令行参数
import time  # 时间相关函数
import math  # 数学函数
import warnings  # 警告控制
import torch  # PyTorch深度学习框架
import torch.nn.functional as F  # PyTorch函数式接口
import torch.distributed as dist  # 分布式训练支持
from contextlib import nullcontext  # 上下文管理器
from torch import optim  # 优化器
from torch.nn.parallel import DistributedDataParallel  # 分布式数据并行
from torch.utils.data import DataLoader, DistributedSampler  # 数据加载器
from transformers import AutoTokenizer, AutoModelForCausalLM  # HuggingFace Transformers库
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM  # 自定义模型类
from dataset.lm_dataset import DPODataset  # DPO数据集类

warnings.filterwarnings('ignore')  # 忽略警告信息


def Logger(content):
    """分布式训练日志记录函数

    在分布式训练中，只在主进程打印日志

    Args:
        content: 要打印的日志内容
    """
    if not ddp or dist.get_rank() == 0:
        print(content)  # 仅主进程打印日志，避免DDP多卡刷屏


def get_lr(current_step, total_steps, lr):
    """余弦退火学习率调度器

    学习率从初始值缓慢下降，遵循余弦曲线

    Args:
        current_step: 当前训练步数
        total_steps: 总训练步数
        lr: 初始学习率

    Returns:
        当前步数的学习率
    """
    return lr / 10 + 0.5 * lr * (1 + math.cos(math.pi * current_step / total_steps))  # 余弦退火到lr/10的底线


def logits_to_probs(logits, labels):
    """将logits转换为对应标签的概率

    Args:
        logits: 模型输出的logits [batch_size, seq_len, vocab_size]
        labels: 目标标签 [batch_size, seq_len]

    Returns:
        对应标签的概率 [batch_size, seq_len]

    功能:
        1. 对logits应用log_softmax
        2. 提取对应标签位置的概率值
    """
    log_probs = F.log_softmax(logits, dim=2)  # 对词表维做softmax，得到log概率
    probs = torch.gather(log_probs, dim=2, index=labels.unsqueeze(2)).squeeze(-1)  # 只取目标token的位置
    return probs


def dpo_loss(ref_probs, probs, mask, beta):
    """计算DPO (Direct Preference Optimization) 损失

    DPO是一种直接优化人类偏好的方法，通过比较chosen和rejected响应的概率来训练模型

    Args:
        ref_probs: 参考模型的对数概率 [batch_size, seq_len]
        probs: 当前模型的对数概率 [batch_size, seq_len]
        mask: 损失掩码 [batch_size, seq_len]
        beta: 温度参数，控制偏好强度

    Returns:
        DPO损失值

    参考:
        https://github.com/jingyaogong/minimind/issues/298

    功能:
        1. 计算序列级别的平均概率
        2. 分离chosen和rejected数据
        3. 计算概率比率和DPO损失
    """
    # 计算序列长度用于归一化
    seq_lengths = mask.sum(dim=1, keepdim=True)  # [batch_size, 1]
    # 计算序列级别的平均概率
    ref_probs = (ref_probs * mask).sum(dim=1) / seq_lengths.squeeze()  # 仅统计有效token的平均log概率
    probs = (probs * mask).sum(dim=1) / seq_lengths.squeeze()

    # 将chosen和rejected数据分开(假设batch中前半部分是chosen，后半部分是rejected)
    batch_size = ref_probs.shape[0]
    chosen_ref_probs = ref_probs[:batch_size // 2]  # 参考模型的chosen概率
    reject_ref_probs = ref_probs[batch_size // 2:]  # 参考模型的rejected概率
    chosen_probs = probs[:batch_size // 2]  # 当前模型的chosen概率
    reject_probs = probs[batch_size // 2:]  # 当前模型的rejected概率

    # 计算概率比率
    pi_logratios = chosen_probs - reject_probs  # 当前模型的偏好log比
    ref_logratios = chosen_ref_probs - reject_ref_probs  # 参考模型的偏好log比
    logits = pi_logratios - ref_logratios  # 偏好差异

    # 计算DPO损失
    loss = -F.logsigmoid(beta * logits)  # 使用log-sigmoid函数
    return loss.mean()  # 返回平均损失


def train_epoch(epoch, wandb):
    """训练单个epoch

    Args:
        epoch: 当前epoch序号
        wandb: wandb日志对象，如果为None则不记录

    注意:
        1. 使用DPO损失进行偏好优化训练
        2. 需要参考模型计算基线概率
        3. 支持梯度累积减少显存占用
        4. 自动保存模型检查点
    """
    start_time = time.time()  # 记录开始时间
    for step, batch in enumerate(train_loader):
        # 1. 数据移动到设备
        x_chosen = batch['x_chosen'].to(args.device)  # chosen样本的输入
        x_rejected = batch['x_rejected'].to(args.device)  # rejected样本的输入
        y_chosen = batch['y_chosen'].to(args.device)  # chosen样本的目标
        y_rejected = batch['y_rejected'].to(args.device)  # rejected样本的目标
        mask_chosen = batch['mask_chosen'].to(args.device)  # chosen样本的掩码
        mask_rejected = batch['mask_rejected'].to(args.device)  # rejected样本的掩码

        # 2. 合并chosen和rejected数据
        x = torch.cat([x_chosen, x_rejected], dim=0)  # 合并输入
        y = torch.cat([y_chosen, y_rejected], dim=0)  # 合并目标
        mask = torch.cat([mask_chosen, mask_rejected], dim=0)  # 合并掩码

        # 3. 更新学习率
        lr = get_lr(epoch * iter_per_epoch + step, args.epochs * iter_per_epoch, args.learning_rate)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        # 4. 前向传播和损失计算
        with ctx:  # 自动混合精度上下文
            # 4.1 计算参考模型的输出(不计算梯度)
            with torch.no_grad():
                ref_outputs = ref_model(x)  # 参考模型前向传播
                ref_logits = ref_outputs.logits  # 获取参考模型的logits
            ref_probs = logits_to_probs(ref_logits, y)  # 转换为概率
            ref_probs = ref_probs * mask  # 屏蔽掉padding位置，避免干扰偏好比对

            # 4.2 计算当前模型的输出
            outputs = model(x)  # 当前模型前向传播
            logits = outputs.logits  # 获取当前模型的logits
            probs = logits_to_probs(logits, y)  # 转换为概率
            probs = probs * mask  # 仅统计有效token的概率

            # 4.3 计算DPO损失
            loss = dpo_loss(ref_probs, probs, mask, beta=0.1)  # DPO损失，beta调节偏好力度
            loss = loss / args.accumulation_steps  # 梯度累积

        # 5. 反向传播
        scaler.scale(loss).backward()  # AMP场景下保持梯度数值稳定

        # 6. 梯度累积步骤
        if (step + 1) % args.accumulation_steps == 0:
            scaler.unscale_(optimizer)  # 先撤销缩放，保证裁剪阈值生效
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)  # 梯度裁剪

            scaler.step(optimizer)  # 优化器步骤
            scaler.update()  # 更新缩放器
            optimizer.zero_grad(set_to_none=True)  # 清零梯度

        # 7. 日志记录
        if step % args.log_interval == 0:
            spend_time = time.time() - start_time  # 计算已用时间
            Logger(
                'Epoch:[{}/{}]({}/{}) loss:{:.3f} lr:{:.12f} epoch_Time:{}min:'.format(
                    epoch + 1,  # 当前epoch
                    args.epochs,  # 总epoch数
                    step,  # 当前步数
                    iter_per_epoch,  # 每epoch步数
                    loss.item() * args.accumulation_steps,  # 还原真实loss值
                    optimizer.param_groups[-1]['lr'],  # 当前学习率
                    spend_time / (step + 1) * iter_per_epoch // 60 - spend_time // 60))  # 预计剩余时间

            # 记录到wandb
            if (wandb is not None) and (not ddp or dist.get_rank() == 0):
                wandb.log({"loss": loss * args.accumulation_steps,  # 损失值
                           "lr": optimizer.param_groups[-1]['lr'],  # 学习率
                           "epoch_Time": spend_time / (step + 1) * iter_per_epoch // 60 - spend_time // 60})  # 预计时间

        # 8. 模型保存
        if (step + 1) % args.save_interval == 0 and (not ddp or dist.get_rank() == 0):
            model.eval()  # 设置为评估模式
            moe_path = '_moe' if lm_config.use_moe else ''  # MoE路径后缀
            ckp = f'{args.save_dir}/rlhf_{lm_config.hidden_size}{moe_path}.pth'  # 检查点路径

            # 处理分布式训练模型状态
            if isinstance(model, torch.nn.parallel.DistributedDataParallel):
                state_dict = model.module.state_dict()  # 分布式模型状态
            else:
                state_dict = model.state_dict()  # 普通模型状态

            state_dict = {k: v.half() for k, v in state_dict.items()}  # 转换为半精度保存，减小文件体积
            torch.save(state_dict, ckp)  # 保存模型
            model.train()  # 恢复训练模式


def init_model(lm_config):
    """初始化模型和tokenizer

    Args:
        lm_config: MiniMind配置对象

    Returns:
        model: 当前训练模型
        ref_model: 参考模型(用于DPO损失计算)
        tokenizer: 加载的tokenizer

    注意:
        1. 从full_sft检查点加载模型权重
        2. 创建参考模型副本用于DPO损失计算
        3. 参考模型设置为评估模式且不计算梯度
    """
    tokenizer = AutoTokenizer.from_pretrained('../model/')  # 复用SFT阶段的词表
    model = MiniMindForCausalLM(lm_config)  # 初始化当前模型

    # 构建检查点路径
    moe_path = '_moe' if lm_config.use_moe else ''  # MoE路径后缀
    ckp = f'{args.save_dir}/full_sft_{lm_config.hidden_size}{moe_path}.pth'  # 检查点路径
    state_dict = torch.load(ckp, map_location=args.device)  # 加载权重
    model.load_state_dict(state_dict, strict=False)  # 非严格加载权重，兼容不同形状

    # 初始化参考模型(用于DPO损失计算)
    ref_model = MiniMindForCausalLM(lm_config)  # 创建参考模型
    ref_model.load_state_dict(state_dict, strict=False)  # 加载相同权重
    ref_model.eval()  # 设置为评估模式
    ref_model.requires_grad_(False)  # 不计算梯度

    # 打印可训练参数量
    Logger(f'LLM总参数量：{sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.3f} 百万')

    # 移动到指定设备
    model = model.to(args.device)
    ref_model = ref_model.to(args.device)

    return model, ref_model, tokenizer


def init_distributed_mode():
    """初始化分布式训练环境

    设置NCCL后端，获取rank信息，并配置CUDA设备
    """
    if not ddp: return  # 非分布式训练直接返回

    global ddp_local_rank, DEVICE

    dist.init_process_group(backend="nccl")  # 初始化NCCL后端
    ddp_rank = int(os.environ["RANK"])  # 全局rank
    ddp_local_rank = int(os.environ["LOCAL_RANK"])  # 本地rank
    ddp_world_size = int(os.environ["WORLD_SIZE"])  # 总进程数
    DEVICE = f"cuda:{ddp_local_rank}"  # 设置设备
    torch.cuda.set_device(DEVICE)  # 设置当前设备


if __name__ == "__main__":
    # 解析命令行参数
    parser = argparse.ArgumentParser(description="MiniMind RLHF")
    parser.add_argument("--out_dir", type=str, default="../out", help="输出目录")
    parser.add_argument("--epochs", type=int, default=2, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=4, help="批次大小")
    # SFT阶段学习率为「5e-6」->「5e-7」长度512，建议离线正负样本「概率」偏好对齐阶段lr <=「1e-8」长度3000，否则很容易遗忘训坏
    parser.add_argument("--learning_rate", type=float, default=1e-8, help="学习率")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu", help="运行设备")
    parser.add_argument("--dtype", type=str, default="bfloat16", help="数据类型")
    parser.add_argument("--use_wandb", action="store_true", help="是否使用wandb记录")
    parser.add_argument("--wandb_project", type=str, default="MiniMind-RLHF-SFT", help="wandb项目名")
    parser.add_argument("--num_workers", type=int, default=1, help="数据加载器工作进程数")
    parser.add_argument("--ddp", action="store_true", help="是否使用分布式训练")
    parser.add_argument("--accumulation_steps", type=int, default=1, help="梯度累积步数")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="梯度裁剪阈值")
    parser.add_argument("--warmup_iters", type=int, default=0, help="预热步数")
    parser.add_argument("--log_interval", type=int, default=100, help="日志记录间隔")
    parser.add_argument("--save_interval", type=int, default=100, help="模型保存间隔")
    parser.add_argument('--local_rank', type=int, default=-1, help="本地rank")
    parser.add_argument('--hidden_size', default=512, type=int, help="隐藏层大小")
    parser.add_argument('--num_hidden_layers', default=8, type=int, help="隐藏层数量")
    parser.add_argument('--max_seq_len', default=1024, type=int, help="最大序列长度")
    parser.add_argument('--use_moe', default=False, type=bool, help="是否使用MoE")
    parser.add_argument("--data_path", type=str, default="../dataset/dpo.jsonl", help="DPO数据路径")

    args = parser.parse_args()

    # 初始化模型配置
    lm_config = MiniMindConfig(hidden_size=args.hidden_size, num_hidden_layers=args.num_hidden_layers, use_moe=args.use_moe)
    args.save_dir = os.path.join(args.out_dir)  # 设置保存目录
    os.makedirs(args.save_dir, exist_ok=True)  # 创建保存目录
    os.makedirs(args.out_dir, exist_ok=True)  # 创建输出目录
    tokens_per_iter = args.batch_size * args.max_seq_len  # 每次迭代的token数
    device_type = "cuda" if "cuda" in args.device else "cpu"  # 设备类型

    # 设置wandb运行名称
    args.wandb_run_name = f"MiniMind-Full-DPO-Epoch-{args.epochs}-BatchSize-{args.batch_size}-LearningRate-{args.learning_rate}"

    # 设置自动混合精度上下文
    ctx = nullcontext() if device_type == "cpu" else torch.cuda.amp.autocast()
    ddp = int(os.environ.get("RANK", -1)) != -1  # 检查是否为分布式训练
    ddp_local_rank, DEVICE = 0, "cuda:0"  # 初始化分布式训练变量
    base_seed = 1337  # 基础随机种子
    torch.manual_seed(base_seed)  # 设置PyTorch随机种子
    torch.cuda.manual_seed(base_seed)  # 设置CUDA随机种子

    # 分布式训练初始化
    if ddp:
        init_distributed_mode()  # 初始化分布式环境
        args.device = torch.device(DEVICE)  # 设置设备
        rank = dist.get_rank()  # 获取rank
        torch.manual_seed(base_seed + rank)  # 为每个进程设置不同随机种子
        torch.cuda.manual_seed(base_seed + rank)  # 设置CUDA随机种子

    # 初始化wandb
    if args.use_wandb and (not ddp or ddp_local_rank == 0):
        import wandb
        wandb.init(project=args.wandb_project, name=args.wandb_run_name)  # 初始化wandb
    else:
        wandb = None

    # 初始化模型和tokenizer
    model, ref_model, tokenizer = init_model(lm_config)

    # 创建数据集和数据加载器
    train_ds = DPODataset(args.data_path, tokenizer, max_length=args.max_seq_len)  # 从正负对话对构建偏好样本
    train_sampler = DistributedSampler(train_ds) if ddp else None  # 分布式采样器
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        pin_memory=True,  # 固定内存
        drop_last=False,  # 不丢弃最后一批
        shuffle=False,  # 不随机打乱
        num_workers=args.num_workers,  # 工作进程数
        sampler=train_sampler  # 采样器
    )

    # 初始化优化器和缩放器
    scaler = torch.cuda.amp.GradScaler(enabled=(args.dtype in ['float16', 'bfloat16']))  # 梯度缩放器
    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate)  # AdamW优化器

    # 分布式训练包装
    if ddp:
        model._ddp_params_and_buffers_to_ignore = {"pos_cis"}  # 忽略位置编码参数
        model = DistributedDataParallel(model, device_ids=[ddp_local_rank])  # 分布式数据并行

    # 开始训练
    iter_per_epoch = len(train_loader)  # 每epoch的迭代次数
    for epoch in range(args.epochs):
        train_epoch(epoch, wandb)  # 训练一个epoch

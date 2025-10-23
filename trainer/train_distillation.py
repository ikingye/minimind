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
from dataset.lm_dataset import SFTDataset  # SFT数据集类

warnings.filterwarnings('ignore')  # 忽略警告信息


def Logger(content):
    """分布式训练日志记录函数

    在分布式训练中，只在主进程打印日志

    Args:
        content: 要打印的日志内容
    """
    if not ddp or dist.get_rank() == 0:
        print(content)  # 仅主进程打印日志，避免DDP多卡重复输出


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
    return lr / 10 + 0.5 * lr * (1 + math.cos(math.pi * current_step / total_steps))  # 余弦退火到lr/10的下限


def distillation_loss_fn(student_logits, teacher_logits, temperature=1.0, reduction='batchmean'):
    """计算知识蒸馏损失

    使用KL散度计算学生模型和教师模型输出分布之间的差异

    Args:
        student_logits: 学生模型的logits输出
        teacher_logits: 教师模型的logits输出
        temperature: 温度参数，用于软化概率分布
        reduction: 损失缩减方式

    Returns:
        蒸馏损失值

    功能:
        1. 对教师模型输出应用softmax得到软标签
        2. 对学生模型输出应用log_softmax
        3. 计算KL散度作为蒸馏损失
        4. 使用温度平方进行缩放
    """
    # 计算教师模型的软标签(不计算梯度)
    with torch.no_grad():
        teacher_probs = F.softmax(teacher_logits / temperature, dim=-1).detach()  # 教师模型概率分布

    # 计算学生模型的log概率
    student_log_probs = F.log_softmax(student_logits / temperature, dim=-1)  # 学生log概率，Soft目标保持同温度

    # 计算KL散度
    kl = F.kl_div(
        student_log_probs,  # 学生模型log概率
        teacher_probs,      # 教师模型概率分布
        reduction=reduction  # 缩减方式
    )
    return (temperature ** 2) * kl  # 温度平方缩放


def train_epoch(epoch, wandb, alpha=0.0, temperature=1.0):
    """训练单个epoch

    Args:
        epoch: 当前epoch序号
        wandb: wandb日志对象，如果为None则不记录
        alpha: 交叉熵损失权重，控制CE损失和蒸馏损失的平衡
        temperature: 蒸馏温度参数，用于软化概率分布

    注意:
        1. 使用知识蒸馏训练学生模型
        2. 教师模型设置为评估模式且不计算梯度
        3. 支持梯度累积减少显存占用
        4. 自动保存模型检查点
    """
    start_time = time.time()  # 记录开始时间

    # 设置教师模型为评估模式
    if teacher_model is not None:
        teacher_model.eval()  # 教师固定推理
        teacher_model.requires_grad_(False)  # 屏蔽梯度节省显存

    for step, (X, Y, loss_mask) in enumerate(train_loader):
        # 1. 数据移动到设备
        X = X.to(args.device)  # 输入数据
        Y = Y.to(args.device)  # 目标数据
        loss_mask = loss_mask.to(args.device)  # 损失掩码

        # 2. 更新学习率
        lr = get_lr(epoch * iter_per_epoch + step,
                    args.epochs * iter_per_epoch,
                    args.learning_rate)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        # 3. 前向传播（学生模型）
        with ctx:  # 自动混合精度上下文
            res = model(X)  # 学生模型前向传播
            student_logits = res.logits  # 学生模型logits

        # 4. 教师模型前向传播（只在eval & no_grad）
        if teacher_model is not None:
            with torch.no_grad():  # 不计算梯度
                teacher_logits = teacher_model(X).logits  # 教师模型logits
                vocab_size_student = student_logits.size(-1)  # 学生模型词表大小
                teacher_logits = teacher_logits[..., :vocab_size_student]  # 截断到学生词表，避免维度不齐

        # ========== 计算损失 ==========
        # 1) Ground-Truth CE Loss（可选）
        loss_mask_flat = loss_mask.view(-1)  # 展平掩码
        ce_loss = F.cross_entropy(
            student_logits.view(-1, student_logits.size(-1)),  # 学生模型输出
            Y.view(-1),  # 目标标签
            ignore_index=0,  # 忽略填充token
            reduction='none'  # 不缩减
        )
        ce_loss = torch.sum(ce_loss * loss_mask_flat) / loss_mask_flat.sum()  # 仅在有效token上归一化
        if lm_config_student.use_moe:
            ce_loss += res.aux_loss  # 添加MoE辅助损失

        # 2) Distillation Loss（可选）
        if teacher_model is not None:
            # 只在有效token位置做蒸馏
            distill_loss = distillation_loss_fn(
                student_logits.view(-1, student_logits.size(-1))[loss_mask_flat == 1],  # 学生模型有效位置
                teacher_logits.view(-1, teacher_logits.size(-1))[loss_mask_flat == 1],  # 教师模型有效位置
                temperature=temperature  # 蒸馏温度
            )  # 蒸馏仅关注有文本的token，减少噪声
        else:
            distill_loss = torch.tensor(0.0, device=args.device)  # 无教师模型时蒸馏损失为0

        # 3) 总损失 = alpha * CE + (1-alpha) * Distill
        loss = (alpha * ce_loss + (1 - alpha) * distill_loss) / args.accumulation_steps  # α平衡硬标签与软标签

        # 5. 反向传播
        scaler.scale(loss).backward()  # AMP下保证梯度精度

        # 6. 梯度累积步骤
        if (step + 1) % args.accumulation_steps == 0:
            scaler.unscale_(optimizer)  # 先撤销缩放，保证裁剪阈值按真实梯度计算
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)  # 梯度裁剪
            scaler.step(optimizer)  # 优化器步骤
            scaler.update()  # 更新缩放器
            optimizer.zero_grad(set_to_none=True)  # 清零梯度

        # 7. 日志记录
        if step % args.log_interval == 0:
            spend_time = time.time() - start_time  # 计算已用时间
            Logger(
                'Epoch:[{}/{}]({}/{}) loss:{:.4f} lr:{:.12f} epoch_Time:{}min:'.format(
                    epoch,  # 当前epoch
                    args.epochs - 1,  # 总epoch数-1
                    step,  # 当前步数
                    iter_per_epoch,  # 每epoch步数
                    loss.item(),  # 当前损失
                    optimizer.param_groups[-1]['lr'],  # 当前学习率
                    spend_time / (step + 1) * iter_per_epoch // 60 - spend_time // 60  # 预计剩余时间
                )
            )

            # 记录到wandb
            if (wandb is not None) and (not ddp or dist.get_rank() == 0):
                wandb.log({
                    "loss": loss.item(),  # 总损失
                    "ce_loss": ce_loss.item(),  # 交叉熵损失
                    "distill_loss": distill_loss.item() if teacher_model is not None else 0.0,  # 蒸馏损失
                    "lr": optimizer.param_groups[-1]['lr'],  # 学习率
                    "last-time": spend_time / (step + 1) * iter_per_epoch // 60 - spend_time // 60  # 预计时间
                })

        # 8. 模型保存
        if (step + 1) % args.save_interval == 0 and (not ddp or dist.get_rank() == 0):
            model.eval()  # 设置为评估模式
            moe_path = '_moe' if lm_config_student.use_moe else ''  # MoE路径后缀
            ckp = f'{args.save_dir}/full_dist_{lm_config_student.hidden_size}{moe_path}.pth'  # 按学生配置命名蒸馏权重

            # 处理分布式训练模型状态
            if isinstance(model, torch.nn.parallel.DistributedDataParallel):
                state_dict = model.module.state_dict()  # 分布式模型状态
            else:
                state_dict = model.state_dict()  # 普通模型状态

            state_dict = {k: v.half() for k, v in state_dict.items()}  # 转换为半精度保存，减小占用
            torch.save(state_dict, ckp)  # 保存模型
            model.train()  # 恢复训练模式


def init_student_model(lm_config):
    """初始化学生模型和tokenizer

    Args:
        lm_config: 学生模型配置对象

    Returns:
        model: 学生模型
        tokenizer: 加载的tokenizer

    注意:
        1. 从full_sft检查点加载模型权重
        2. 学生模型通常比教师模型小
    """
    tokenizer = AutoTokenizer.from_pretrained('../model/')  # 与SFT一致的词表
    model = MiniMindForCausalLM(lm_config)  # 初始化学生模型

    # 构建检查点路径
    moe_path = '_moe' if lm_config.use_moe else ''  # MoE路径后缀
    ckp = f'{args.save_dir}/full_sft_{lm_config.hidden_size}{moe_path}.pth'  # 检查点路径
    state_dict = torch.load(ckp, map_location=args.device)  # 加载权重
    model.load_state_dict(state_dict, strict=False)  # 非严格加载权重，兼容结构差异

    # 打印可训练参数量
    Logger(f'学生模型(LLM)总参数量：{sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.3f} 百万')
    model = model.to(args.device)  # 移动到设备

    return model, tokenizer


def init_teacher_model(lm_config):
    """初始化教师模型

    Args:
        lm_config: 教师模型配置对象

    Returns:
        model: 教师模型

    注意:
        1. 从full_sft检查点加载模型权重
        2. 教师模型通常比学生模型大
        3. 教师模型用于提供软标签
    """
    model = MiniMindForCausalLM(lm_config)  # 初始化教师模型

    # 构建检查点路径
    moe_path = '_moe' if lm_config.use_moe else ''  # MoE路径后缀
    ckp = f'{args.save_dir}/full_sft_{lm_config.hidden_size}{moe_path}.pth'  # 检查点路径
    state_dict = torch.load(ckp, map_location=args.device)  # 加载权重
    model.load_state_dict(state_dict, strict=False)  # 非严格加载权重，兼容不同隐藏维度

    # 打印可训练参数量
    Logger(f'教师模型(LLM)总参数量：{sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.3f} 百万')
    model = model.to(args.device)  # 移动到设备
    return model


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
    parser = argparse.ArgumentParser(description="MiniMind Knowledge Distillation")
    parser.add_argument("--out_dir", type=str, default="../out", help="输出目录")
    parser.add_argument("--epochs", type=int, default=6, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=32, help="批次大小")
    parser.add_argument("--learning_rate", type=float, default=5e-6, help="学习率")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu", help="运行设备")
    parser.add_argument("--dtype", type=str, default="bfloat16", help="数据类型")
    parser.add_argument("--use_wandb", action="store_true", help="是否使用wandb记录")
    parser.add_argument("--wandb_project", type=str, default="MiniMind-Knowledge-Distillation", help="wandb项目名")
    parser.add_argument("--num_workers", type=int, default=1, help="数据加载器工作进程数")
    parser.add_argument("--ddp", action="store_true", help="是否使用分布式训练")
    parser.add_argument("--accumulation_steps", type=int, default=1, help="梯度累积步数")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="梯度裁剪阈值")
    parser.add_argument("--warmup_iters", type=int, default=0, help="预热步数")
    parser.add_argument("--log_interval", type=int, default=100, help="日志记录间隔")
    parser.add_argument("--save_interval", type=int, default=100, help="模型保存间隔")
    parser.add_argument("--max_seq_len", type=int, default=512, help="最大序列长度")
    parser.add_argument('--local_rank', type=int, default=-1, help="本地rank")
    parser.add_argument("--data_path", type=str, default="../dataset/sft_xxx.jsonl", help="训练数据路径")

    args = parser.parse_args()

    # 定义学生模型和教师模型配置
    lm_config_student = MiniMindConfig(hidden_size=512, num_hidden_layers=8)  # 学生模型配置(较小)
    lm_config_teacher = MiniMindConfig(hidden_size=768, num_hidden_layers=16)  # 教师模型配置(较大)

    # 设置保存目录
    args.save_dir = os.path.join(args.out_dir)  # 设置保存目录
    os.makedirs(args.save_dir, exist_ok=True)  # 创建保存目录
    os.makedirs(args.out_dir, exist_ok=True)  # 创建输出目录
    tokens_per_iter = args.batch_size * args.max_seq_len  # 每次迭代的token数
    device_type = "cuda" if "cuda" in args.device else "cpu"  # 设备类型

    # 设置wandb运行名称
    args.wandb_run_name = f"MiniMind-Dist-SFT-Epoch-{args.epochs}-BatchSize-{args.batch_size}-LearningRate-{args.learning_rate}"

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

    # 初始化学生模型和教师模型
    model, tokenizer = init_student_model(lm_config_student)  # 初始化学生模型
    teacher_model = init_teacher_model(lm_config_teacher)  # 初始化教师模型

    # 创建数据集和数据加载器
    train_ds = SFTDataset(args.data_path, tokenizer, max_length=args.max_seq_len)  # 创建SFT数据集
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
        train_epoch(epoch, wandb, alpha=0.5, temperature=3.0)  # 训练一个epoch，alpha=0.5平衡CE和蒸馏损失，temperature=3.0软化分布

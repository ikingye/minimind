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
import torch.distributed as dist  # 分布式训练支持
from contextlib import nullcontext  # 上下文管理器
from torch import optim, nn  # 优化器和神经网络模块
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
        print(content)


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
    return lr / 10 + 0.5 * lr * (1 + math.cos(math.pi * current_step / total_steps))


def train_epoch(epoch, wandb):
    """训练单个epoch

    Args:
        epoch: 当前epoch序号
        wandb: wandb日志对象，如果为None则不记录

    注意:
        1. 专门用于训练推理模型，增强思考标签的学习
        2. 对思考标签位置增加额外的损失权重
        3. 支持梯度累积减少显存占用
        4. 自动保存模型检查点
    """
    # 定义思考标签的token ID
    start_of_think_ids = tokenizer('<think>').input_ids  # 思考开始标签
    end_of_think_ids = tokenizer('</think>').input_ids  # 思考结束标签
    start_of_answer_ids = tokenizer('<answer>').input_ids  # 回答开始标签
    end_of_answer_ids = tokenizer('</answer>').input_ids  # 回答结束标签

    loss_fct = nn.CrossEntropyLoss(reduction='none')  # 使用masked loss
    start_time = time.time()  # 记录开始时间

    for step, (X, Y, loss_mask) in enumerate(train_loader):
        # 1. 数据移动到设备
        X = X.to(args.device)  # 输入数据
        Y = Y.to(args.device)  # 目标数据
        loss_mask = loss_mask.to(args.device)  # 损失掩码

        # 2. 更新学习率
        lr = get_lr(epoch * iter_per_epoch + step, args.epochs * iter_per_epoch, args.learning_rate)  # 余弦退火调度
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        # 3. 前向传播和损失计算
        with ctx:  # 自动混合精度上下文
            res = model(X)  # 模型前向传播
            loss = loss_fct(
                res.logits.view(-1, res.logits.size(-1)),  # 模型输出
                Y.view(-1)  # 目标标签
            ).view(Y.size())  # 重塑为原始形状

            # 4. 识别特殊标签位置
            sp_ids = torch.isin(Y.view(-1),  # 展平目标标签
                                torch.tensor(start_of_think_ids + end_of_think_ids
                                             + start_of_answer_ids + end_of_answer_ids
                                             ).to(args.device))  # 特殊标签ID列表

            # 5. 在特殊标签位置增加额外的损失权重
            loss_mask = loss_mask.view(-1)  # 展平掩码
            loss_mask_sum = loss_mask.sum()  # 记录原始掩码的有效token个数
            loss_mask[sp_ids] = 10  # 对特殊标签位置设置10倍权重
            loss_mask = loss_mask.view(Y.size())  # 重塑为原始形状

            # 6. 计算加权损失
            loss = (loss * loss_mask).sum() / loss_mask_sum  # 用原始token数归一化，保持损失量级稳定
            loss += res.aux_loss  # 添加MoE辅助损失(如果有)
            loss = loss / args.accumulation_steps  # 梯度累积

        # 7. 反向传播
        scaler.scale(loss).backward()  # 缩放损失并反向传播

        # 8. 梯度累积步骤
        if (step + 1) % args.accumulation_steps == 0:
            scaler.unscale_(optimizer)  # 取消梯度缩放
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)  # 梯度裁剪

            scaler.step(optimizer)  # 优化器步骤
            scaler.update()  # 更新缩放器
            optimizer.zero_grad(set_to_none=True)  # 清零梯度

        # 9. 日志记录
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

        # 10. 模型保存
        if (step + 1) % args.save_interval == 0 and (not ddp or dist.get_rank() == 0):
            model.eval()  # 设置为评估模式
            moe_path = '_moe' if lm_config.use_moe else ''  # MoE路径后缀
            ckp = f'{args.save_dir}/reason_{lm_config.hidden_size}{moe_path}.pth'  # 检查点路径

            # 处理分布式训练模型状态
            if isinstance(model, torch.nn.parallel.DistributedDataParallel):
                state_dict = model.module.state_dict()  # 分布式模型状态
            else:
                state_dict = model.state_dict()  # 普通模型状态

            state_dict = {k: v.half() for k, v in state_dict.items()}  # 转换为半精度保存，降低存储成本
            torch.save(state_dict, ckp)  # 保存模型
            model.train()  # 恢复训练模式


def init_model(lm_config):
    """初始化模型和tokenizer

    Args:
        lm_config: MiniMind配置对象

    Returns:
        model: 加载RLHF权重的模型
        tokenizer: 加载的tokenizer

    注意:
        1. 从RLHF检查点加载模型权重
        2. 不严格加载权重(允许部分不匹配)
    """
    tokenizer = AutoTokenizer.from_pretrained('../model')  # 加载tokenizer
    model = MiniMindForCausalLM(lm_config)  # 初始化模型

    # 构建检查点路径
    moe_path = '_moe' if lm_config.use_moe else ''  # MoE路径后缀
    ckp = f'{args.save_dir}/rlhf_{lm_config.hidden_size}{moe_path}.pth'  # 检查点路径
    state_dict = torch.load(ckp, map_location=args.device)  # 加载权重
    model.load_state_dict(state_dict, strict=False)  # 非严格加载权重，兼容不同RLHF配置

    # 打印可训练参数量
    Logger(f'LLM总参数量：{sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.3f} 百万')
    model = model.to(args.device)  # 移动到设备
    return model, tokenizer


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
    parser = argparse.ArgumentParser(description="MiniMind Distill Reasoning")
    parser.add_argument("--out_dir", type=str, default="../out", help="输出目录")
    parser.add_argument("--epochs", type=int, default=1, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=8, help="批次大小")
    parser.add_argument("--learning_rate", type=float, default=1e-6, help="学习率")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu", help="运行设备")
    parser.add_argument("--dtype", type=str, default="bfloat16", help="数据类型")
    parser.add_argument("--use_wandb", action="store_true", help="是否使用wandb记录")
    parser.add_argument("--wandb_project", type=str, default="MiniMind-Distill-Reasoning", help="wandb项目名")
    parser.add_argument("--num_workers", type=int, default=1, help="数据加载器工作进程数")
    parser.add_argument("--ddp", action="store_true", help="是否使用分布式训练")
    parser.add_argument("--accumulation_steps", type=int, default=1, help="梯度累积步数")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="梯度裁剪阈值")
    parser.add_argument("--warmup_iters", type=int, default=0, help="预热步数")
    parser.add_argument("--log_interval", type=int, default=1, help="日志记录间隔")
    parser.add_argument("--save_interval", type=int, default=50, help="模型保存间隔")
    parser.add_argument('--local_rank', type=int, default=-1, help="本地rank")
    parser.add_argument('--hidden_size', default=512, type=int, help="隐藏层大小")
    parser.add_argument('--num_hidden_layers', default=8, type=int, help="隐藏层数量")
    parser.add_argument('--max_seq_len', default=1024, type=int, help="最大序列长度")
    parser.add_argument('--use_moe', default=False, type=bool, help="是否使用MoE")
    parser.add_argument("--data_path", type=str, default="../dataset/r1_mix_1024.jsonl", help="推理训练数据路径")

    args = parser.parse_args()

    # 初始化模型配置
    lm_config = MiniMindConfig(hidden_size=args.hidden_size, num_hidden_layers=args.num_hidden_layers,
                         use_moe=args.use_moe)
    args.save_dir = os.path.join(args.out_dir)  # 设置保存目录
    os.makedirs(args.save_dir, exist_ok=True)  # 创建保存目录
    os.makedirs(args.out_dir, exist_ok=True)  # 创建输出目录
    tokens_per_iter = args.batch_size * args.max_seq_len  # 每次迭代的token数
    device_type = "cuda" if "cuda" in args.device else "cpu"  # 设备类型

    # 设置wandb运行名称
    args.wandb_run_name = f"MiniMind-Distill-Reasoning-Epoch-{args.epochs}-BatchSize-{args.batch_size}-LearningRate-{args.learning_rate}"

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
    model, tokenizer = init_model(lm_config)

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
        train_epoch(epoch, wandb)  # 训练一个epoch

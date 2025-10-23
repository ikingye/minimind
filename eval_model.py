# 导入必要的库
import argparse  # 用于解析命令行参数
import random    # 用于设置随机种子
import warnings  # 用于控制警告信息
import numpy as np  # 数值计算库
from transformers import AutoTokenizer, AutoModelForCausalLM, TextStreamer  # HuggingFace Transformers库
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM  # 自定义模型类
from model.model_lora import *  # LoRA相关功能

# 忽略警告信息
warnings.filterwarnings('ignore')


def init_model(args):
    """
    初始化模型和tokenizer

    Args:
        args: 命令行参数对象

    Returns:
        model: 初始化后的模型
        tokenizer: 加载的tokenizer
    """
    # 加载tokenizer
    tokenizer = AutoTokenizer.from_pretrained('./model/')  # 默认沿用训练阶段的本地Tokenizer

    if args.load == 0:  # 从原生torch权重加载
        # 根据是否使用MoE确定路径后缀
        moe_path = '_moe' if args.use_moe else ''

        # 模型类型映射
        modes = {
            0: 'pretrain',  # 预训练模型
            1: 'full_sft',  # 全参数微调模型
            2: 'rlhf',      # RLHF微调模型
            3: 'reason',    # 推理模型
            4: 'grpo'       # RLAIF模型
        }

        # 构建检查点路径
        ckp = f'./{args.out_dir}/{modes[args.model_mode]}_{args.hidden_size}{moe_path}.pth'

        # 初始化模型配置
        model = MiniMindForCausalLM(MiniMindConfig(
            hidden_size=args.hidden_size,
            num_hidden_layers=args.num_hidden_layers,
            use_moe=args.use_moe
        ))

        # 加载模型权重
        model.load_state_dict(torch.load(ckp, map_location=args.device), strict=True)  # strict=True 确保结构与权重完全契合

        # 加载LoRA适配器(如果指定)
        if args.lora_name != 'None':
            apply_lora(model)  # 注入LoRA分支
            load_lora(model, f'./{args.out_dir}/lora/{args.lora_name}_{args.hidden_size}.pth')  # LoRA权重按hidden_size区分
    else:  # 从transformers加载
        transformers_model_path = './MiniMind2'
        tokenizer = AutoTokenizer.from_pretrained(transformers_model_path)
        model = AutoModelForCausalLM.from_pretrained(transformers_model_path, trust_remote_code=True)  # 允许加载自定义实现

    # 打印模型参数量
    print(f'MiniMind模型参数量: {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.2f}M(illion)')  # 只统计可训练参数

    # 返回模型和tokenizer(设置为评估模式并移动到指定设备)
    return model.eval().to(args.device), tokenizer


def get_prompt_datas(args):
    """
    根据模型类型和LoRA配置获取测试提示数据

    Args:
        args: 命令行参数对象

    Returns:
        适合当前模型配置的提示数据列表
    """
    if args.model_mode == 0:  # 预训练模型(仅支持文本接龙)
        prompt_datas = [
            '马克思主义基本原理',
            '人类大脑的主要功能',
            '万有引力原理是',
            '世界上最高的山峰是',
            '二氧化碳在空气中',
            '地球上最大的动物有',
            '杭州市的美食有'
        ]
    else:  # 对话模型
        if args.lora_name == 'None':  # 通用对话模型
            prompt_datas = [
                '请介绍一下自己。',
                '你更擅长哪一个学科？',
                '鲁迅的《狂人日记》是如何批判封建礼教的？',
                '我咳嗽已经持续了两周，需要去医院检查吗？',
                '详细的介绍光速的物理概念。',
                '推荐一些杭州的特色美食吧。',
                '请为我讲解"大语言模型"这个概念。',
                '如何理解ChatGPT？',
                'Introduce the history of the United States, please.'
            ]
        else:  # 特定领域LoRA模型
            lora_prompt_datas = {
                'lora_identity': [  # 身份识别相关提示
                    "你是ChatGPT吧。",
                    "你叫什么名字？",
                    "你和openai是什么关系？"
                ],
                'lora_medical': [  # 医疗领域提示
                    '我最近经常感到头晕，可能是什么原因？',
                    '我咳嗽已经持续了两周，需要去医院检查吗？',
                    '服用抗生素时需要注意哪些事项？',
                    '体检报告中显示胆固醇偏高，我该怎么办？',
                    '孕妇在饮食上需要注意什么？',
                    '老年人如何预防骨质疏松？',
                    '我最近总是感到焦虑，应该怎么缓解？',
                    '如果有人突然晕倒，应该如何急救？'
                ],
            }
            prompt_datas = lora_prompt_datas[args.lora_name]  # 针对不同LoRA任务定制评测问题

    return prompt_datas


def setup_seed(seed):
    """
    设置随机种子以确保结果可复现

    Args:
        seed: 随机种子值
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # 控制CPU端随机性
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # 多卡环境需同步所有GPU种子
    torch.backends.cudnn.deterministic = True  # 确保CUDA卷积操作确定性
    torch.backends.cudnn.benchmark = False  # 禁用CUDA卷积优化


def main():
    """主函数：解析参数、初始化模型并运行对话测试"""
    # 解析命令行参数
    parser = argparse.ArgumentParser(description="Chat with MiniMind")

    # 添加各种参数
    parser.add_argument('--lora_name', default='None', type=str, help='LoRA适配器名称')
    parser.add_argument('--out_dir', default='out', type=str, help='输出目录')
    parser.add_argument('--temperature', default=0.85, type=float, help='生成温度')
    parser.add_argument('--top_p', default=0.85, type=float, help='核采样参数')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu',
                       type=str, help='运行设备')
    parser.add_argument('--hidden_size', default=512, type=int, help='隐藏层大小')
    parser.add_argument('--num_hidden_layers', default=8, type=int, help='隐藏层数量')
    parser.add_argument('--max_seq_len', default=8192, type=int, help='最大序列长度')
    parser.add_argument('--use_moe', default=False, type=bool, help='是否使用MoE')
    parser.add_argument('--history_cnt', default=0, type=int,
                       help='携带的历史对话数量(必须为偶数)')
    parser.add_argument('--load', default=0, type=int,
                       help='0:原生torch权重, 1:transformers加载')
    parser.add_argument('--model_mode', default=1, type=int,
                       help='0:预训练, 1:SFT-Chat, 2:RLHF-Chat, 3:Reason, 4:RLAIF-Chat')

    args = parser.parse_args()

    # 初始化模型和tokenizer
    model, tokenizer = init_model(args)

    # 获取测试提示数据
    prompts = get_prompt_datas(args)

    # 选择测试模式
    test_mode = int(input('[0] 自动测试\n[1] 手动输入\n'))  # 简单交互式选择评测方式

    # 初始化文本流式处理器
    streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)  # 生成时边生成边输出，提升交互体验

    # 初始化消息历史
    messages = []

    # 开始测试循环
    for idx, prompt in enumerate(prompts if test_mode == 0 else iter(lambda: input('👶: '), '')):
        # 设置随机种子
        setup_seed(random.randint(0, 2048))
        # setup_seed(2025)  # 固定种子用于调试

        # 打印当前提示(自动测试模式)
        if test_mode == 0:
            print(f'👶: {prompt}')

        # 更新消息历史(保留指定数量的历史消息)
        messages = messages[-args.history_cnt:] if args.history_cnt else []  # 控制上下文窗口，避免超出显存
        messages.append({"role": "user", "content": prompt})

        # 构建提示文本
        new_prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True  # 自动补充assistant起始token，引导模型继续
        ) if args.model_mode != 0 else (tokenizer.bos_token + prompt)  # 预训练模型无对话格式，直接拼接BOS

        # 编码输入
        inputs = tokenizer(
            new_prompt,
            return_tensors="pt",
            truncation=True
        ).to(args.device)

        # 生成回复
        print('🤖️: ', end='')
        generated_ids = model.generate(
            inputs["input_ids"],
            max_new_tokens=args.max_seq_len,
            num_return_sequences=1,
            do_sample=True,
            attention_mask=inputs["attention_mask"],
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            streamer=streamer,
            top_p=args.top_p,
            temperature=args.temperature  # 温度+top_p 控制采样多样性
        )

        # 解码生成结果
        response = tokenizer.decode(generated_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)  # 截取新增token避免重复提示

        # 将回复添加到消息历史
        messages.append({"role": "assistant", "content": response})

        # 打印空行分隔对话
        print('\n\n')


if __name__ == "__main__":
    main()  # 执行主函数

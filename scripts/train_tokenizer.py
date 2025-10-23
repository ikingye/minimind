# 导入必要的库
import random  # 用于设置随机种子
import json  # 用于处理JSON格式数据
from tokenizers import (  # 使用HuggingFace的tokenizers库
    decoders,  # 解码器模块
    models,    # 模型模块
    pre_tokenizers,  # 预分词器模块
    trainers,  # 训练器模块
    Tokenizer,  # Tokenizer类
)
import os  # 操作系统接口

# 设置随机种子以确保可重复性
random.seed(42)


def train_tokenizer():
    """
    训练自定义tokenizer

    功能:
        1. 从JSONL文件读取训练数据
        2. 初始化并训练BPE tokenizer
        3. 保存tokenizer及相关配置文件
    """

    def read_texts_from_jsonl(file_path):
        """
        从JSONL文件中逐行读取文本数据

        Args:
            file_path: JSONL文件路径

        Yields:
            每行文本内容
        """
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                data = json.loads(line)  # 解析JSON行
                yield data['text']  # 返回文本内容

    # 训练数据路径
    data_path = '../dataset/pretrain_hq.jsonl'

    # 初始化BPE tokenizer
    tokenizer = Tokenizer(models.BPE())  # 使用BPE算法

    # 设置预分词器为字节级别(不添加前缀空格)
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)

    # 定义特殊token
    special_tokens = [
        "<|endoftext|>",  # 文本结束标记
        "<|im_start|>",   # 对话开始标记
        "<|im_end|>"      # 对话结束标记
    ]

    # 配置BPE训练器
    trainer = trainers.BpeTrainer(
        vocab_size=6400,  # 词汇表大小
        special_tokens=special_tokens,  # 特殊token
        show_progress=True,  # 显示训练进度
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()  # 初始字母表
    )

    # 读取训练文本数据
    texts = read_texts_from_jsonl(data_path)

    # 训练tokenizer
    tokenizer.train_from_iterator(texts, trainer=trainer)  # 使用迭代器逐行喂入语料，避免一次性加载内存

    # 设置字节级别的解码器
    tokenizer.decoder = decoders.ByteLevel()  # 与预分词器保持一致，恢复原始字节流

    # 验证特殊token的ID是否正确分配
    assert tokenizer.token_to_id("<|endoftext|>") == 0  # 确保结束标记ID为0
    assert tokenizer.token_to_id("<|im_start|>") == 1  # 确保开始标记ID为1
    assert tokenizer.token_to_id("<|im_end|>") == 2    # 确保结束标记ID为2

    # 保存tokenizer到指定目录
    tokenizer_dir = "../model/"
    os.makedirs(tokenizer_dir, exist_ok=True)  # 创建目录(如果不存在)

    # 保存tokenizer主文件
    tokenizer.save(os.path.join(tokenizer_dir, "tokenizer.json"))

    # 保存tokenizer模型
    tokenizer.model.save("../model/")

    # 创建tokenizer配置文件
    config = {
        "add_bos_token": False,  # 不自动添加BOS token
        "add_eos_token": False,  # 不自动添加EOS token
        "add_prefix_space": False,  # 不添加前缀空格
        "added_tokens_decoder": {  # 特殊token解码配置
            "0": {  # 结束标记配置
                "content": "<|endoftext|>",
                "lstrip": False,  # 不删除左侧空格
                "normalized": False,  # 不标准化
                "rstrip": False,  # 不删除右侧空格
                "single_word": False,  # 不是单字token
                "special": True  # 是特殊token
            },
            "1": {  # 开始标记配置
                "content": "<|im_start|>",
                "lstrip": False,
                "normalized": False,
                "rstrip": False,
                "single_word": False,
                "special": True
            },
            "2": {  # 结束标记配置
                "content": "<|im_end|>",
                "lstrip": False,
                "normalized": False,
                "rstrip": False,
                "single_word": False,
                "special": True
            }
        },
        "additional_special_tokens": [],  # 额外特殊token(空)
        "bos_token": "<|im_start|>",  # 开始token
        "clean_up_tokenization_spaces": False,  # 不清理分词空格
        "eos_token": "<|im_end|>",  # 结束token
        "legacy": True,  # 使用旧版行为
        "model_max_length": 32768,  # 最大模型长度
        "pad_token": "<|endoftext|>",  # 填充token
        "sp_model_kwargs": {},  # 空参数
        "spaces_between_special_tokens": False,  # 特殊token间不加空格
        "tokenizer_class": "PreTrainedTokenizerFast",  # tokenizer类
        "unk_token": "<|endoftext|>",  # 未知token
        # 聊天模板配置
        "chat_template": "{% if messages[0]['role'] == 'system' %}{% set system_message = messages[0]['content'] %}{{ '<|im_start|>system\\n' + system_message + '<|im_end|>\\n' }}{% else %}{{ '<|im_start|>system\\nYou are a helpful assistant<|im_end|>\\n' }}{% endif %}{% for message in messages %}{% set content = message['content'] %}{% if message['role'] == 'user' %}{{ '<|im_start|>user\\n' + content + '<|im_end|>\\n<|im_start|>assistant\\n' }}{% elif message['role'] == 'assistant' %}{{ content + '<|im_end|>' + '\\n' }}{% endif %}{% endfor %}"
    }

    # 保存配置文件
    with open(os.path.join(tokenizer_dir, "tokenizer_config.json"), "w", encoding="utf-8") as config_file:
        json.dump(config, config_file, ensure_ascii=False, indent=4)  # 格式化保存

    print("Tokenizer training completed and saved.")


def eval_tokenizer():
    """
    评估训练好的tokenizer

    功能:
        1. 加载训练好的tokenizer
        2. 测试聊天模板功能
        3. 验证编码解码一致性
    """
    from transformers import AutoTokenizer  # 动态导入以避免循环依赖

    # 加载训练好的tokenizer
    tokenizer = AutoTokenizer.from_pretrained("../model/")

    # 测试聊天消息
    messages = [
        {"role": "system", "content": "你是一个优秀的聊天机器人，总是给我正确的回应！"},
        {"role": "user", "content": '你来自哪里？'},
        {"role": "assistant", "content": '我来自地球'}
    ]

    # 应用聊天模板(不进行分词)
    new_prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False
    )
    print("生成的提示文本:\n", new_prompt)

    # 获取实际词汇表大小
    actual_vocab_size = len(tokenizer)
    print('tokenizer实际词表长度：', actual_vocab_size)

    # 对提示文本进行编码
    model_inputs = tokenizer(new_prompt)
    print('编码后长度：', len(model_inputs['input_ids']))

    # 解码并验证一致性
    input_ids = model_inputs['input_ids']
    response = tokenizer.decode(input_ids, skip_special_tokens=False)
    print('解码后文本与原始文本是否一致：', response == new_prompt)


def main():
    """主函数"""
    train_tokenizer()  # 训练tokenizer
    eval_tokenizer()   # 评估tokenizer


if __name__ == '__main__':
    main()  # 执行主函数

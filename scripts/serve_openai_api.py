import argparse
import json
import os
import sys

__package__ = "scripts"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))  # 添加项目根目录到PATH
import time
import torch
import warnings
import uvicorn

from threading import Thread
from queue import Queue
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForCausalLM, TextStreamer
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from model.model_lora import apply_lora, load_lora

warnings.filterwarnings('ignore')  # 忽略警告信息

app = FastAPI()  # 创建FastAPI应用实例


def init_model(args):
    """初始化模型和tokenizer

    Args:
        args: 命令行参数对象

    Returns:
        model: 初始化后的模型
        tokenizer: 加载的tokenizer

    功能:
        1. 根据参数选择加载原生模型或HuggingFace格式模型
        2. 可选加载LoRA适配器
    """
    if args.load == 0:  # 从原生torch权重加载
        tokenizer = AutoTokenizer.from_pretrained('../model/')

        # 根据模型类型和配置构建检查点路径
        moe_path = '_moe' if args.use_moe else ''
        modes = {0: 'pretrain', 1: 'full_sft', 2: 'rlhf', 3: 'reason'}
        ckp = f'../{args.out_dir}/{modes[args.model_mode]}_{args.hidden_size}{moe_path}.pth'

        # 初始化模型并加载权重
        model = MiniMindForCausalLM(MiniMindConfig(
            hidden_size=args.hidden_size,
            num_hidden_layers=args.num_hidden_layers,
            max_seq_len=args.max_seq_len,
            use_moe=args.use_moe
        ))
        model.load_state_dict(torch.load(ckp, map_location=device), strict=True)

        # 加载LoRA适配器(如果指定)
        if args.lora_name != 'None':
            apply_lora(model)
            load_lora(model, f'../{args.out_dir}/{args.lora_name}_{args.hidden_size}.pth')
    else:  # 从HuggingFace格式加载
        model_path = '../MiniMind2'
        model = AutoModelForCausalLM.from_pretrained(model_path, trust_remote_code=True)
        tokenizer = AutoTokenizer.from_pretrained(model_path)

    # 打印可训练参数量
    print(f'MiniMind模型参数量: {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.2f}M(illion)')

    return model.eval().to(device), tokenizer  # 设置为评估模式并移动到设备


class ChatRequest(BaseModel):
    """OpenAI兼容的聊天请求数据结构

    属性:
        model: 模型名称
        messages: 聊天消息列表
        temperature: 温度参数，控制生成随机性
        top_p: 核心采样概率
        max_tokens: 最大生成token数
        stream: 是否流式返回
        tools: 工具列表(保留字段)
    """
    model: str
    messages: list
    temperature: float = 0.7  # 默认温度
    top_p: float = 0.92  # 默认top_p
    max_tokens: int = 8192  # 默认最大token数
    stream: bool = False  # 默认非流式
    tools: list = []  # 工具列表(保留)


class CustomStreamer(TextStreamer):
    """自定义流式输出处理器

    功能:
        1. 将生成的文本放入队列
        2. 在流结束时发送None信号
    """
    def __init__(self, tokenizer, queue):
        """
        Args:
            tokenizer: 分词器
            queue: 用于传递生成文本的队列
        """
        super().__init__(tokenizer, skip_prompt=True, skip_special_tokens=True)
        self.queue = queue
        self.tokenizer = tokenizer

    def on_finalized_text(self, text: str, stream_end: bool = False):
        """处理最终确定的文本

        Args:
            text: 生成的文本
            stream_end: 是否流结束
        """
        self.queue.put(text)  # 将文本放入队列
        if stream_end:
            self.queue.put(None)  # 流结束时发送None信号


def generate_stream_response(messages, temperature, top_p, max_tokens):
    """生成流式响应

    Args:
        messages: 聊天消息列表
        temperature: 温度参数
        top_p: 核心采样概率
        max_tokens: 最大生成token数

    Yields:
        JSON格式的流式响应块

    功能:
        1. 将消息转换为模型输入
        2. 使用独立线程生成文本
        3. 流式返回生成结果
    """
    try:
        # 1. 准备输入
        new_prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )[-max_tokens:]  # 简单截断输入上下文，防止超出推理上限
        inputs = tokenizer(new_prompt, return_tensors="pt", truncation=True).to(device)

        # 2. 初始化流式处理
        queue = Queue()  # 生产者线程写入生成文本，主线程消费
        streamer = CustomStreamer(tokenizer, queue)  # 将模型输出写入队列

        # 3. 在独立线程中生成文本
        def _generate():
            model.generate(
                inputs.input_ids,
                max_new_tokens=max_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                attention_mask=inputs.attention_mask,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                streamer=streamer
            )

        Thread(target=_generate).start()  # 异步生成，避免阻塞FastAPI主线程

        # 4. 流式返回结果
        while True:
            text = queue.get()  # 阻塞等待新文本块
            if text is None:  # 流结束信号
                yield json.dumps({
                    "choices": [{
                        "delta": {},
                        "finish_reason": "stop"
                    }]
                }, ensure_ascii=False)
                break

            # 返回生成的文本块
            yield json.dumps({
                "choices": [{"delta": {"content": text}}]
            }, ensure_ascii=False)

    except Exception as e:
        yield json.dumps({"error": str(e)})  # 错误处理


@app.post("/v1/chat/completions")
async def chat_completions(request: ChatRequest):
    """处理聊天补全请求

    Args:
        request: 聊天请求对象

    Returns:
        流式响应或完整响应

    功能:
        1. 支持流式和非流式两种响应模式
        2. 返回OpenAI兼容的响应格式
    """
    try:
        if request.stream:  # 流式响应模式
            return StreamingResponse(
                (f"data: {chunk}\n\n" for chunk in generate_stream_response(
                    messages=request.messages,
                    temperature=request.temperature,
                    top_p=request.top_p,
                    max_tokens=request.max_tokens
                )),
                media_type="text/event-stream"  # SSE格式
            )
        else:  # 非流式响应模式
            # 1. 准备输入
            new_prompt = tokenizer.apply_chat_template(
                request.messages,
                tokenize=False,
                add_generation_prompt=True
            )[-request.max_tokens:]  # 截断到最大长度
            inputs = tokenizer(new_prompt, return_tensors="pt", truncation=True).to(device)

            # 2. 生成文本
            with torch.no_grad():
                generated_ids = model.generate(
                    inputs["input_ids"],
                    max_length=inputs["input_ids"].shape[1] + request.max_tokens,
                    do_sample=True,
                    attention_mask=inputs["attention_mask"],
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    top_p=request.top_p,
                    temperature=request.temperature
                )
                # 解码生成的文本
                answer = tokenizer.decode(
                    generated_ids[0][inputs["input_ids"].shape[1]:],
                    skip_special_tokens=True
                )

            # 3. 返回OpenAI兼容的响应
            return {
                "id": f"chatcmpl-{int(time.time())}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": "minimind",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": answer},
                        "finish_reason": "stop"
                    }
                ]
            }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))  # 错误处理


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Server for MiniMind")
    parser.add_argument('--out_dir', default='out', type=str)
    parser.add_argument('--lora_name', default='None', type=str)
    parser.add_argument('--hidden_size', default=768, type=int)
    parser.add_argument('--num_hidden_layers', default=16, type=int)
    parser.add_argument('--max_seq_len', default=8192, type=int)
    parser.add_argument('--use_moe', default=False, type=bool)
    parser.add_argument('--load', default=0, type=int, help="0: 从原生torch权重，1: 利用transformers加载")
    parser.add_argument('--model_mode', default=1, type=int,
                        help="0: 预训练模型，1: SFT-Chat模型，2: RLHF-Chat模型，3: Reason模型")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model, tokenizer = init_model(parser.parse_args())
    uvicorn.run(app, host="0.0.0.0", port=8998)

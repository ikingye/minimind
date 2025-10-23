# 导入OpenAI客户端库
from openai import OpenAI

# 初始化OpenAI客户端，连接到本地MiniMind API服务
client = OpenAI(
    api_key="ollama",  # 使用ollama作为API密钥
    base_url="http://127.0.0.1:8998/v1"  # 本地API服务地址
)

# 设置是否使用流式响应
stream = True  # True表示使用流式输出，False表示等待完整响应

# 初始化对话历史记录
conversation_history_origin = []  # 原始对话历史记录
conversation_history = conversation_history_origin.copy()  # 当前对话历史副本

# 设置历史对话携带数量（必须是偶数，保证Q+A配对）
history_messages_num = 2  # 设置为0则不携带任何历史对话

# 开始对话循环
while True:
    # 获取用户输入
    query = input('[Q]: ')  # 提示用户输入问题

    # 将用户问题添加到对话历史
    conversation_history.append({
        "role": "user",  # 消息角色为用户
        "content": query  # 消息内容
    })

    # 调用API获取模型响应
    response = client.chat.completions.create(
        model="minimind",  # 指定使用的模型
        messages=conversation_history[-history_messages_num:],  # 携带指定数量的历史消息
        stream=stream  # 是否使用流式响应
    )

    # 处理非流式响应
    if not stream:
        # 获取完整响应内容
        assistant_res = response.choices[0].message.content
        # 打印完整回答
        print('[A]: ', assistant_res)
    # 处理流式响应
    else:
        print('[A]: ', end='')  # 打印回答前缀，不换行
        assistant_res = ''  # 初始化回答内容

        # 逐块处理流式响应
        for chunk in response:
            # 获取当前块的内容（可能为空）
            content = chunk.choices[0].delta.content or ""
            # 实时打印内容
            print(content, end="")
            # 累积回答内容
            assistant_res += content

    # 将模型回答添加到对话历史
    conversation_history.append({
        "role": "assistant",  # 消息角色为助手
        "content": assistant_res  # 消息内容
    })

    # 打印两个空行分隔对话轮次
    print('\n\n')

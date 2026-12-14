import operator
from typing import Annotated
from typing_extensions import TypedDict
# 如果你用其他模型（如 DeepSeek/Qwen），按你在 LangChain 里学的方式替换即可
from langchain.chat_models import init_chat_model
from langgraph.graph import StateGraph, START, END

# 1. 定义 State（共享白板）
class JokeState(TypedDict):
    topic: str
    joke: str
    # Annotated + operator.add 意思是：每次有节点返回 logs，就做列表拼接，而不是覆盖！
    logs: Annotated[list[str], operator.add]
    # logs: list[str]
# 2. 定义 Nodes（工人函数）
# 规范：输入是整个 State，输出是“只包含你要更新的字段”的字典
def prepare_node(state: JokeState) -> dict:
    clean_topic = state["topic"].strip()
    return {
        "topic": clean_topic,
        "logs": [f"1. 预处理主题完成: {clean_topic}"]
    }

def generate_joke_node(state: JokeState) -> dict:
    # 【如果你暂时不想耗费 API Token，可以先注释掉下面两行，用模拟字符串跑通图逻辑】
    # llm = init_chat_model("openai:gpt-4o-mini")
    # res = llm.invoke(f"讲一个关于{state['topic']}的一句话冷笑话")
    # joke_text = res.content

    joke_text = f"为什么{state['topic']}写代码总是不顺？因为没用上状态机。"
    return {
        "joke": joke_text,
        "logs": ["2. 笑话生成完毕"]
    }
def add_emoji_node(state: JokeState) -> dict:
    emoji = "哭笑"
    return {
        "joke": state.get("joke", "") + emoji,
        "logs": ["3. 表情添加完毕"]
    }
# 3. 搭建图结构（Builder）
builder = StateGraph(JokeState)

# 注册节点
builder.add_node("prepare", prepare_node)
builder.add_node("generate", generate_joke_node)
builder.add_node("add_emoji", add_emoji_node)

# 连接边：START -> prepare -> generate -> END
builder.add_edge(START, "prepare")
builder.add_edge("prepare", "generate")
builder.add_edge("generate","add_emoji")
builder.add_edge("add_emoji", END)

# 4. 编译！注意：StateGraph 只是图纸，必须 compile() 才能运行
graph = builder.compile()

print(graph.get_graph().draw_mermaid())

# 5. 运行：你会发现编译后的 graph 和 LangChain 的 Runnable 手感一模一样，支持 invoke / stream！
result = graph.invoke({
    "topic": "   程序员   ",
    "logs": ["0. 任务启动"]
})

print("最终白板状态：", result)
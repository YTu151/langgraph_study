import os
from typing import Literal
from typing_extensions import TypedDict
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from langgraph.types import Command

load_dotenv()

# 1. 定义团队共享白板
class TeamState(TypedDict):
    topic: str
    draft: str
    feedback: str
    revision_count: int

llm = ChatOpenAI(
    model="qwen-plus",
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)

# 2. 智能体 1：写手节点（注意返回值类型注解 Command[Literal["reviewer"]]，方便自动画图！）
def writer_node(state: TeamState) -> Command[Literal["reviewer"]]:
    count = state.get("revision_count", 0) + 1
    feedback = state.get("feedback", "")

    if feedback:
        prompt = f"主题：{state['topic']}\n上一版草稿：{state['draft']}\n审稿意见：{feedback}\n请根据意见重写一版（不超过80字，带Emoji）。"
    else:
        prompt = f"请围绕主题「{state['topic']}」写一段吸引人的小红书短文案（不超过80字，带Emoji）。"

    res = llm.invoke([
        SystemMessage(content="你是一位擅长写爆款短文案的新媒体写手。"),
        HumanMessage(content=prompt),
    ])

    # 更新草稿和修改次数，并直接指定下一跳去 reviewer！
    return Command(
        update={"draft": res.content, "revision_count": count},
        goto="reviewer",
    )

# 3. 智能体 2：审稿人节点（可能打回给 writer，也可能直接结束 "__end__"）
def reviewer_node(state: TeamState) -> Command[Literal["writer", "__end__"]]:
    # 【工程保底保险丝】最多改 2 轮，防止两个 AI 互相死磕烧光 Token！
    if state.get("revision_count", 0) >= 2:
        return Command(
            update={"feedback": "已达到最大修改轮数，审稿通过！"},
            goto=END,
        )

    res = llm.invoke([
        SystemMessage(content="你是一个极其挑剔的内容总监。第一次审稿时请故意挑出一个具体毛病（比如不够有画面感或缺少互动提问），要求修改；如果觉得完美无缺，只回复 PASS 四个字母。"),
        HumanMessage(content=f"请审核这段文案：\n{state['draft']}"),
    ])

    if "PASS" in res.content.upper():
        return Command(update={"feedback": "审稿通过！"}, goto=END)
    else:
        # 没通过！把修改意见写进白板，并直接打回给 writer
        return Command(update={"feedback": res.content}, goto="writer")

# 4. 建图：你会发现因为用了 Command，连一条条件边都不用额外写！
builder = StateGraph(TeamState)
builder.add_node("writer", writer_node)
builder.add_node("reviewer", reviewer_node)
builder.add_edge(START, "writer")

graph = builder.compile()

# 打印流程图，看看 LangGraph 如何根据类型注解自动画出动态箭头
print(graph.get_graph().draw_mermaid())

# ==========================================
# 5. 使用双模式流式输出运行！
# ==========================================
print("\n🚀 启动多智能体流式流水线...")
current_speaker = None

for mode, chunk in graph.stream(
    {"topic": "程序员周末在家学 LangGraph", "revision_count": 0},
    stream_mode=["messages", "updates"],
):
    if mode == "messages":
        msg_chunk, metadata = chunk
        node_name = metadata.get("langgraph_node")
        # 切换说话的节点时打印一个标题
        if node_name != current_speaker:
            current_speaker = node_name
            print(f"\n\n🤖 [{current_speaker} 正在实时输出]:")
        # 逐字打印大模型流式吐出的 Token
        if msg_chunk.content:
            print(msg_chunk.content, end="", flush=True)

    elif mode == "updates":
        # 每当一个节点执行结束，打印状态更新摘要
        for node_name, update in chunk.items():
            print(f"\n📌 [节点 {node_name} 完成交接] -> 当前修改轮次: {update.get('revision_count', '不变')}")

print("\n\n🎉 最终定稿出炉！")
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from langgraph.graph import MessagesState, StateGraph, START, END
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import InMemorySaver  # 【第4课新增】内存存档器

load_dotenv()

@tool
def get_weather(city: str) -> str:
    """查询指定城市的实时天气。"""
    fake_db = {"杭州": "晴，22°C", "北京": "多云，12°C", "台北": "小雨，24°C"}
    return fake_db.get(city, f"{city} 天气未知")

tools = [get_weather]

llm = ChatOpenAI(
    model="qwen-plus",
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
).bind_tools(tools)

def agent_node(state: MessagesState) -> dict:
    return {"messages": [llm.invoke(state["messages"])]}

def should_continue(state: MessagesState) -> str:
    if state["messages"][-1].tool_calls:
        return "go_tools"
    return "go_end"

builder = StateGraph(MessagesState)
builder.add_node("agent", agent_node)
builder.add_node("tools", ToolNode(tools))

builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", should_continue, {"go_tools": "tools", "go_end": END})
builder.add_edge("tools", "agent")

# 【第4课新增 1】创建存档器，并在 compile() 时传进去
checkpointer = InMemorySaver()
graph = builder.compile(checkpointer=checkpointer)

# ==========================================
# 测试多轮记忆与会话隔离
# ==========================================

# 【第4课新增 2】定义会话配置（就像微信窗口 ID）
config_xiaoming = {"configurable": {"thread_id": "window_xiaoming"}}
config_laowang = {"configurable": {"thread_id": "window_laowang"}}

print("--- 第1轮（小明）：只传当前这一句话 ---")
res1 = graph.invoke(
    {"messages": [HumanMessage(content="你好，我叫小明，帮我查一下杭州的天气。")]},
    config=config_xiaoming
)
print("AI：", res1["messages"][-1].content)

print("\n--- 第2轮（小明）：不再手动拼接历史，直接追问！ ---")
res2 = graph.invoke(
    {"messages": [HumanMessage(content="我叫什么名字？我刚才让你查了哪个城市的天气，结果是多少度？")]},
    config=config_xiaoming
)
print("AI：", res2["messages"][-1].content)

print("\n--- 第3轮（换老王的窗口）：测试会话隔离 ---")
res3 = graph.invoke(
    {"messages": [HumanMessage(content="我叫什么名字？刚才查了哪个城市？")]},
    config=config_laowang
)
print("AI：", res3["messages"][-1].content)

# 【附赠神器】随时偷看某个 thread_id 现在的白板存档！
snapshot = graph.get_state(config_xiaoming)
print("\n[偷看存档] 小明窗口里当前一共存了几条消息：", len(snapshot.values["messages"]))
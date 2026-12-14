import os
import sqlite3
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from langgraph.graph import MessagesState, StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver

load_dotenv()

llm = ChatOpenAI(
    model="qwen-plus",
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)

def agent_node(state: MessagesState) -> dict:
    return {"messages": [llm.invoke(state["messages"])]}

builder = StateGraph(MessagesState)
builder.add_node("agent", agent_node)
builder.add_edge(START, "agent")
builder.add_edge("agent", END)

# 【核心改动】连接本地 SQLite 文件（如果文件不存在会自动创建）
# 注意：check_same_thread=False 一定要加，LangGraph 内部有锁保证线程安全
conn = sqlite3.connect("checkpoints.db", check_same_thread=False)
checkpointer = SqliteSaver(conn)

graph = builder.compile(checkpointer=checkpointer)

# 只要 thread_id 相同，哪怕程序关掉重开，依然能接上记忆！
config = {"configurable": {"thread_id": "xiaoming_001"}}

# === 实验步骤 ===
# 1. 第一次运行：保持下面两行开启，跑完后目录里会多出一个 checkpoints.db 文件
# res = graph.invoke({"messages": [HumanMessage(content="你好，我叫小明，是一名后端工程师。")]}, config=config)
# print("第1次运行：", res["messages"][-1].content)

# 2. 第二次运行：把上面两行注释掉，取消下面两行的注释，重新运行脚本！
res = graph.invoke({"messages": [HumanMessage(content="我叫什么名字？做什么工作的？")]}, config=config)
print("重启脚本后运行：", res["messages"][-1].content)
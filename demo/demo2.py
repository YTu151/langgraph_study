import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import MessagesState, StateGraph, START, END

# 读取 .env 里的环境变量
load_dotenv()

# 1. 继承 MessagesState
class ChatState(MessagesState):
    turn_count: int

# 2. 【核心改动】换成阿里云百炼模型
llm = ChatOpenAI(
    model="qwen3.8-max-0902",
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url="https://llm-o37h9jlu7up5ehmm.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
)

# 3. 节点 1：调用大模型
def chatbot_node(state: ChatState) -> dict:
    system_msg = SystemMessage(content="你是一个毒舌但热心的资深架构师，回答问题不超过 50 个字。")
    response = llm.invoke([system_msg] + state["messages"])
    return {"messages": [response]}

# 4. 节点 2：统计当前消息数量
def count_node(state: ChatState) -> dict:
    return {"turn_count": len(state["messages"])}

# 5. 建图与编译
builder = StateGraph(ChatState)
builder.add_node("chatbot", chatbot_node)
builder.add_node("counter", count_node)

builder.add_edge(START, "chatbot")
builder.add_edge("chatbot", "counter")
builder.add_edge("counter", END)

graph = builder.compile()

# 6. 运行！
result1 = graph.invoke({
    "messages": [HumanMessage(content="我学完了 LangChain，学 LangGraph 难吗？")]
})

print("【第1轮】AI 回复内容：", result1["messages"][-1].content)
print("【第1轮】当前白板里总消息数：", result1["turn_count"])

print("--------------------------------------------------------")

result2 = graph.invoke({
    "messages": result1["messages"] + [HumanMessage(content="你有什么学习建议吗？")]
})

print("【第1轮】AI 回复内容：", result2["messages"][-1].content)
print("【第2轮】当前白板里总消息数：", result2["turn_count"])
print(result2)

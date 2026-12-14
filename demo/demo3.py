import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from langgraph.graph import MessagesState, StateGraph, START, END
from langgraph.prebuilt import ToolNode

load_dotenv()

# 1. 定义两个本地工具（你熟悉的 LangChain @tool 写法）
@tool
def get_weather(city: str) -> str:
    """查询指定城市的实时天气。"""
    fake_db = {"杭州": "晴，22°C", "北京": "多云，12°C", "台北": "小雨，24°C"}
    return fake_db.get(city, f"{city} 天气未知，晴天概率较大")

@tool
def multiply(a: int, b: int) -> int:
    """计算两个整数的乘积。"""
    return a * b

tools = [get_weather, multiply]

# 2. 初始化百炼模型，并绑定工具（bind_tools）
llm = ChatOpenAI(
    model="qwen-plus",
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
).bind_tools(tools)

# 3. 定义节点与路由判断函数
def agent_node(state: MessagesState) -> dict:
    response = llm.invoke(state["messages"])
    return {"messages": [response]}

# 【本课核心】条件边路由函数：决定 agent 干完活后去哪
def should_continue(state: MessagesState) -> str:
    last_message = state["messages"][-1]
    # 如果大模型决定调用工具，它的 AIMessage 里会有 tool_calls 字段
    if last_message.tool_calls:
        return "go_tools"
    return "go_end"

# 4. 组装带“循环”的图！
builder = StateGraph(MessagesState)

builder.add_node("agent", agent_node)
builder.add_node("tools", ToolNode(tools))  # 官方工具执行节点

builder.add_edge(START, "agent")

# 条件边：从 agent 出发，交给 should_continue 判断
builder.add_conditional_edges(
    "agent",
    should_continue,
    {
        "go_tools": "tools",  # 返回 "go_tools" 就去执行 tools 节点
        "go_end": END,        # 返回 "go_end" 就结束
    }
)

# 【画龙点睛的一条回环边】：工具执行完后，必须回到 agent，让模型看工具结果并组织语言！
builder.add_edge("tools", "agent")
# builder.add_edge("tools", END)
graph = builder.compile()

# 打印流程图看看是不是成了一个闭环！
print(graph.get_graph().draw_mermaid())

# 5. 测试两种情况！
print("\n=== 测试1：不需要工具的闲聊 ===")
res1 = graph.invoke({"messages": [HumanMessage(content="你好，请用一句话介绍你自己")]})
print("最终消息数：", len(res1["messages"]))
print("AI 回复：", res1["messages"][-1].content)

print("\n=== 测试2：需要连续调用多个工具 ===")
res2 = graph.invoke({"messages": [HumanMessage(content="帮我查一下杭州今天天气，顺便算算 37 乘以 24 等于多少？")]})
print("最终消息数：", len(res2["messages"]))
for i, m in enumerate(res2["messages"]):
    print(f"  [{i}] {type(m).__name__}: content={repr(m.content)} | tool_calls={getattr(m, 'tool_calls', None)}")
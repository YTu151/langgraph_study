import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from langgraph.graph import MessagesState, StateGraph, START, END
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt, Command  # 【第5课核心导入】

load_dotenv()


# 1. 定义带“人工拦截”的工具
@tool
def send_email(to: str, subject: str, body: str) -> str:
    """发送电子邮件。注意：这是一个不可逆操作，必须经过人工审批。"""

    # 【第5课核心 1】触发动态中断！图会在这里彻底冻结，等待外部 Command(resume=...)
    human_decision = interrupt({
        "warning": "⚠️ Agent 申请发送邮件，请审批！",
        "to": to,
        "subject": subject,
        "body": body,
    })

    # 恢复执行后，human_decision 就是 Command(resume=...) 里传进来的值
    if str(human_decision).strip().lower() in ["y", "yes", "同意", "批准"]:
        # 真正执行发邮件的逻辑必须写在 interrupt() 之后！
        print(f"\n[系统日志] 正在调用 SMTP 服务器向 {to} 发送邮件...")
        return f"✅ 邮件已成功发送给 {to}，主题：{subject}"
    else:
        return f"❌ 邮件发送被用户拒绝。用户的修改/拒绝意见是：{human_decision}"


tools = [send_email]

# 2. 初始化百炼模型并绑定工具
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


# 3. 建图（必须有 Checkpointer，否则 interrupt 会报错！）
builder = StateGraph(MessagesState)
builder.add_node("agent", agent_node)
builder.add_node("tools", ToolNode(tools))

builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", should_continue, {"go_tools": "tools", "go_end": END})
builder.add_edge("tools", "agent")

graph = builder.compile(checkpointer=InMemorySaver())

# ==========================================
# 4. 模拟客户端交互：运行 -> 遇中断暂停 -> 人工决策 -> 恢复
# ==========================================
config = {"configurable": {"thread_id": "email_approval_001"}}

print("🚀 启动任务...")
result = graph.invoke(
    {"messages": [HumanMessage(content="帮我给老板 boss@company.com 发封邮件，说我明天家里有事请假一天。")]},
    config=config
)

# 用 while 循环处理中断（如果拒绝并提了修改意见，AI 修改后可能再次发起审批！）
while "__interrupt__" in result:
    # 提取 interrupt() 抛出来的字典信息
    interrupt_info = result["__interrupt__"][0].value
    print("\n" + "=" * 50)
    print("⏸️  流程已暂停！待审批详情：")
    for k, v in interrupt_info.items():
        print(f"   {k}: {v}")
    print("=" * 50)

    # 收集人类在终端的输入（真实 Web 项目里，这里就是前端弹窗点按钮后调后端接口）
    user_input = input("👉 请输入 y 批准发送，或直接输入拒绝/修改意见：")

    # 【第5课核心 2】用 Command(resume=...) 带着同一个 thread_id 唤醒图！
    result = graph.invoke(Command(resume=user_input), config=config)

print("\n🎉 任务最终结束！AI 回复：")
print(result["messages"][-1].content)
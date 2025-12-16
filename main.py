# =========================================
# PROFESSIONAL REACT AGENT WITH STATE + JSON
# =========================================

from typing import TypedDict, List, Optional, Dict, Annotated
from datetime import datetime
import json

from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, START
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.messages import (
    BaseMessage,
    SystemMessage,
    HumanMessage,
    AIMessage,
    ToolMessage,
)
from settings import get_llm


# ======================
# STATE DEFINITION
# ======================
class CalcState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]

    last_a: Optional[int]
    last_b: Optional[int]
    last_op: Optional[str]
    last_result: Optional[float]


# ======================
# TOOLS
# ======================
def add(a: int, b: int) -> Dict:
    """Add two integers."""
    return {
        "a": a,
        "b": b,
        "op": "add",
        "result": a + b,
    }


def multiply(a: int, b: int) -> Dict:
    """Multiply two integers."""
    return {
        "a": a,
        "b": b,
        "op": "multiply",
        "result": a * b,
    }


def divide(a: int, b: int) -> Dict:
    """Divide the first integer by the second."""
    return {
        "a": a,
        "b": b,
        "op": "divide",
        "result": a / b,
    }


TOOLS = [add, multiply, divide]


# ======================
# LLM
# ======================
llm = get_llm().bind_tools(
    TOOLS,
    parallel_tool_calls=False,
)

SYSTEM_PROMPT = SystemMessage(
    content=(
        "You are a helpful assistant.\n"
        "You may have normal conversations.\n"
        "ONLY use tools when the user explicitly asks for a calculation.\n"
        "If the user asks don't use tools, just answer the question.\n"
        "After using a tool, explain the final result clearly.\n"
        "Never invent numbers.\n"
        "CRITICAL: If you see a tool result in the history, DO NOT call the tool again. "
        "Just interpret the result for the user."
    )
)


# ======================
# REASONER NODE
# ======================
def reasoner(state: CalcState) -> Dict:
    # 1. Temel mesaj listesini hazırla
    # (System Prompt + Geçmiş Mesajlar)
    messages = [SYSTEM_PROMPT] + state["messages"]
    
    # 2. Son mesaja bak
    # Eğer liste boş değilse son elemanı al
    if state["messages"]:
        last_msg = state["messages"][-1]
        
        # 3. EĞER SON MESAJ BİR "TOOL MESSAGE" İSE (Yani işlem bitmiş, persist'ten dönmüşüz)
        if isinstance(last_msg, ToolMessage):
            # LLM'in hafızasına (o anlık) ek bir uyarı gönderiyoruz.
            # Bu mesaj veritabanına kaydedilmez, sadece o anki kararı etkiler.
            reminder_msg = SystemMessage(
                content="(System Note: The tool execution is complete and successful. "
                        "The result is in the message above. "
                        "DO NOT call the tool again. Just answer the user with the result.)"
            )
            messages.append(reminder_msg)

    # 4. LLM'i çağır
    ai_msg = llm.invoke(messages)
    return {"messages": [ai_msg]}


# ======================
# UPDATE STATE NODE
# ======================
def update_calc_state(state: CalcState) -> Dict:
    # Tool result'ları ToolMessage olarak gelir
    # Son mesajı kontrol et
    last_msg = state["messages"][-1]
    
    if not isinstance(last_msg, ToolMessage):
        return {}
    
    # Tool result içeriği tool fonksiyonunun döndürdüğü değerdir
    tool_result = last_msg.content
    
    # Eğer content string ise JSON parse et
    if isinstance(tool_result, str):
        try:
            tool_result = json.loads(tool_result)
        except (json.JSONDecodeError, TypeError):
            # String ama JSON değil, boş döndür
            return {}
    
    # Eğer content dict değilse, return
    if not isinstance(tool_result, dict):
        return {}
    
    # State'i güncelle
    return {
        "last_a": tool_result.get("a"),
        "last_b": tool_result.get("b"),
        "last_op": tool_result.get("op"),
        "last_result": tool_result.get("result"),
    }


# ======================
# PERSISTENCE NODE
# ======================
def persist_to_json(state: CalcState) -> Dict:
    if state["last_op"] is None:
        return {}

    record = {
        "a": state["last_a"],
        "b": state["last_b"],
        "operation": state["last_op"],
        "result": state["last_result"],
        "timestamp": datetime.utcnow().isoformat(),
    }

    with open("calculations.json", "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    # 🔒 tekrar yazılmasın diye temizle
    return {
        "last_op": None
    }



# ======================
# GRAPH
# ======================
builder = StateGraph(CalcState)

builder.add_node("reasoner", reasoner)
builder.add_node("tools", ToolNode(TOOLS))
builder.add_node("update_state", update_calc_state)
builder.add_node("persist", persist_to_json)

builder.add_edge(START, "reasoner")
builder.add_conditional_edges("reasoner", tools_condition)
builder.add_edge("tools", "update_state")
builder.add_edge("update_state", "persist")
builder.add_edge("persist", "reasoner")
agent_graph = builder.compile()


# ======================
# AGENT RUNTIME (ONE TURN)
# ======================
def run_agent_turn(graph, state: CalcState, user_input: str):
    state["messages"].append(HumanMessage(content=user_input))
    ai_response = None

    for event in graph.stream(state, config={"recursion_limit": 50}):
        for node_name, output in event.items():

            if not isinstance(output, dict):
                continue

            state.update(output)

            if node_name != "reasoner":
                continue

            if "messages" not in output:
                continue

            msg = output["messages"][-1]

            if (
                isinstance(msg, AIMessage)
                and msg.content
                and not msg.tool_calls
            ):
                ai_response = msg.content

        if ai_response:
            break

    return state, ai_response



# ======================
# INTERACTIVE LOOP
# ======================
if __name__ == "__main__":
    print("\n💬 ReAct Calculator Agent (q to quit)\n")

    state: CalcState = {
        "messages": [],
        "last_a": None,
        "last_b": None,
        "last_op": None,
        "last_result": None,
    }

    while True:
        user_input = input("👤 ").strip()

        if user_input.lower() in {"q", "quit", "exit"}:
            print("\n👋 Bye\n")
            break

        if not user_input:
            continue

        state, response = run_agent_turn(agent_graph, state, user_input)

        if response:
            print("🤖", response)

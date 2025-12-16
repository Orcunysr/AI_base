import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional, Dict, Any, Annotated, TypedDict
import uuid
import json
from datetime import datetime, timezone
import os

# LangChain / LangGraph Imports
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, START
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage, AIMessage, ToolMessage
from settings import get_llm


# =========================================
# 1. AGENT & GRAPH YAPISI
# =========================================

# --- STATE ---
class CalcState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]
    last_a: Optional[int]
    last_b: Optional[int]
    last_op: Optional[str]
    last_result: Optional[float]

# --- TOOLS ---
def add(a: int, b: int) -> Dict:
    """Add two integers."""
    return {"a": a, "b": b, "op": "add", "result": a + b}

def multiply(a: int, b: int) -> Dict:
    """Multiply two integers."""
    return {"a": a, "b": b, "op": "multiply", "result": a * b}

def divide(a: int, b: int) -> Dict:
    """Divide the first integer by the second."""
    return {"a": a, "b": b, "op": "divide", "result": a / b}

def get_history() -> str:
    """
    Veritabanındaki (JSON) son hesaplamaları getirir.
    Kullanıcı 'geçmişi göster', 'neler yaptık', 'kayıtları listele' dediğinde kullanılır.
    """
    try:
        if not os.path.exists("calculations.json"):
            return "Henüz hiç kayıt bulunamadı."

        with open("calculations.json", "r", encoding="utf-8") as f:
            lines = f.readlines()
            
        if not lines:
            return "Kayıt dosyası boş."

        last_records = []
        for line in lines[-10:]:
            try:
                data = json.loads(line)
                last_records.append(data)
            except:
                continue
                
        return json.dumps(last_records, ensure_ascii=False)

    except Exception as e:
        return f"Geçmiş okunurken hata oluştu: {str(e)}"

TOOLS = [add, multiply, divide, get_history]

# --- LLM SETUP ---
llm = get_llm().bind_tools(TOOLS, parallel_tool_calls=False)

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
        "When showing history/data, always format it as a clean Markdown Table for the user."
    )
)

# --- NODES ---
def reasoner(state: CalcState) -> Dict:
    messages = [SYSTEM_PROMPT] + state["messages"]
    if state["messages"]:
        last_msg = state["messages"][-1]
        if isinstance(last_msg, ToolMessage):
            reminder_msg = SystemMessage(
                content="(System Note: The tool execution is complete. "
                        "The result is in the message above. "
                        "DO NOT call the tool again. Just answer the user with the result.)"
            )
            messages.append(reminder_msg)
    
    ai_msg = llm.invoke(messages)
    return {"messages": [ai_msg]}

def update_calc_state(state: CalcState) -> Dict:
    last_msg = state["messages"][-1]
    if not isinstance(last_msg, ToolMessage):
        return {}
    
    tool_result = last_msg.content
    if isinstance(tool_result, str):
        try:
            tool_result = json.loads(tool_result)
        except (json.JSONDecodeError, TypeError):
            return {}
    
    if not isinstance(tool_result, dict):
        return {}
    
    return {
        "last_a": tool_result.get("a"),
        "last_b": tool_result.get("b"),
        "last_op": tool_result.get("op"),
        "last_result": tool_result.get("result"),
    }

def persist_to_json(state: CalcState) -> Dict:
    if state["last_op"] is None:
        return {}

    record = {
        "a": state["last_a"],
        "b": state["last_b"],
        "operation": state["last_op"],
        "result": state["last_result"],
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    try:
        with open("calculations.json", "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception as e:
        print(f"Kayıt Hatası: {e}")

    return {"last_op": None}

# --- GRAPH BUILD ---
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

# =========================================
# 2. FASTAPI SERVER (OpenWebUI Bağlantısı)
# =========================================

app = FastAPI(title="MoveAI Agent API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Her yerden gelen isteklere izin ver (Docker için gerekli)
    allow_credentials=True,
    allow_methods=["*"],  # GET, POST, OPTIONS hepsine izin ver
    allow_headers=["*"],  # Tüm headerlara izin ver
)

class Message(BaseModel):
    role: str
    content: str

class ChatCompletionRequest(BaseModel):
    model: str = "default"
    messages: List[Message]
    stream: bool = False


@app.get("/v1/models")
async def list_models():
    """OpenWebUI'a model listesini gönderir"""
    return {
        "object": "list",
        "data": [
            {
                "id": "langgraph-agent", # OpenWebUI'da bu isimle görünecek
                "object": "model",
                "created": int(datetime.now().timestamp()),
                "owned_by": "orcun",
            }
        ]
    }

@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest):
    """OpenWebUI'dan gelen mesajları alıp Agent'a iletir"""
    try:
        # 1. Geçmiş sohbeti LangChain formatına çevir
        history_messages = []
        for msg in request.messages:
            if msg.role == "user":
                history_messages.append(HumanMessage(content=msg.content))
            elif msg.role == "assistant":
                history_messages.append(AIMessage(content=msg.content))
        
        # 2. Agent'ı başlat (Tüm geçmişi vererek)
        initial_state = {
            "messages": history_messages,
            "last_a": None, "last_b": None, "last_op": None, "last_result": None
        }

        # 3. Graph'ı çalıştır
        print(f"📥 Yeni İstek: {history_messages[-1].content}")
        final_state = agent_graph.invoke(initial_state, config={"recursion_limit": 50})
        
        # 4. Son cevabı al
        last_message = final_state["messages"][-1]
        response_text = last_message.content

        # 5. OpenWebUI formatında dön
        return {
            "id": f"chatcmpl-{uuid.uuid4()}",
            "object": "chat.completion",
            "created": int(datetime.now().timestamp()),
            "model": request.model,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": str(response_text)
                    },
                    "finish_reason": "stop"
                }
            ],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        }

    except Exception as e:
        print(f"HATA: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    print("🚀 Server Başlatılıyor... http://0.0.0.0:8001")
    uvicorn.run(app, host="0.0.0.0", port=8001)
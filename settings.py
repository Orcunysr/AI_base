import os
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool

# API Ayarları

MY_CUSTOM_URL = os.getenv("OPENAI_API_URL")

def get_llm():
    """
    ChatOpenAI model instance'ı oluşturur ve döndürür.
    """
    return ChatOpenAI(
        base_url=MY_CUSTOM_URL,
        api_key="gereksiz",
        model="meta-llama/Llama-3.1-8B-Instruct",
        temperature=0.1  # Very low temperature for consistent, predictable behavior
    )

def get_llm_with_tools(tools):
    """
    Tool'larla bağlı ChatOpenAI model instance'ı oluşturur ve döndürür.
    
    Args:
        tools: LangChain tool listesi
    
    Returns:
        Tool'larla bağlı ChatOpenAI instance'ı
    """
    llm = get_llm()
    return llm.bind_tools(tools , parallel_tool_calls=False)


# phase4_agent.py
from dotenv import load_dotenv
import os
from langchain_groq import ChatGroq
from langchain_tavily import TavilySearch
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

load_dotenv()
os.environ["USER_AGENT"] = "LangChainTutorial/1.0"

# --- Step 1: Define tools the agent can use ---

# Tool 1 — Web search (Tavily)
search_tool = TavilySearch(max_results=3)

# Tool 2 — A custom tool (just a Python function!)
@tool
def word_counter(text: str) -> str:
    """Counts the number of words in a given text."""
    count = len(text.split())
    return f"The text contains {count} words."

# Tool 3 — Another custom tool
@tool
def topic_classifier(topic: str) -> str:
    """Classifies a topic into a category like science, history, tech, sports."""
    categories = {
        "ai": "technology", "python": "technology",
        "football": "sports",   "cricket": "sports",
        "world war": "history", "einstein": "science",
    }
    topic_lower = topic.lower()
    for keyword, category in categories.items():
        if keyword in topic_lower:
            return f"'{topic}' belongs to the '{category}' category."
    return f"'{topic}' could not be classified — it may be a niche topic."

# Bundle all tools into a list
tools = [search_tool, word_counter, topic_classifier]

# --- Step 2: Create the LLM ---
llm = ChatGroq(model="llama-3.3-70b-versatile")

# --- Step 3: Create the agent (langgraph style) ---
agent_executor = create_react_agent(llm, tools)

# --- Step 4: Ask it something ---
print("\n--- QUESTION 1: needs web search ---")
response1 = agent_executor.invoke({
    "messages": [("human", "What are the latest developments in LangChain in 2025?")]
})
print("\nFinal Answer:", response1["messages"][-1].content)

print("\n--- QUESTION 2: uses custom tool ---")
response2 = agent_executor.invoke({
    "messages": [("human", "Classify this topic for me: Cricket World Cup")]
})
print("\nFinal Answer:", response2["messages"][-1].content)

print("\n--- QUESTION 3: agent decides on its own ---")
response3 = agent_executor.invoke({
    "messages": [("human", "What is LangGraph and how many words are in this sentence: The sky is blue today")]
})
print("\nFinal Answer:", response3["messages"][-1].content)
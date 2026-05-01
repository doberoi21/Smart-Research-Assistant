# Smart Research Assistant — LangChain Learning Project

> Personal revision notes for the LangChain beginner-to-medium project.
> Built phase by phase to understand every core LangChain concept hands-on.

---

## What This Project Does

A **Smart Research Assistant** that:
- Takes any research question
- Fetches real content from the web
- Returns structured summaries
- Uses tools autonomously (web search, custom functions)
- Remembers past conversations
- Retrieves relevant info from a local vector database

---

## Project Structure

```
LangChain/
├── venv/                   # virtual environment (never push to git)
├── .env                    # API keys (never push to git)
├── .gitignore              # ignores .env and venv/
├── phase1_hello.py         # LLM + prompt template + basic chain
├── phase2_summarizer.py    # document loader + text splitter + chain
├── phase3_structured.py    # pydantic structured output
├── phase4_agent.py         # tools + agent loop
├── phase5_memory_rag.py    # memory + embeddings + vector store (RAG)
└── chroma_db/              # local vector database (auto-created in phase 5)
```

---

## Setup (How to Run Any Phase)

```bash
# 1. Navigate to project
cd ~/Desktop/LangChain

# 2. Activate virtual environment (do this every time)
source venv/bin/activate

# 3. Run any phase
python phase1_hello.py
```

### .env file format
```
GROQ_API_KEY=your_groq_key_here
TAVILY_API_KEY=your_tavily_key_here   # needed from phase 4 onwards
```

### Full install command (all phases)
```bash
pip install langchain langchain-core langchain-community langchain-groq \
            langchain-huggingface langchain-chroma langchain-tavily \
            langchain-text-splitters python-dotenv pydantic \
            sentence-transformers chromadb bs4 requests langgraph
```

---

## Phase 1 — Hello LangChain

**File:** `phase1_hello.py`
**What it does:** Takes a topic, fills it into a prompt, sends to LLM, prints the answer.

```python
llm = ChatGroq(model="llama-3.3-70b-versatile")
prompt = ChatPromptTemplate.from_template(
    "Explain {topic} to a beginner in 3 sentences."
)
chain = prompt | llm
response = chain.invoke({"topic": "what an API is"})
print(response.content)
```

### Concepts learned
| Concept | What it is |
|---|---|
| LLM wrapper | `ChatGroq(...)` — swappable adapter for any LLM provider |
| Prompt template | Reusable prompt with `{placeholders}` |
| LCEL `\|` pipe | Chains components left to right |
| `.invoke()` | Runs the chain with given inputs |
| `.stream()` | Streams tokens one by one (like ChatGPT typing) |

### Mental model
```
{"topic": "APIs"} → Prompt Template → LLM → response.content
```

---

## Phase 2 — Chains with Document Loaders

**File:** `phase2_summarizer.py`
**What it does:** Fetches a real webpage, splits it into chunks, summarizes the first chunk.

```python
loader = WebBaseLoader("https://en.wikipedia.org/wiki/Artificial_intelligence")
docs = loader.load()

splitter = RecursiveCharacterTextSplitter(chunk_size=3000, chunk_overlap=200)
chunks = splitter.split_documents(docs)

chain = prompt | llm | StrOutputParser()
summary = chain.invoke({"text": chunks[0].page_content})
```

### Concepts learned
| Concept | What it is |
|---|---|
| `WebBaseLoader` | Fetches and parses any webpage into a Document object |
| `Document` | LangChain object with `.page_content` and `.metadata` |
| `RecursiveCharacterTextSplitter` | Cuts long text into chunks that fit the LLM context window |
| `chunk_overlap` | Shared characters between chunks so ideas don't get cut off |
| `StrOutputParser` | Converts LLM response object to plain Python string |

### Why text splitting is needed
LLMs have a max input size (context window). A Wikipedia article can be 50,000 words — way too long. The splitter cuts it into 3,000 char pieces with 200 char overlap so no idea gets lost between two chunks.

```
Full article → [chunk1][chunk2][chunk3]...
                     ↑↑ overlap ↑↑
```

### Available document loaders
```python
WebBaseLoader        # any webpage
PyPDFLoader          # PDF files
CSVLoader            # CSV files
YoutubeLoader        # YouTube transcripts
NotionLoader         # Notion pages
# All output the same Document format
```

---

## Phase 3 — Structured Output with Pydantic

**File:** `phase3_structured.py`
**What it does:** Forces the LLM to return clean, typed JSON instead of free-form text.

```python
class ResearchSummary(BaseModel):
    title: str = Field(description="The main topic")
    key_points: List[str] = Field(description="3-5 most important points")
    sentiment: str = Field(description="positive, negative or neutral")
    difficulty: str = Field(description="beginner, intermediate or advanced")

structured_llm = llm.with_structured_output(ResearchSummary)
chain = prompt | structured_llm
result = chain.invoke({"text": chunks[0].page_content})

print(result.title)          # always a string
print(result.key_points)     # always a list
result.model_dump()          # converts to plain dict
```

### Concepts learned
| Concept | What it is |
|---|---|
| `BaseModel` | Pydantic class that defines the shape of your data |
| `Field(description=...)` | Tells the LLM what each field means |
| `with_structured_output()` | Forces LLM to always return data matching your model |
| `.model_dump()` | Converts Pydantic object to a plain Python dictionary |

### Why Pydantic matters
Without it, LLM output is unpredictable — sometimes JSON, sometimes plain text, sometimes wrong field names. Pydantic acts like a contract: define the shape once, get that shape every single time. Makes LLM output usable in real applications (databases, APIs, UIs).

---

## Phase 4 — Tools and Agent Loop

**File:** `phase4_agent.py`
**What it does:** The LLM now *decides* what to do — it picks tools, reads results, and loops until it has a complete answer.

```python
from langgraph.prebuilt import create_react_agent

# Tool 1 — web search
search_tool = TavilySearch(max_results=3)

# Tool 2 — custom tool (any Python function)
@tool
def word_counter(text: str) -> str:
    """Counts the number of words in a given text."""
    return f"The text contains {len(text.split())} words."

tools = [search_tool, word_counter]
agent_executor = create_react_agent(llm, tools)

response = agent_executor.invoke({
    "messages": [("human", "What is LangGraph?")]
})
print(response["messages"][-1].content)
```

### Concepts learned
| Concept | What it is |
|---|---|
| `@tool` decorator | Turns any Python function into a tool the agent can call |
| Docstring | What the LLM reads to decide when to use a tool — write clearly |
| `create_react_agent` | Creates the agent loop (Reason → Act → Observe → Repeat) |
| `AgentExecutor` | Runs the loop and manages tool calls |
| `agent_scratchpad` | The agent's notepad — stores intermediate thoughts |

### The agent loop (ReAct pattern)
```
Question
   ↓
REASON  — "I need to search for this"
   ↓
ACT     — calls tavily_search("LangChain 2025")
   ↓
OBSERVE — reads the search result
   ↓
REASON  — "Do I have enough to answer?"
   ↓
NO  → picks another tool, loops again
YES → returns final answer
```

### How to make a custom tool
```python
@tool
def my_tool(input: str) -> str:
    """Describe what this tool does — the LLM reads this."""
    # your Python logic here
    return "result"
```
Three things matter:
1. `@tool` decorator — registers it with LangChain
2. Docstring — the LLM's only guide for when to use it
3. Type hints — tells the LLM what inputs to pass

---

## Phase 5 — Memory and RAG

**File:** `phase5_memory_rag.py`
**What it does:** Remembers the conversation across turns AND retrieves relevant info from a local vector database built from real documents.

```python
# Build vector store from a webpage
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = Chroma.from_documents(chunks, embedding=embeddings, persist_directory="./chroma_db")
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# Build chain with memory
chat_history = []

def chat(question: str) -> str:
    response = rag_chain.invoke({"input": question, "chat_history": chat_history})
    chat_history.append(HumanMessage(content=question))
    chat_history.append(AIMessage(content=response))
    return response
```

### Concepts learned
| Concept | What it is |
|---|---|
| Embeddings | Converts text to a list of numbers that capture meaning |
| Vector store (Chroma) | Database that stores embeddings and finds similar ones |
| Retriever | Searches the vector store for chunks relevant to your query |
| `chat_history` | A list of past messages passed into every prompt |
| RAG | Retrieval Augmented Generation — LLM answers from YOUR documents |
| `MessagesPlaceholder` | Slot in prompt where chat history gets injected |

### How RAG works
```
Your documents
      ↓
Embedding model → converts each chunk to numbers
      ↓
Chroma DB → saves all number vectors to disk

At query time:
  Question → also converted to numbers
  Chroma finds closest matching chunks
  Those chunks are injected into the prompt
  LLM answers from YOUR actual content
```

### How memory works
```python
chat_history = []

# Turn 1
You:  "What is LangChain?"
Bot:  "LangChain is a framework..."
# saved to chat_history

# Turn 2
You:  "Who created it?"
# "it" = LangChain because history is in the prompt
Bot:  "Harrison Chase created it..."
```

---

## Key Libraries — Quick Reference

| Library | Purpose | Used in |
|---|---|---|
| `langchain-core` | Core abstractions — prompts, runnables, parsers | All phases |
| `langchain-groq` | Groq LLM wrapper | All phases |
| `langchain-community` | Document loaders, community tools | Phase 2+ |
| `langchain-text-splitters` | Text chunking | Phase 2+ |
| `pydantic` | Data validation and structured output | Phase 3+ |
| `langchain-tavily` | Web search tool | Phase 4 |
| `langgraph` | Agent loop and graph-based agents | Phase 4+ |
| `langchain-huggingface` | Free local embeddings | Phase 5 |
| `langchain-chroma` | Local vector database | Phase 5 |
| `sentence-transformers` | Embedding model (runs locally) | Phase 5 |
| `python-dotenv` | Loads `.env` API keys | All phases |
| `bs4` | HTML parsing for WebBaseLoader | Phase 2+ |

---

## The LCEL Pattern — Core of Everything

Every LangChain program uses the `|` pipe operator. This is LCEL (LangChain Expression Language):

```python
# Phase 1 — basic
chain = prompt | llm

# Phase 2 — with parser
chain = prompt | llm | StrOutputParser()

# Phase 3 — structured output
chain = prompt | llm.with_structured_output(MyModel)

# Phase 5 — full RAG chain
chain = {"context": retriever, "input": passthrough} | prompt | llm | parser
```

Data always flows **left to right**. Output of one component becomes input of the next.

---

## Common Errors and Fixes

| Error | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: dotenv` | Package not installed in venv | `pip install python-dotenv` |
| `RESOURCE_EXHAUSTED 429` | API quota exceeded | Switch to Groq or wait |
| `model_decommissioned` | Old model retired | Use `llama-3.3-70b-versatile` |
| `No module named langchain.chains` | LangChain v1.x moved chains | Use LCEL pipes instead |
| `No module named langchain.text_splitter` | Import path changed | Use `langchain_text_splitters` |
| `USER_AGENT not set` | Missing env var | Add `os.environ["USER_AGENT"] = "MyApp/1.0"` |
| `venv not active` | Forgot to activate | Run `source venv/bin/activate` |

---

## Big Picture — What Each Phase Adds

```
Phase 1   input → prompt → LLM → output
                                    ↑ LLM answers from training memory

Phase 2   URL → loader → splitter → prompt → LLM → output
                                                ↑ LLM answers from real content

Phase 3   same as Phase 2 + Pydantic parser at the end
                                                ↑ output is now a typed Python object

Phase 4   question → agent → picks tool → reads result → loops → answer
                                    ↑ LLM now DECIDES what to do

Phase 5   question + chat history + retrieved chunks → agent → answer → saved to vector store
                                    ↑ LLM remembers and learns from your documents
```

---

## Free API Keys Used

| Service | Use | Get it at |
|---|---|---|
| Groq | LLM inference (free, fast) | https://console.groq.com/keys |
| Tavily | Web search for agents (free tier) | https://app.tavily.com |
| HuggingFace embeddings | Runs locally — no key needed | — |

---

*Built while learning LangChain from scratch — Phase 1 to Phase 5.*
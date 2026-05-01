# phase5_memory_rag.py
from dotenv import load_dotenv
import os
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

load_dotenv()
os.environ["USER_AGENT"] = "LangChainTutorial/1.0"

# ============================================================
# PART A — Build the vector store
# ============================================================

print("Loading and indexing documents...")

loader = WebBaseLoader("https://en.wikipedia.org/wiki/LangChain")
docs = loader.load()

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
chunks = splitter.split_documents(docs)
print(f"Created {len(chunks)} chunks")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./chroma_db"
)

retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
print("Vector store ready!")

# ============================================================
# PART B — Build the chain manually using LCEL
# ============================================================

llm = ChatGroq(model="llama-3.3-70b-versatile")

# Prompt — answers using retrieved context + chat history
answer_prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a helpful research assistant.
Use the context below to answer the question.
If you don't know, say so honestly.

Context:
{context}"""),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# Build the chain using LCEL pipes
rag_chain = (
    {
        "context": RunnableLambda(lambda x: format_docs(retriever.invoke(x["input"]))),
        "chat_history": RunnablePassthrough() | RunnableLambda(lambda x: x["chat_history"]),
        "input": RunnablePassthrough() | RunnableLambda(lambda x: x["input"]),
    }
    | answer_prompt
    | llm
    | StrOutputParser()
)

# ============================================================
# PART C — Multi-turn conversation with memory
# ============================================================

chat_history = []

def chat(question: str) -> str:
    response = rag_chain.invoke({
        "input": question,
        "chat_history": chat_history
    })
    chat_history.append(HumanMessage(content=question))
    chat_history.append(AIMessage(content=response))
    return response

print("\n--- CONVERSATION START ---\n")

q1 = "What is LangChain?"
print(f"You: {q1}")
print(f"Bot: {chat(q1)}\n")

q2 = "Who created it?"
print(f"You: {q2}")
print(f"Bot: {chat(q2)}\n")

q3 = "What are its main components?"
print(f"You: {q3}")
print(f"Bot: {chat(q3)}\n")

q4 = "How does it compare to what we discussed earlier?"
print(f"You: {q4}")
print(f"Bot: {chat(q4)}\n")

print(f"Total messages in memory: {len(chat_history)}")
# phase2_summarizer.py
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os

load_dotenv()
os.environ["USER_AGENT"] = "LangChainTutorial/1.0"

# --- Step 1: Load a webpage ---
url = "https://en.wikipedia.org/wiki/Artificial_intelligence"
loader = WebBaseLoader(url)
docs = loader.load()

# --- Step 2: Split into chunks ---
splitter = RecursiveCharacterTextSplitter(
    chunk_size=3000,
    chunk_overlap=200
)
chunks = splitter.split_documents(docs)

print(f"Loaded {len(chunks)} chunks from the page")

# --- Step 3: Summarize the first chunk ---
llm = ChatGroq(model="llama-3.3-70b-versatile")

prompt = ChatPromptTemplate.from_template("""
You are a helpful research assistant.
Summarize the following text in 5 clear bullet points.
Focus on the most important ideas only.

Text:
{text}
""")

# StrOutputParser converts the LLM response to a plain string
parser = StrOutputParser()

chain = prompt | llm | parser

summary = chain.invoke({"text": chunks[0].page_content})

print("\n--- SUMMARY ---")
print(summary)
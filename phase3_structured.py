# phase3_structured.py
from dotenv import load_dotenv
import os
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field
from typing import List

load_dotenv()
os.environ["USER_AGENT"] = "LangChainTutorial/1.0"

# --- Step 1: Define the shape of your output using Pydantic ---
class ResearchSummary(BaseModel):
    title: str = Field(description="The main topic of the text")
    key_points: List[str] = Field(description="3 to 5 most important points")
    sentiment: str = Field(description="Overall tone: positive, negative or neutral")
    difficulty: str = Field(description="Reading level: beginner, intermediate or advanced")

# --- Step 2: Load and chunk the page (same as Phase 2) ---
url = "https://en.wikipedia.org/wiki/Artificial_intelligence"
loader = WebBaseLoader(url)
docs = loader.load()

splitter = RecursiveCharacterTextSplitter(chunk_size=3000, chunk_overlap=200)
chunks = splitter.split_documents(docs)

# --- Step 3: LLM with structured output ---
llm = ChatGroq(model="llama-3.3-70b-versatile")

# This tells the LLM to ALWAYS return data matching ResearchSummary
structured_llm = llm.with_structured_output(ResearchSummary)

prompt = ChatPromptTemplate.from_template("""
You are a research assistant. Analyze the text below and extract structured information.

Text:
{text}
""")

chain = prompt | structured_llm

# --- Step 4: Invoke and print ---
result = chain.invoke({"text": chunks[0].page_content})

print("\n--- STRUCTURED RESULT ---")
print(f"Title      : {result.title}")
print(f"Sentiment  : {result.sentiment}")
print(f"Difficulty : {result.difficulty}")
print(f"\nKey Points :")
for i, point in enumerate(result.key_points, 1):
    print(f"  {i}. {point}")

# You can also access it like a Python object
print(f"\n--- AS DICTIONARY ---")
print(result.model_dump())
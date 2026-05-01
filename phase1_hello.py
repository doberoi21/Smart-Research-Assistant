# phase1_hello.py
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

# Loads GROQ_API_KEY from .env into environment variables
load_dotenv()

# 1. The LLM — a wrapper around GroQ that LangChain can talk to
llm = ChatGroq(model="llama-3.3-70b-versatile")

# 2. The prompt template — a reusable prompt with {placeholders}
prompt = ChatPromptTemplate.from_template(
    "You are a friendly tutor. Explain {topic} to a beginner in 3 sentences."
)

# 3. The chain — pipe the prompt into the LLM using `|`
# The pipe operator connects components. Data flows left to right — prompt fills in the topic, hands 
# it to the LLM, LLM returns the answer. 
# This is called LCEL (LangChain Expression Language) and every phase uses this same pattern.
chain = prompt | llm

# 4. Invoke it — fill in the placeholder, run the chain, get a response
response = chain.invoke({"topic": "what an API is"})

print(response.content)


# A script that takes a topic, wraps it in a prompt, sends it to an LLM, and prints the answer.
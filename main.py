import os
from dotenv import load_dotenv
load_dotenv()
os.environ["HUGGING_FACE"] = os.getenv("HUGGING_FACE")
os.environ["LANG_CHAIN"] = os.getenv("LANG_CHAIN")
os.environ["GROQ_LLM"] = os.getenv("GROQ_LLM")
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = os.getenv("LANGCHAIN_PROJECT")

from langchain.openai import ChatOpenAI

llm = ChatOpenAI(model_name="gpt-4o")
llm.invoke("Hello, how are you?")

# Chat Prompt Template
from langchain.prompts import ChatPromptTemplate
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant that translates {input_language} to {output_language}."),
    ("human", "{text}")
])  
chain = prompt | llm
response = chain.invoke({
    "input_language": "English",
    "output_language": "French",
    "text": "I love programming."})

# str output parser
from langchain.output_parsers import StrOutputParser
output_parser = StrOutputParser()
chain = prompt | llm | output_parser
response = chain.invoke({
    "input_language": "English",
    "output_language": "French",
    "text": "I love programming."})


    
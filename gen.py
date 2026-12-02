import os
from dotenv import load_dotenv

load_dotenv()

# Set the user agent before importing the web loader (silences the warning)
os.environ["USER_AGENT"] = "learn-ai/0.1"

# Only set env vars that actually exist in .env (avoids TypeError on None)
for key in ["HUGGING_FACE", "GROQ_LLM", "LANGCHAIN_PROJECT"]:
    value = os.getenv(key)
    if value:
        os.environ[key] = value

# Your .env stores the LangSmith key as LANG_CHAIN; LangSmith expects LANGCHAIN_API_KEY
lang_key = (os.getenv("LANG_CHAIN") or os.getenv("LANGCHAIN_API_KEY") or "").strip().strip('"').strip("'")
if lang_key:
    os.environ["LANGCHAIN_API_KEY"] = lang_key
    os.environ["LANGSMITH_API_KEY"] = lang_key  # newer name used by recent langsmith versions
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
else:
    os.environ["LANGCHAIN_TRACING_V2"] = "false"  # no key, so skip tracing instead of erroring

from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# Load Data --> Docs --> Divide into Chunks --> Create Embeddings --> Store in Vector DB
# --> Query Vector DB --> Get Relevant Docs --> Pass to LLM
loader = WebBaseLoader("https://docs.smith.langchain.com/tutorials/")
docs = loader.load()

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
chunks = text_splitter.split_documents(docs)

# Run `ollama pull nomic-embed-text` once beforehand
embeddings = OllamaEmbeddings(model="nomic-embed-text")
vectorstore = FAISS.from_documents(documents=chunks, embedding=embeddings)

query = "What is the purpose of the tutorials? and what is the first tutorial about?"

# Direct similarity search (optional sanity check)
results = vectorstore.similarity_search(query)
print(f"Retrieved {len(results)} chunks")

# Chat model: `nomic-embed-text` is an embedding model, so use a real chat model.
# Run `ollama pull llama3.2` once beforehand
llm = ChatOllama(model="llama3.2")

prompt = ChatPromptTemplate.from_template("""
You are a helpful assistant that answers questions based on the provided context:
<context>
{context}
</context>

Question: {input}
""")


def format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)


# Input --> Retriever --> Get Relevant Docs --> Pass to LLM --> Output
retriever = vectorstore.as_retriever()

rag_chain = (
    {"context": retriever | format_docs, "input": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# Get the answer
response = rag_chain.invoke(query)
print(response)
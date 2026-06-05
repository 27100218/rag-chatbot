import streamlit as st
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.tools import tool
from tavily import TavilyClient
import tempfile
import os
import json


def _get_secret(name: str, default: str = "") -> str:
    """Read a secret from Streamlit secrets first, then environment variables."""
    try:
        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass
    return os.environ.get(name, default)


# One or more Gemini keys, comma-separated in a single secret: "key1,key2,key3".
# The app rotates through them to spread out request volume.
API_KEYS = [k.strip() for k in _get_secret("GEMINI_API_KEYS").split(",") if k.strip()]

TAVILY_API_KEY = _get_secret("TAVILY_API_KEY")
if TAVILY_API_KEY:
    os.environ["TAVILY_API_KEY"] = TAVILY_API_KEY

if not API_KEYS:
    st.error(
        "No Gemini API keys found. Add GEMINI_API_KEYS to "
        ".streamlit/secrets.toml or your environment (comma-separated)."
    )
    st.stop()

# Session state for key rotation
if "key_idx" not in st.session_state:
    st.session_state.key_idx = 0
if "requests_count" not in st.session_state:
    st.session_state.requests_count = 0

def get_llm():
    """Get LLM with current API key - called automatically when needed"""
    current_key = API_KEYS[st.session_state.key_idx]
    return ChatGoogleGenerativeAI(
        model="gemini-2.0-flash", 
        temperature=0, 
        api_key=current_key
    )

def rotate_key():
    """Rotate to next API key when limit reached - called after each request"""
    st.session_state.requests_count += 1
    if st.session_state.requests_count >= 190:
        st.session_state.key_idx = (st.session_state.key_idx + 1) % len(API_KEYS)
        st.session_state.requests_count = 0
        print(f"Switched to API key #{st.session_state.key_idx + 1}")

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "rag_mode" not in st.session_state:
    st.session_state.rag_mode = "RAG"
if "embeddings" not in st.session_state:
    st.session_state.embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
if "critic_scores" not in st.session_state:
    st.session_state.critic_scores = {
        "RAG": [], 
        "RAG-Fusion": [], 
        "RAG-Fusion with Routing": []
    }

@tool
def web_search_tool(query: str) -> str:
    """Search the web for current information using Tavily API"""
    try:
        tavily_client = TavilyClient(api_key=TAVILY_API_KEY)
        response = tavily_client.search(query, max_results=3)
        results = [
            f"- {r.get('title', '')}: {r.get('content', '')}" 
            for r in response.get('results', [])
        ]
        return "\n".join(results) if results else "No results found"
    except Exception as e:
        return f"Web search error: {str(e)}"

def format_docs(docs):
    """Format retrieved documents into context string"""
    return "\n\n".join(doc.page_content for doc in docs)

def generate_multiple_queries(original_query, llm):
    """Generate alternative queries for RAG-Fusion - calls LLM once"""
    system_msg = """You are a query generator. Generate 3 alternative versions of the user query for better document retrieval.
Output ONLY a JSON array of 3 strings."""
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_msg), 
        ("user", f"Original query: {original_query}\n\nGenerate 3 alternatives:")
    ])
    chain = prompt | llm | StrOutputParser()
    
    try:
        response = chain.invoke({})
        queries = json.loads(response.strip())
        return queries if isinstance(queries, list) else [original_query]
    except:
        return [original_query]

def reciprocal_rank_fusion(results_list, k=60):
    """Fuse results from multiple queries using RRF algorithm"""
    fused_scores = {}
    for results in results_list:
        for rank, doc in enumerate(results):
            doc_str = doc.page_content
            if doc_str not in fused_scores:
                fused_scores[doc_str] = 0
            fused_scores[doc_str] += 1 / (rank + k)
    
    reranked = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)
    return [{"content": doc, "score": score} for doc, score in reranked[:5]]

def build_rag_chain(mode, vectorstore, llm):
    """Build RAG chain based on selected mode - LLM passed in"""
    system_msg = """You are an intelligent assistant. Answer questions accurately based on the provided context.

Guidelines:
- Use information from the context
- If context is insufficient, state that clearly
- Be precise and concise
- Do not fabricate information

Context:
{context}"""

    user_msg = "Question: {question}\n\nAnswer:"
    prompt = ChatPromptTemplate.from_messages([("system", system_msg), ("user", user_msg)])
    
    if mode == "RAG":
        retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
        chain = (
            {"context": retriever | format_docs, "question": RunnablePassthrough()}
            | prompt | llm | StrOutputParser()
        )
        return chain
        
    elif mode == "RAG-Fusion":
        def rag_fusion_retriever(query):
            queries = generate_multiple_queries(query, llm)
            all_results = [vectorstore.similarity_search(q, k=5) for q in queries]
            fused = reciprocal_rank_fusion(all_results)
            return "\n\n".join([item["content"] for item in fused])
        
        chain = (
            {"context": rag_fusion_retriever, "question": RunnablePassthrough()}
            | prompt | llm | StrOutputParser()
        )
        return chain
        
    else:
        return build_routed_chain(vectorstore, llm)

def build_routed_chain(vectorstore, llm):
    """Build chain with dynamic routing - LLM passed in"""
    router_system = """You are a query router. Analyze the query and select ONE chain:
- summarization: For summary requests
- code_generation: For code generation requests
- web_search: For current web information
- rag: For document questions

Output ONLY the chain name."""
    
    router_prompt = ChatPromptTemplate.from_messages([
        ("system", router_system), 
        ("user", "{question}")
    ])
    router_chain = router_prompt | llm | StrOutputParser()
    
    sum_system = """You are a summarization expert. Summarize the context concisely.

Context:
{context}"""
    
    code_system = """You are a code generation expert. Generate code based on the request.

Context:
{context}"""
    
    sum_prompt = ChatPromptTemplate.from_messages([("system", sum_system), ("user", "{question}")])
    code_prompt = ChatPromptTemplate.from_messages([("system", code_system), ("user", "{question}")])
    
    retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
    
    def route_and_execute(query):
        route = router_chain.invoke({"question": query}).strip().lower()
        
        if "summarization" in route:
            context = format_docs(retriever.invoke(query))
            chain = sum_prompt | llm | StrOutputParser()
            return chain.invoke({"context": context, "question": query})
            
        elif "code" in route:
            context = format_docs(retriever.invoke(query))
            chain = code_prompt | llm | StrOutputParser()
            return chain.invoke({"context": context, "question": query})
            
        elif "web" in route:
            return web_search_tool.invoke({"query": query})
            
        else:
            context = format_docs(retriever.invoke(query))
            rag_system = """You are an intelligent assistant. Answer based on context.

Context:
{context}"""
            rag_prompt = ChatPromptTemplate.from_messages([("system", rag_system), ("user", "{question}")])
            chain = rag_prompt | llm | StrOutputParser()
            return chain.invoke({"context": context, "question": query})
    
    return route_and_execute

def evaluate_with_critic(query, response, mode, llm):
    """Evaluate response quality - calls LLM once, prints to terminal"""
    critic_system = """You are an evaluation critic. Rate the response quality from 0-100.
Consider: relevance, accuracy, completeness, clarity.
Output ONLY a number."""
    
    critic_prompt = ChatPromptTemplate.from_messages([
        ("system", critic_system), 
        ("user", f"Query: {query}\n\nResponse: {response}\n\nScore:")
    ])
    critic_chain = critic_prompt | llm | StrOutputParser()
    
    try:
        score_str = critic_chain.invoke({}).strip()
        score = float(score_str)
        st.session_state.critic_scores[mode].append(score)
        print(f"[CRITIC] Mode: {mode} | Score: {score:.2f}")
        return score
    except Exception as e:
        print(f"[CRITIC ERROR] {e}")
        return None

st.title("RAG Chatbot")

with st.sidebar:
    st.header("Settings")
    
    rag_mode = st.selectbox(
        "RAG Mode", 
        ["RAG", "RAG-Fusion", "RAG-Fusion with Routing"]
    )
    if rag_mode != st.session_state.rag_mode:
        st.session_state.rag_mode = rag_mode
    
    uploaded_file = st.file_uploader("Upload PDF", type="pdf")
    if uploaded_file:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name
        
        loader = PyPDFLoader(tmp_path)
        docs = loader.load()
        
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, 
            chunk_overlap=200
        )
        chunks = splitter.split_documents(docs)
        
        st.session_state.vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=st.session_state.embeddings,
            collection_name="rag_docs"
        )
        
        os.unlink(tmp_path)
        st.success(f"PDF loaded: {len(chunks)} chunks")
    
    if st.button("Show Critic Scores"):
        st.write("### Average Scores")
        for mode, scores in st.session_state.critic_scores.items():
            if scores:
                avg = sum(scores) / len(scores)
                st.write(f"**{mode}**: {avg:.2f} (n={len(scores)})")
            else:
                st.write(f"**{mode}**: No scores yet")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Ask a question"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    
    with st.chat_message("assistant"):
        if st.session_state.vectorstore is None:
            response = "Please upload a PDF document first."
            st.markdown(response)
        else:
            llm = get_llm()
            rotate_key()
            
            chain = build_rag_chain(
                st.session_state.rag_mode, 
                st.session_state.vectorstore, 
                llm
            )
            
            try:
                if callable(chain):
                    response = chain(prompt)
                else:
                    response = chain.invoke(prompt)
                
                st.markdown(response)
                
                rotate_key()
                evaluate_with_critic(prompt, response, st.session_state.rag_mode, llm)
                
            except Exception as e:
                response = f"Error: {str(e)}"
                st.markdown(response)
    
    st.session_state.messages.append({"role": "assistant", "content": response})

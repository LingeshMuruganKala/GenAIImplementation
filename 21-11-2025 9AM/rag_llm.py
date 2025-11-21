import os
import sqlite3
import httpx
import numpy as np
import faiss
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

# --- ENV SETUP ---
client = httpx.Client(verify=False, timeout=30.0)
llm = ChatOpenAI(
    base_url="https://genailab.tcs.in",
    model="azure_ai/genailab-maas-DeepSeek-V3-0324",
    api_key=os.environ.get("GENAILAB_API_KEY", "sk-sKLNttTxMZzH061NtgXR7w"),
    http_client=client
)
embedding_model = OpenAIEmbeddings(
    base_url="https://genailab.tcs.in",
    model="azure/genailab-maas-text-embedding-3-large",
    api_key=os.environ.get("GENAILAB_API_KEY", "sk-sKLNttTxMZzH061NtgXR7w"),
    http_client=client
)

# --- DATA LOAD ---
BASE_DB = os.path.join(os.path.dirname(__file__), "insagents.db")
VECTOR_DB_PATH = os.path.join(os.path.dirname(__file__), "agents_faiss.index")

def get_agents():
    conn = sqlite3.connect(BASE_DB)
    cur = conn.cursor()
    cur.execute('SELECT AgentId, AgentName, Region, TargetCount, Financialyear, Quarter, CreatedDate FROM InsAgentProfileDetails')
    rows = cur.fetchall()
    conn.close()
    agents = [
        {
            'AgentId': r[0],
            'AgentName': r[1],
            'Region': r[2],
            'TargetCount': r[3],
            'Financialyear': r[4],
            'Quarter': r[5],
            'CreatedDate': r[6]
        } for r in rows
    ]
    return agents

def agent_to_text(agent):
    return f"AgentId: {agent['AgentId']}, Name: {agent['AgentName']}, Region: {agent['Region']}, Target: {agent['TargetCount']}, Year: {agent['Financialyear']}, Quarter: {agent['Quarter']}"

def build_faiss_index():
    agents = get_agents()
    texts = [agent_to_text(a) for a in agents]
    embeddings = embedding_model.embed_documents(texts)
    embeddings_np = np.array(embeddings, dtype="float32")
    index = faiss.IndexFlatL2(embeddings_np.shape[1])
    index.add(embeddings_np)
    return index, agents

def rag_query(user_query, k=5):
    index, agents = build_faiss_index()
    query_emb = np.array(embedding_model.embed_query(user_query), dtype="float32").reshape(1, -1)
    D, I = index.search(query_emb, k)
    top_agents = [agents[i] for i in I[0] if i < len(agents)]
    context = "\n".join([agent_to_text(a) for a in top_agents])
    prompt = f"""You are a helpful assistant. Here is a dataset:\n{context}\n\nAnswer the following user question using ONLY the data above.\nIf no matching records are found, say so politely.\n\nUser question:\n{user_query}\n"""
    response = llm.invoke(prompt)
    return response.content.strip()

# --- Example Usage ---
if __name__ == "__main__":
    print(rag_query("Show me agents from North region"))

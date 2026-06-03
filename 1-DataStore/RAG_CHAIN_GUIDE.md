# RAG Chain Implementation Guide (LangChain 1.x with LCEL)

This guide shows how to implement RAG chains using LCEL (LangChain Expression Language) which works with LangChain 1.x without version conflicts.

---

## Prerequisites

Make sure you have these cells already working in your notebook:
- `load_dotenv()` 
- `embeddings = OpenAIEmbeddings()`
- `vector_store` created with ChromaDB
- `llm = ChatOpenAI(model='gpt-3.5-turbo')`

---

## Cell 1: Imports

```python
## Modern RAG Chain using LCEL (LangChain Expression Language)
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableParallel
```

---

## Cell 2: Create Retriever

```python
## Convert vector store to retriever
retriever = vector_store.as_retriever(search_kwargs={"k": 3})
retriever
```

---

## Cell 3: Create Prompt Template

```python
## Create a prompt template
system_prompt = """You are an assistant for question-answering tasks. 
Use the following pieces of retrieved context to answer the question. 
If you don't know the answer, just say that you don't know. 
Use three sentences maximum and keep the answer concise.

Context: {context}

Question: {question}
"""

prompt = ChatPromptTemplate.from_template(system_prompt)
prompt
```

---

## Cell 4: Format Docs Function

```python
## Format the output documents for the prompt
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)
```

---

## Cell 5: Build RAG Chain

```python
## Build the RAG chain using LCEL
rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

rag_chain
```

**How it works:**
1. `retriever | format_docs` - fetches relevant docs and formats them as a string
2. `RunnablePassthrough()` - passes the question through unchanged
3. `prompt` - fills in the template with context and question
4. `llm` - sends to the LLM
5. `StrOutputParser()` - extracts the string response

---

## Cell 6: Test RAG Chain

```python
## Test the RAG chain
response = rag_chain.invoke("What is Deep Learning?")
print(response)
```

---

## Cell 7: Query Function with Sources

```python
## Query function that also returns source documents
def query_rag(question):
    print(f"Question: {question}")
    print("-" * 50)
    
    # Get answer
    answer = rag_chain.invoke(question)
    print(f"Answer: {answer}")
    
    # Get source documents separately
    docs = retriever.invoke(question)
    print("\nSource Documents:")
    for i, doc in enumerate(docs):
        print(f"\n--- Source {i+1} ---")
        print(doc.page_content[:200] + "...")
    
    return answer
```

---

## Cell 8: Test Multiple Queries

```python
## Test queries
test_questions = [
    "What are the three types of machine learning?",
    "What is deep learning and how does it relate to neural networks?",
    "What are CNNs best used for?"
]

for question in test_questions:
    query_rag(question)
    print("\n" + "="*80 + "\n")
```

---

## Advanced: Add New Documents to Vector Store

```python
## Add new documents to the existing vector store
new_document = """
Reinforcement Learning in Detail

Reinforcement learning (RL) is a type of machine learning where an agent learns to make 
decisions by interacting with an environment. The agent receives rewards or penalties 
based on its actions and learns to maximize cumulative reward over time. Key concepts 
in RL include: states, actions, rewards, policies, and value functions. Popular RL 
algorithms include Q-learning, Deep Q-Networks (DQN), Policy Gradient methods, and 
Actor-Critic methods. RL has been successfully applied to game playing (like AlphaGo), 
robotics, and autonomous systems.
"""

from langchain_core.documents import Document

new_doc = Document(
    page_content=new_document,
    metadata={"source": "manual_addition", "topic": "reinforcement_learning"}
)

## Split the document
new_chunks = text_splitter.split_documents([new_doc])

## Add to vector store
vector_store.add_documents(new_chunks)

print(f"Added {len(new_chunks)} new chunks to the vector store")
print(f"Total vectors now: {vector_store._collection.count()}")
```

---

## Advanced: Conversational RAG with Memory

**Note:** `create_history_aware_retriever` from LangChain 0.2.x is NOT available in 1.x. Use this LCEL approach instead.

### Step 1: Imports
```python
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
```

### Step 2: Create Question Reformulation Chain
This reformulates follow-up questions (like "What are its types?") into standalone questions.

```python
contextualize_prompt = ChatPromptTemplate.from_messages([
    ("system", "Given chat history and a question, reformulate it as a standalone question. Don't answer, just reformulate."),
    MessagesPlaceholder("chat_history"),
    ("human", "{question}")
])

reformulate_chain = contextualize_prompt | llm | StrOutputParser()
```

### Step 3: Build Conversational RAG Function
```python
chat_history = []

def conversational_rag(question):
    # Reformulate if there's history
    if chat_history:
        standalone_q = reformulate_chain.invoke({
            "chat_history": chat_history,
            "question": question
        })
    else:
        standalone_q = question
    
    # Get answer using your existing rag_chain_with_sources
    result = rag_chain_with_sources.invoke(standalone_q)
    
    # Update history
    chat_history.append(HumanMessage(content=question))
    chat_history.append(AIMessage(content=result["answer"]))
    
    return result
```

### Step 4: Test It
```python
# First question
result1 = conversational_rag("What is machine learning?")
print(f"Q: What is machine learning?")
print(f"A: {result1['answer']}")

# Follow-up - "its" refers to ML from previous question
result2 = conversational_rag("What are its main types?")
print(f"\nQ: What are its main types?")
print(f"A: {result2['answer']}")
```

### How It Works
```
User: "What are its main types?"
            │
            ▼
┌─────────────────────────────────┐
│ reformulate_chain               │
│ + chat_history                  │
│ = "What are the main types of   │
│    machine learning?"           │
└─────────────────────────────────┘
            │
            ▼
┌─────────────────────────────────┐
│ rag_chain_with_sources          │
│ (retriever + llm)               │
└─────────────────────────────────┘
            │
            ▼
        Answer + Sources
```

---

## Using GROQ LLM Instead of OpenAI

```python
from langchain_groq import ChatGroq

## Option 1: Direct initialization
llm_groq = ChatGroq(
    model="gemma2-9b-it",
    api_key=os.getenv("GROQ_API_KEY")
)

## Option 2: Using init_chat_model
from langchain.chat_models.base import init_chat_model
llm_groq = init_chat_model("groq:gemma2-9b-it")

## Rebuild RAG chain with GROQ
rag_chain_groq = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm_groq
    | StrOutputParser()
)

response = rag_chain_groq.invoke("What is NLP?")
print(response)
```

---

## Understanding Similarity Scores

ChromaDB default uses L2 distance (Euclidean distance):
- **Lower scores = MORE similar** (closer in vector space)
- Score of 0 = identical vectors
- Typical range: 0 to 2 (but can be higher)

```python
## Get results with scores
results_with_scores = vector_store.similarity_search_with_score(query, k=3)

for doc, score in results_with_scores:
    print(f"Score: {score:.4f}")
    print(f"Content: {doc.page_content[:100]}...")
    print()
```

---

## LCEL vs Old Chains Comparison

| Old Way (LangChain 0.2.x) | New Way (LCEL - LangChain 1.x) |
|---------------------------|--------------------------------|
| `from langchain.chains import create_retrieval_chain` | `from langchain_core.runnables import RunnablePassthrough` |
| `from langchain.chains.combine_documents import create_stuff_documents_chain` | Built into the chain with `\|` operator |
| `rag_chain = create_retrieval_chain(retriever, document_chain)` | `rag_chain = ({"context": retriever \| format_docs, "question": RunnablePassthrough()} \| prompt \| llm \| StrOutputParser())` |

**Why LCEL is better:**
- Future-proof (current standard)
- More flexible composition
- Better debugging (step-by-step visibility)
- Built-in streaming support
- Cleaner, more Pythonic syntax

---

## Quick Reference

```python
# Minimal RAG chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

retriever = vector_store.as_retriever(search_kwargs={"k": 3})

prompt = ChatPromptTemplate.from_template("""Context: {context}
Question: {question}
Answer:""")

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# Use it
response = rag_chain.invoke("Your question here")
```

# views.py
import os
import numpy as np
import faiss
import PyPDF2

from rest_framework.decorators import api_view
from rest_framework.response import Response
from rest_framework import status

from sentence_transformers import SentenceTransformer
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter


# =====================================================
# GLOBAL MODELS (LOAD ONCE)
# =====================================================

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model="llama-3.3-70b-versatile"
)

parser = StrOutputParser()

faiss_index = None
stored_chunks = []


# =====================================================
# HELPERS
# =====================================================

def validate_pdf(request):
    pdf = request.FILES.get("pdf")
    if not pdf or not pdf.name.endswith(".pdf"):
        return None
    return pdf


def read_pdf(file):
    reader = PyPDF2.PdfReader(file)
    return " ".join([page.extract_text() or "" for page in reader.pages])


def chunk_text(text, size=1200, overlap=200):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size,
        chunk_overlap=overlap
    )
    return splitter.split_text(text)


# =====================================================
# API 1: PDF SUMMARY (LLM)
# =====================================================

@api_view(["POST"])
def pdf_summary_llm(request):
    pdf = validate_pdf(request)
    if not pdf:
        return Response({"error": "Invalid PDF"}, status=400)

    text = read_pdf(pdf)
    chunks = chunk_text(text)

    prompt = PromptTemplate(
        input_variables=["text"],
        template="Summarize the following text clearly:\n{text}"
    )

    chain = prompt | llm | parser

    chunk_summaries = [chain.invoke({"text": c}) for c in chunks]
    final_summary = chain.invoke({"text": " ".join(chunk_summaries)})

    return Response({"summary": final_summary}, status=200)


# =====================================================
# API 2: BUILD FAISS INDEX
# =====================================================

@api_view(["POST"])
def build_faiss_index(request):
    global faiss_index, stored_chunks

    pdf = validate_pdf(request)
    if not pdf:
        return Response({"error": "Invalid PDF"}, status=400)

    text = read_pdf(pdf)
    chunks = chunk_text(text, size=800, overlap=100)

    embeddings = embedding_model.encode(chunks)
    dim = embeddings.shape[1]

    faiss_index = faiss.IndexFlatL2(dim)
    faiss_index.add(np.array(embeddings))

    stored_chunks = chunks

    return Response({
        "message": "FAISS index built successfully",
        "total_chunks": len(chunks)
    })


# =====================================================
# API 3: SEMANTIC SEARCH
# =====================================================

@api_view(["POST"])
def semantic_search(request):
    query = request.data.get("query")

    if not query:
        return Response({"error": "Query required"}, status=400)

    if faiss_index is None:
        return Response({"error": "FAISS index not built"}, status=400)

    query_embedding = embedding_model.encode([query])
    _, indices = faiss_index.search(query_embedding, k=3)

    results = [stored_chunks[i] for i in indices[0]]

    return Response({
        "query": query,
        "results": results
    })


# =====================================================
# API 4: RAG QUESTION ANSWERING
# =====================================================

@api_view(["POST"])
def rag_qa(request):
    query = request.data.get("query")

    if not query:
        return Response({"error": "Query required"}, status=400)

    if faiss_index is None:
        return Response({"error": "FAISS index not built"}, status=400)

    query_embedding = embedding_model.encode([query])
    _, indices = faiss_index.search(query_embedding, k=3)

    context_chunks = [stored_chunks[i] for i in indices[0]]
    context = " ".join(context_chunks)

    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template="""
        Use the context below to answer the question.

        Context:
        {context}

        Question:
        {question}

        Answer:
        """
    )

    chain = prompt | llm | parser

    answer = chain.invoke({
        "context": context,
        "question": query
    })

    return Response({
        "query": query,
        "answer": answer,
        "context_used": context_chunks
    })


# =====================================================
# API 5: INSIGHT EXTRACTION
# =====================================================

@api_view(["POST"])
def extract_insights(request):
    text = request.data.get("text")

    if not text:
        return Response({"error": "Text required"}, status=400)

    prompt = PromptTemplate(
        input_variables=["text"],
        template="""
        Extract:
        - Key findings
        - Methods
        - Metrics
        - Limitations

        Text:
        {text}
        """
    )

    chain = prompt | llm | parser

    insights = chain.invoke({"text": text})

    return Response({"insights": insights})

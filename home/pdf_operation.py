from rest_framework.decorators import api_view
from rest_framework.response import Response
from rest_framework import status
from django.shortcuts import render
from PyPDF2 import PdfReader
from sentence_transformers import SentenceTransformer
from transformers import pipeline
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter

import os
import PyPDF2
import faiss
import numpy as np

def validate_pdf(request):
    pdf = request.FILES.get('pdf')
    if not pdf or not pdf.name.endswith('.pdf'):
        return None
    return pdf

def read_pdf(file):
    reader = PyPDF2.PdfReader(file)
    return " ".join([page.extract_text() or "" for page in reader.pages])


@api_view(['POST'])
def pdf_length(request):
    pdf_file = validate_pdf(request)
    if not pdf_file:
        return Response(
            {"error": "Please upload a valid PDF"},
            status=status.HTTP_400_BAD_REQUEST
        )
    reader = PdfReader(pdf_file)
    return Response(
        {"total_pages": len(reader.pages)},
        status=status.HTTP_200_OK
    )


@api_view(['POST'])
def metadata(request):
    pdf_file = validate_pdf(request)
    if not pdf_file:
        return Response(
            {"error": "Please upload a valid PDF"},
            status=status.HTTP_400_BAD_REQUEST
        )

    reader = PdfReader(pdf_file)
    return Response(
        {"metadata": reader.metadata},
        status=status.HTTP_200_OK
    )


@api_view(['POST'])
def readdata(request):
    pdf_file = validate_pdf(request)
    if not pdf_file:
        return Response(
            {"error": "Please upload a valid PDF"},
            status=status.HTTP_400_BAD_REQUEST
        )

    text = read_pdf(pdf_file)

    return Response(
        {
            "Pdf Data": text,
        },
        status=status.HTTP_200_OK
    )

@api_view(['POST'])
def pdf_summary(request):
    print('summary called')
    pdf_file=validate_pdf(request)
    if not pdf_file:
        return Response(
            {"error": "Invalid PDF"},
            status=status.HTTP_400_BAD_REQUEST
    )
    text = read_pdf(pdf_file)
    summary= summarize_text(text)
    return Response(
        {"summary": summary},
        status=status.HTTP_200_OK
    )

def summarize_text(text):
    spiltters = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=200
    )
    chunk=spiltters.split_text(text)

    #Please add your api key connection here
    llm = ChatGroq(
        api_key=os.getenv("GROQ_API_KEY"),
        model="llama-3.3-70b-versatile"
    )
    #print(chunk)
    prompt = PromptTemplate(
        input_variables=["text"],
        template="Summarize the following text clearly: \n {text}"
    )
    chain = prompt | llm | StrOutputParser()
    summaries =[chain.invoke({"text":chunk}) for chunk in chunk]

    final_summary = chain.invoke(
        {"text": "".join(summaries)}
    )
    return final_summary

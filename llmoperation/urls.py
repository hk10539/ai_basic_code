from django.urls import path
from . import views

urlpatterns = [
    path('api/pdf/summary/', views.pdf_summary_llm),
    path('api/faiss/build/', views.build_faiss_index),
    path('api/faiss/search/', views.semantic_search),
    path('api/rag/qa/', views.rag_qa),
    path('api/insights/', views.extract_insights),
]


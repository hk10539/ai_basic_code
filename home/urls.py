from django.urls import path
from . import pdf_operation

urlpatterns = [
    path('api/pdf_length/', pdf_operation.pdf_length, name='pdf_length'),
    path('api/metadata/', pdf_operation.metadata, name='metadata'),
    path('api/readdata/', pdf_operation.readdata, name='readdata'),
    path('api/pdf_summary/', pdf_operation.pdf_summary, name='pdf_summary'),
]
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rest_framework.decorators import api_view
from rest_framework.response import Response
from rest_framework import status

@api_view(['POST'])
def chunk_text(request):
    text=request.data.get("text")
    spiltters = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )
    return Response(
        {"total_pages": spiltters.split_text(text)},
        status=status.HTTP_200_OK
    )
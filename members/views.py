from langchain_text_splitters import RecursiveCharacterTextSplitter
from rest_framework.decorators import api_view
from rest_framework.response import Response
from rest_framework import status

@api_view(['GET'])
def sum(request):
    a=5+3
    return Response(
        {"value": a},
        status=status.HTTP_200_OK
    )
import os
import sys
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma

load_dotenv()

CAMINHO_PDF = "dados/documento.pdf"
DIRETORIO_BANCO = "./banco_vetorial"


def criar_base_vetorial():
    if not os.getenv("GOOGLE_API_KEY"):
        print("Erro: GOOGLE_API_KEY não encontrada. Configure no arquivo .env ou no ambiente.")
        sys.exit(1)

    if not os.path.exists(CAMINHO_PDF):
        print(f"Erro: Arquivo '{CAMINHO_PDF}' não encontrado. Coloque um PDF na pasta dados/.")
        sys.exit(1)

    print("1. Carregando o documento PDF...")
    loader = PyPDFLoader(CAMINHO_PDF)
    documentos = loader.load()
    print(f"   Páginas carregadas: {len(documentos)}")

    print("2. Dividindo o texto em chunks...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )
    chunks = text_splitter.split_documents(documentos)
    print(f"   Total de chunks gerados: {len(chunks)}")

    print("3. Gerando embeddings e salvando no ChromaDB...")
    embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")

    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=DIRETORIO_BANCO,
    )
    print(f"Base vetorial criada com sucesso em '{DIRETORIO_BANCO}'!")


if __name__ == "__main__":
    criar_base_vetorial()

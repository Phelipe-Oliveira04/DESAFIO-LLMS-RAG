import os
import sys
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

load_dotenv()

DIRETORIO_BANCO = "./banco_vetorial"


def iniciar_rag():
    if not os.getenv("GOOGLE_API_KEY"):
        print("Erro: GOOGLE_API_KEY não encontrada. Configure no arquivo .env ou no ambiente.")
        sys.exit(1)

    if not os.path.exists(DIRETORIO_BANCO):
        print(f"Erro: Banco vetorial '{DIRETORIO_BANCO}' não encontrado. Execute 'python ingestao.py' primeiro.")
        sys.exit(1)

    embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
    vectorstore = Chroma(
        persist_directory=DIRETORIO_BANCO,
        embedding_function=embeddings,
    )

    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

    template = """Você é um assistente acadêmico preciso.
Responda à pergunta do usuário utilizando APENAS o contexto fornecido abaixo.
Se a resposta não estiver no contexto, diga exatamente: "Não encontrei essa informação no documento fornecido."
Não invente informações.

Contexto:
{context}

Pergunta: {question}
"""
    prompt = ChatPromptTemplate.from_template(template)

    def formatar_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    rag_chain = (
        {"context": retriever | formatar_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    print("\n=== Sistema RAG Iniciado (Digite 'sair' para encerrar) ===")
    while True:
        pergunta = input("\nSua pergunta: ").strip()
        if not pergunta:
            continue
        if pergunta.lower() == "sair":
            break

        print("\nBuscando no documento e gerando resposta...")
        resposta = rag_chain.invoke(pergunta)
        print(f"\nResposta:\n{resposta}")

        docs_recuperados = retriever.invoke(pergunta)
        paginas = sorted({doc.metadata.get("page", 0) + 1 for doc in docs_recuperados})
        print(f"\n[Fontes consultadas: Páginas {paginas}]")


if __name__ == "__main__":
    iniciar_rag()

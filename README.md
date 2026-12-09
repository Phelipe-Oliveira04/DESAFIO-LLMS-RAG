# Sistema RAG com LangChain, ChromaDB e Gemini

Projeto acadêmico de **Retrieval-Augmented Generation (RAG)** em Python para consulta a documentos PDF com redução de alucinações e citação de páginas de origem.

## Arquitetura

1. **Ingestão (`ingestao.py`):** Carrega o PDF, divide em *chunks* (`1000` caracteres com `200` de sobreposição), gera *embeddings* com `models/text-embedding-004` e salva no **ChromaDB**.
2. **Consulta e Geração (`app.py`):** Recupera os `k=3` trechos mais relevantes via similaridade vetorial e envia ao **Gemini (`gemini-2.5-flash`)** com `temperature=0` restrito ao contexto recuperado.

## Como executar

1. Clone o repositório e entre na pasta:
   ```bash
   git clone <url-do-seu-repositorio>
   cd trabalho_rag
   ```

2. Crie e ative um ambiente virtual (opcional, recomendado):
   ```bash
   python -m venv .venv
   # Linux/macOS:
   source .venv/bin/activate
   # Windows:
   .venv\Scripts\activate
   ```

3. Instale as dependências:
   ```bash
   pip install -r requirements.txt
   ```

4. Configure a chave da API:
   Copie `.env.example` para `.env` e insira sua `GOOGLE_API_KEY`.

5. Coloque um arquivo PDF em `dados/documento.pdf` e execute:
   ```bash
   python ingestao.py
   python app.py
   ```

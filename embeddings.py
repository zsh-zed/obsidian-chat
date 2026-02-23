from langchain_core.embeddings import (  # interface base do LangChain para embeddings
    Embeddings,
)
from sentence_transformers import (  # modelo local que roda na nossa máquina
    SentenceTransformer,
)


# herda de Embeddings para ser compatível com FAISS e outros componentes do LangChain
class LocalEmbeddings(Embeddings):

    def __init__(self, model_name: str):
        # carrega o modelo localmente — na primeira vez baixa da HuggingFace,
        # nas próximas usa o cache em ~/.cache/huggingface/
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        # chamado durante a indexação — transforma cada chunk do Obsidian em um vetor de 384 números
        # normalize_embeddings=True garante que todos os vetores tenham o mesmo comprimento (norma 1),
        # o que melhora a precisão na comparação de similaridade
        return self.model.encode(texts, normalize_embeddings=True).tolist()

    def embed_query(self, text: str) -> list[float]:
        # chamado em cada pergunta do usuário — transforma a query em vetor
        # para comparar com os vetores dos chunks no FAISS e achar os mais próximos semanticamente
        return self.model.encode(text, normalize_embeddings=True).tolist()

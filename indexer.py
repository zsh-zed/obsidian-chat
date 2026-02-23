import os

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import EMBEDDING_MODEL, IGNORE_PATTERNS, OBSIDIAN_PATH, VECTORSTORE_PATH
from embeddings import LocalEmbeddings


def load_documents():

    loader = DirectoryLoader(
        path=OBSIDIAN_PATH,
        glob="**/*.md",  # ** → qualquer subpasta (recursivo) / *.md → qualquer arquivo markdown
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
        exclude=IGNORE_PATTERNS,
        show_progress=True,
        silent_errors=True,
    )

    documents = loader.load()

    print(f"📂 {len(documents)} arquivos carregados")

    return documents


def split_documents(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
    )

    chunks = splitter.split_documents(documents=documents)

    print(f"✂️  {len(chunks)} chunks criados")
    return chunks


def build_vectorstore(chunks):

    embeddings = LocalEmbeddings(EMBEDDING_MODEL)

    if os.path.exists(VECTORSTORE_PATH):
        print("carregado vectorstore do disco...")
        return FAISS.load_local(
            VECTORSTORE_PATH,
            embeddings,
            allow_dangerous_deserialization=True,
        )

    vectorstore = FAISS.from_documents(
        chunks,
        embeddings,
    )

    vectorstore.save_local(VECTORSTORE_PATH)
    print(f"💾 VectorStore salvo em: {VECTORSTORE_PATH}/")

    return vectorstore


def get_retriever():

    documents = load_documents()
    chunks = split_documents(documents)
    vs = build_vectorstore(chunks)
    retriever = vs.as_retriever(search_kwargs={"k": 4})

    print("✅ Retriever pronto!\n")
    return retriever

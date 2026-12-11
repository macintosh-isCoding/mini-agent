import time
import uuid
from pathlib import Path

from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

from load_corpus import load_corpus
from chuncking import chuncking
from embeddings import creer_embeddings

CHEMIN_QDRANT = Path(__file__).resolve().parent.parent / "qdrant_data"
NOM_COLLECTION = "novameca"
DIMENSION = 1024  # taille des vecteurs produits par bge-m3


def identifiant_point(chunk_id: str) -> str:
    """Qdrant exige un entier ou un UUID : on fabrique un UUID stable à partir du chunk_id."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def indexer() -> None:
    """(Re)crée la collection et y range tous les chunks du corpus."""
    client = QdrantClient(path=str(CHEMIN_QDRANT))

    if client.collection_exists(NOM_COLLECTION):
        client.delete_collection(NOM_COLLECTION)
    client.create_collection(
        collection_name=NOM_COLLECTION,
        vectors_config=VectorParams(size=DIMENSION, distance=Distance.COSINE),
    )

    base = QdrantVectorStore(
        client=client,
        collection_name=NOM_COLLECTION,
        embedding=creer_embeddings(),
    )

    chunks = chuncking(load_corpus())
    ids = [identifiant_point(c.metadata["chunk_id"]) for c in chunks]

    debut = time.perf_counter()
    base.add_documents(chunks, ids=ids)
    duree = time.perf_counter() - debut

    print(f"{len(chunks)} chunks indexés dans la collection « {NOM_COLLECTION} » en {duree:.1f} s")
    print(f"Nombre de points dans Qdrant : {client.count(NOM_COLLECTION).count}")
    client.close()


if __name__ == "__main__":
    indexer()
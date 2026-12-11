from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient, models

from embeddings import creer_embeddings
from indexation import CHEMIN_QDRANT, NOM_COLLECTION

DROITS = {
    "client": ["public"],
    "technicien": ["public", "interne"],
    "direction": ["public", "interne", "confidentiel"],
}


def construire_filtre(role: str) -> models.Filter:
    """Seulement les documents en vigueur ET autorisés pour ce rôle."""
    return models.Filter(
        must=[
            models.FieldCondition(
                key="metadata.statut",
                match=models.MatchValue(value="en_vigueur"),
            ),
            models.FieldCondition(
                key="metadata.confidentialite",
                match=models.MatchAny(any=DROITS[role]),
            ),
        ]
    )


def ouvrir_base() -> QdrantVectorStore:
    """Se connecte à la collection existante (créée par indexation.py)."""
    client = QdrantClient(path=str(CHEMIN_QDRANT))
    return QdrantVectorStore(
        client=client,
        collection_name=NOM_COLLECTION,
        embedding=creer_embeddings(),
    )


def rechercher(base: QdrantVectorStore, question: str, role: str, k: int = 4) -> list[tuple[Document, float]]:
    """Renvoie les k chunks les plus proches de la question, parmi ceux que le rôle peut voir."""
    if role not in DROITS:
        raise ValueError(f"Rôle inconnu : {role}")
    return base.similarity_search_with_score(question, k=k, filter=construire_filtre(role))


if __name__ == "__main__":
    base = ouvrir_base()

    tests = [
        ("technicien", "Avec quelle force faut-il visser le carter du RX-200 ?"),
        ("technicien", "Quel est le prix de vente prévu du RX-600 ?"),
        ("direction", "Quel est le prix de vente prévu du RX-600 ?"),
        ("client", "Combien d'huile faut-il pour vidanger un RX-400 ?"),
    ]

    for role, question in tests:
        print(f"[{role}] {question}")
        for doc, score in rechercher(base, question, role, k=3):
            m = doc.metadata
            print(f"   {score:.3f}  {m['chunk_id']:<24} {m['confidentialite']:<13} {m['statut']}")
        print()

    base.client.close()
"""Étape 5 : reclasser les chunks avec un cross-encoder (reranking)."""
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

NOM_RERANKER = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"


def creer_reranker() -> CrossEncoder:
    """Charge le modèle de reranking (téléchargé une seule fois, puis gardé en cache)."""
    return CrossEncoder(NOM_RERANKER)


def reranker(modele: CrossEncoder, question: str, resultats: list[tuple[Document, float]],
             k: int = 4) -> list[tuple[Document, float]]:
    """Note chaque paire (question, chunk) avec le cross-encoder et garde les k meilleurs."""
    if not resultats:
        return []
    documents = [doc for doc, _score in resultats]
    paires = [(question, doc.page_content) for doc in documents]
    scores = modele.predict(paires)
    reclasses = sorted(zip(documents, scores), key=lambda paire: paire[1], reverse=True)
    return [(doc, float(score)) for doc, score in reclasses[:k]]


if __name__ == "__main__":
    from recherche import ouvrir_base, rechercher

    base = ouvrir_base()
    modele = creer_reranker()

    tests = [
        ("technicien", "Quelle température ne faut-il pas dépasser en chauffant un roulement ?"),
        ("technicien", "Quel couple appliquer sur l'écrou de l'arbre de sortie du RX-400 ?"),
        ("technicien", "Qui décide du sort d'une pièce dont le défaut peut réduire sa durée de vie ?"),
        ("technicien", "Quel est le prix de vente prévu du RX-600 ?"),
    ]

    for role, question in tests:
        candidats = rechercher(base, question, role, k=20)
        print(f"[{role}] {question}")
        print("  Sans reranking (top 4 de Qdrant) :")
        for doc, score in candidats[:4]:
            print(f"     {score:.3f}  {doc.metadata['chunk_id']}")
        print("  Avec reranking (20 candidats -> top 4) :")
        for doc, score in reranker(modele, question, candidats, k=4):
            print(f"     {score:.3f}  {doc.metadata['chunk_id']}")
        print()

    base.client.close()

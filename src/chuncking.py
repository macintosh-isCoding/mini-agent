from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from load_corpus import load_corpus

TAILLE_MAX = 1000
OVERLAP = 150

decoupeur_titres = MarkdownHeaderTextSplitter(
    headers_to_split_on=[("#", "titre_h1"), ("##", "section")],
)
decoupeur_taille = RecursiveCharacterTextSplitter(
    chunk_size=TAILLE_MAX,
    chunk_overlap=OVERLAP,
)

def chuncking(documents: list[Document]) -> list[Document]:
    """
    Découpe chaque document par section puis par taille.
    Ajoute un context header sur les chuncks.
    Renvoie sous forme de liste des chunks.
    """
    chunks = []
    for doc in documents :
        sections = decoupeur_titres.split_text(doc.page_content)
        morceaux = decoupeur_taille.split_documents(sections)
        for numero, morceau in enumerate(morceaux) :
            meta = {**doc.metadata, **morceau.metadata}
            meta["chunk_id"] = f"{doc.metadata['source']}#{numero}"
            section = meta.get("section", "Introduction")
            entete = f"[{meta['id']} v{meta['version']} | {meta['titre']} | {section}]"
            chunks.append(Document(page_content=f"{entete}\n{morceau.page_content}", metadata=meta))
    return chunks

if __name__ == "__main__":
    chunks = chuncking(load_corpus())
    tailles = [len(c.page_content) for c in chunks]

    print(f"{len(chunks)} chunks créés")
    print(f"Taille (caractères) : min {min(tailles)}, max {max(tailles)}, "
          f"moyenne {sum(tailles) // len(tailles)}\n")

    exemple = next(c for c in chunks if "24 N·m" in c.page_content and c.metadata["version"] == 3)
    print("=== Exemple de chunk ===")
    print(exemple.page_content)
    print("\n=== Ses métadonnées ===")
    print(exemple.metadata)
from collections import Counter
from pathlib import Path

import frontmatter
from langchain_core.documents import Document

# construction du chemin absolu vers le repertoire corpus
DOSSIER_CORPUS = Path(__file__).resolve().parent.parent / "data" / "corpus"

def load_corpus(repertory: Path = DOSSIER_CORPUS) -> list[Document]:
    """
    Loads all documents from the repertory at path given in args.
    Return a list of documents.
    """
    documents = []
    for path in sorted(repertory.glob("*.md")):
        file = frontmatter.load(path)
        md = dict(file.metadata)
        md["source"] = path.name
        documents.append(Document(page_content= file.content, metadata=md))
    return documents

if __name__=="__main__":
    docs = load_corpus()
    print(f"{len(docs)} documents chargés avec succès depuis {DOSSIER_CORPUS}\n")

    for doc in docs:
        m = doc.metadata
        nb_mots = len(doc.page_content.split())

        print(f"- {m['id']:<17} v{m['version']}  {m['statut']:<11} "
              f"{m['confidentialite']:<13} {nb_mots:>4} mots  {m['titre']}")

    print()
    print("Par type :", dict(Counter(d.metadata["type"] for d in docs)))
    print("Par confidentialité :", dict(Counter(d.metadata["confidentialite"] for d in docs)))
    print("Par statut :", dict(Counter(d.metadata["statut"] for d in docs)))

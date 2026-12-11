from langchain_huggingface import HuggingFaceEmbeddings

NOM_MODELE = "BAAI/bge-m3"

def creer_embeddings() -> HuggingFaceEmbeddings :
    """Charge le modèle d'embedding (téléchargé une seule fois, puis gardé en cache)."""
    return HuggingFaceEmbeddings(model_name=NOM_MODELE, encode_kwargs= {"normalize_embeddings":True},)

def similarite_cosinus(a: list[float], b: list[float]) -> float:
    """Pour des vecteurs normalisés, la similarité cosinus est le produit scalaire."""
    return sum(x * y for x, y in zip(a, b))


if __name__ == "__main__":
    modele = creer_embeddings()

    reference = "couple de serrage maximal des vis"
    phrases = [
        "force de vissage à ne pas dépasser",
        "maximum tightening torque for screws",
        "couple nominal de sortie du réducteur",
        "recette de la tarte aux pommes",
    ]

    v_ref = modele.embed_query(reference)
    print(f"Un embedding = {len(v_ref)} nombres. Les 5 premiers : {[round(x, 3) for x in v_ref[:5]]}\n")
    print(f"Référence : « {reference} »")
    for phrase, v in zip(phrases, modele.embed_documents(phrases)):
        print(f"  {similarite_cosinus(v_ref, v):.3f}  <- {phrase}")
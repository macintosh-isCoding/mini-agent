import time

from load_corpus import load_corpus
from chuncking import chuncking
from embeddings import creer_embeddings, similarite_cosinus

if __name__=="__main__":
    modele = creer_embeddings()
    chunks = chuncking(load_corpus())

    debut = time.perf_counter()

    #vectorisation de tout le corpus
    vecteurs = modele.embed_documents([c.page_content for c in chunks])
    print(f"{len(chunks)} chunks vectorisés en {len(vecteurs)} vecteurs en {time.perf_counter() - debut:.1f} s")

    questions = [
        "Avec quelle force faut-il visser le carter du RX-200 ?",
        "Combien d'huile faut-il pour vidanger un RX-400 ?",
        "Que faire si un réducteur chauffe trop pendant l'essai ?",
    ]

    for question in questions :
        vecteur_question = modele.embed_query(question)

        scores = [(similarite_cosinus(vecteur_question,v),c) for v,c in zip(vecteurs, chunks)]

        scores.sort(key=lambda paire: paire[0], reverse=True)

        print(f"Question : {question}")
        for s,c in scores[:3] :
            print(f"    {s} <-  {c.metadata['chunk_id']:<24}    {c.metadata.get('section', '')}")
        print()
        


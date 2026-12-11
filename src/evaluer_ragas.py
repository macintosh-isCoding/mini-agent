import json
from pathlib import Path

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from ragas import EvaluationDataset, RunConfig, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import Faithfulness, LLMContextRecall, ResponseRelevancy

from embeddings import creer_embeddings

load_dotenv()

DOSSIER_EVAL = Path(__file__).resolve().parent.parent / "eval"
MODELE_JUGE = "openai/gpt-oss-20b"  # plus petit que le générateur (gpt-oss-120b), et accessible avec l'offre gratuite
TEST_RAPIDE = False  # True : 2 questions seulement, pour vérifier que tout marche avant le vrai calcul

if __name__ == "__main__":
    echantillons = json.loads((DOSSIER_EVAL / "echantillons_ragas.json").read_text(encoding="utf-8"))
    if TEST_RAPIDE:
        echantillons = echantillons[:2]
    jeu = EvaluationDataset.from_list(echantillons)

    juge = LangchainLLMWrapper(ChatGroq(model=MODELE_JUGE, temperature=0))
    embeddings = LangchainEmbeddingsWrapper(creer_embeddings())

    resultats = evaluate(
        dataset=jeu,
        metrics=[Faithfulness(), ResponseRelevancy(strictness=1), LLMContextRecall()],
        llm=juge,
        embeddings=embeddings,
        run_config=RunConfig(max_workers=1, max_retries=3, max_wait=20, timeout=120),
    )

    tableau = resultats.to_pandas()
    colonnes = ["user_input", "faithfulness", "answer_relevancy", "context_recall"]
    colonnes = [c for c in colonnes if c in tableau.columns]
    print(tableau[colonnes].round(2).to_string())
    print("\n=== Moyennes ===")
    print(tableau[colonnes[1:]].mean().round(2).to_string())

    tableau.to_csv(DOSSIER_EVAL / "resultats_ragas.csv", index=False, encoding="utf-8")
    print("\nDétails : eval/resultats_ragas.csv")
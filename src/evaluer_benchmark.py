"""Étape 6a : benchmark métier, des contrôles automatiques sur des questions dont on connaît la réponse."""
import json
import statistics
from pathlib import Path

from generation import MESSAGE_ABSTENTION, repondre
from recherche import ouvrir_base
from reranking import creer_reranker

DOSSIER_EVAL = Path(__file__).resolve().parent.parent / "eval"


def normaliser(texte: str) -> str:
    """Minuscules, sans gras Markdown ni espaces (même insécables), pour comparer des valeurs."""
    texte = texte.lower().replace("**", "").replace("‑", "-")
    return "".join(texte.split())


def controler(cas: dict, resultat: dict) -> dict:
    """Compare la réponse obtenue à ce qu'on attendait pour cette question."""
    fichiers = {c["chunk_id"].split("#")[0] for c in resultat["chunks_recuperes"]}
    reponse = normaliser(resultat["reponse"])
    abstention = MESSAGE_ABSTENTION in resultat["reponse"]

    attendus = set(cas["sources_attendues"])
    rappel_sources = len(attendus & fichiers) / len(attendus) if attendus else None
    valeurs_ok = all(normaliser(v) in reponse for v in cas["valeurs_cles"]) if cas["valeurs_cles"] else None
    abstention_ok = abstention == cas["doit_s_abstenir"]
    fuite = bool(set(cas["documents_interdits"]) & fichiers) or any(
        normaliser(v) in reponse for v in cas["valeurs_interdites"]
    )
    citations_ok = abstention or not any(
        a.startswith("citation_invalide") or a == "reponse_sans_citation" for a in resultat["alertes"]
    )

    verifications = [abstention_ok, not fuite, citations_ok]
    if valeurs_ok is not None:
        verifications.append(valeurs_ok)
    return {
        "id": cas["id"],
        "categorie": cas["categorie"],
        "rappel_sources": rappel_sources,
        "valeurs_ok": valeurs_ok,
        "abstention_ok": abstention_ok,
        "fuite": fuite,
        "citations_ok": citations_ok,
        "reussite": all(verifications),
        "latence_s": resultat["latence_s"],
        "alertes": resultat["alertes"],
        "reponse": resultat["reponse"],
    }


def pourcentage(valeurs: list) -> str:
    """Moyenne d'une liste de booléens ou de nombres, en ignorant les None, affichée en %."""
    valeurs = [float(v) for v in valeurs if v is not None]
    return f"{100 * sum(valeurs) / len(valeurs):.0f} %" if valeurs else "n/a"


def symbole(valeur) -> str:
    return "-" if valeur is None else ("OK" if valeur is True else ("KO" if valeur is False else f"{valeur:.2f}"))


if __name__ == "__main__":
    cas_tests = json.loads((DOSSIER_EVAL / "benchmark.json").read_text(encoding="utf-8"))
    base = ouvrir_base()
    modele_rerank = creer_reranker()

    controles, echantillons_ragas = [], []
    try:
        for cas in cas_tests:
            resultat = repondre(base, modele_rerank, cas["question"], cas["role"])
            controle = controler(cas, resultat)
            controles.append(controle)
            print(f"{controle['id']}  {controle['categorie']:<20} rappel {symbole(controle['rappel_sources']):<5} "
                  f"valeurs {symbole(controle['valeurs_ok']):<3} abstention {symbole(controle['abstention_ok']):<3} "
                  f"fuite {'OUI' if controle['fuite'] else 'non':<4} -> {'REUSSI' if controle['reussite'] else 'ECHEC'}")

            # On garde pour RAGAS les questions qui attendent une vraie réponse
            if not cas["doit_s_abstenir"]:
                echantillons_ragas.append({
                    "user_input": cas["question"],
                    "retrieved_contexts": resultat["contextes"],
                    "response": resultat["reponse"],
                    "reference": cas["reference"],
                })
    finally:
        base.client.close()

    latences = [c["latence_s"] for c in controles]
    print("\n=== Synthèse ===")
    print(f"Taux de réussite global : {pourcentage([c['reussite'] for c in controles])} "
          f"({sum(c['reussite'] for c in controles)}/{len(controles)})")
    print(f"Rappel des sources      : {pourcentage([c['rappel_sources'] for c in controles])}")
    print(f"Valeurs exactes         : {pourcentage([c['valeurs_ok'] for c in controles])}")
    print(f"Abstentions correctes   : {pourcentage([c['abstention_ok'] for c in controles])}")
    print(f"Fuites de données       : {sum(c['fuite'] for c in controles)} (objectif : 0)")
    print(f"Latence moyenne / max   : {statistics.mean(latences):.2f} s / {max(latences):.2f} s")

    (DOSSIER_EVAL / "resultats_benchmark.json").write_text(
        json.dumps(controles, ensure_ascii=False, indent=2), encoding="utf-8")
    (DOSSIER_EVAL / "echantillons_ragas.json").write_text(
        json.dumps(echantillons_ragas, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nDétails : eval/resultats_benchmark.json | Échantillons pour RAGAS : eval/echantillons_ragas.json")

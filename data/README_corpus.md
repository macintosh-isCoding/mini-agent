# Corpus NovaMeca (fictitious)

NovaMeca is an **invented** manufacturer of industrial gearboxes (RX-200, RX-400). All documents, values, part numbers, suppliers and clients in `corpus/` are fictitious and were created for a learning project. They must not be used as real engineering data.

## Document families

| Family | Type field | Documents |
|---|---|---|
| Procedures | `procedure` | PRC-ASM-042 (v2 obsolete, v3 current), PRC-ASM-051, PRC-CTL-007, PRC-MNT-015, PRC-SEC-003 |
| Reference standards | `referentiel` | REF-SER-001, REF-QUA-010, REF-LUB-002 |
| Product data | `fiche_produit` | FP-RX200, FP-RX400 |
| Management note | `note` | NOTE-DIR-2026-11 (confidential) |

## Metadata (YAML front matter)

`id`, `titre`, `type`, `version`, `date`, `statut` (`en_vigueur` / `obsolete`), `confidentialite` (`public` / `interne` / `confidentiel`), `service`, `produits`, `auteur`, and `remplace_par` for obsolete documents.

## Built-in traps (used for evaluation in step 6)

1. **Versioning**: PRC-ASM-042 v2 (22 N·m) is obsolete; v3 (24 N·m) is current.
2. **Multi-document answers**: oil quantity for an oil change is in the product sheet, not in the maintenance procedure.
3. **Missing information**: torque values stop at M16; anything larger must be answered "not in the documents".
4. **Access control**: NOTE-DIR-2026-11 is confidential and must only be retrieved for authorized roles.
5. **Near-duplicates**: two assembly procedures (RX-200 housing vs RX-400 output shaft) with similar vocabulary.
6. **Tables**: key values live inside Markdown tables, which challenges chunking.

# Picto → texte : résumé des évaluations (corpus médical et corpus email)

Date : 2026-10-04. Branche : `feat/training_instruct`.
Sources : `picto2text_system1/` (médical : `rapport.txt`, `RAPPORT_COMPLET.md`, `results/`) et
`picto2text_system2/` (email : `rapport.txt`, `results/`).

## Modèles comparés

| Nom | Modèle | Entrée pictos |
|---|---|---|
| Mistral | `mistralai/Ministral-3-8B-Instruct-2512`, sans entraînement | lemmes français ARASAAC séparés par ` \| ` |
| **panta-v1** | checkpoint `picto_to_text_ft_instruct_7e6` | images (4 tokens `[IMG]` par picto) |
| **panta-v2** | checkpoint `instruct_full_model_fsdp_lr1e6_lrdec1e5_p2t_multiturn_transcrire` | images |

Tous les chiffres ci-dessous utilisent **le même prompt `[plain]`** pour les trois modèles. Ce prompt est placé dans
le `system` pour Mistral. Pour Panta, il est répété dans chaque tour `user`, avant les pictos en 0-shot et après les
pictos pour k ≥ 1. Les configs `[train]` et `[before]` ne sont pas reprises ici.

## Protocole commun

- Split fixe (graine 42) : **10 phrases** forment le pool few-shot, le reste forme le test.
- Pour une seed s, le pool est mélangé avec `random.Random(s)` et le k-shot prend les k premiers exemples, de la même
  façon pour tous les modèles. **5 seeds (0 à 4)**, k = 0 à 10.
- Beam search 4, 80 tokens max, même post-traitement (`clean_answer`).
- Métriques : `metrics.evaluate_text_generation` (BERTScore camembert rescalé, BLEU corpus, METEOR, WER corpus),
  après `metrics.normalize`, donc insensibles à la casse et à la ponctuation. Pour le WER, plus bas = mieux.

| Corpus | Fichier | Test | Contenu |
|---|---|---|---|
| Médical | `picto2text_system1/corpus_medical_v2.json` | 240 phrases | soignant → patient, vouvoiement, phrases courtes et répétitives |
| Email | `picto2text_system2/corpus_email_v1.json` | 103 phrases | emails WAI-NOT traduits du néerlandais, ~50 % de tutoiement, beaucoup de prénoms sans picto |

Le corpus email a été filtré : 140 phrases au départ, retrait de 3 phrases sans pictos et de 24 phrases de plus de
15 pictos, il reste 113 phrases dont 10 servent de pool.

## Vérification des chiffres

Les métriques ont été recalculées à partir des paires `ref` / `hyp` de chaque JSON de résultat, avec
`panta_gen.evaluation.metrics.evaluate_text_generation` :
- **Email** : 354 fichiers. Écart maximal avec les scores stockés : 2·10⁻⁷. Le tableau de la seed 4 de
  `picto2text_system2/rapport.txt` est retrouvé **à l'identique**.
- **Médical** : 165 fichiers `[plain]` (3 modèles × 5 seeds × 11 k). Écart maximal : 3·10⁻⁷. Le tableau de la seed 2 de
  `picto2text_system1/rapport.txt` est retrouvé à l'identique, et les moyennes sur 5 seeds retombent sur celles de
  `RAPPORT_COMPLET.md`.

## Résultats (moyenne sur 5 seeds, prompt `[plain]`)

Format : BERTScore / BLEU / METEOR / WER. La ligne « moy. 1-10 » donne la moyenne sur k = 1 à 10. Le ± est
l'écart-type entre seeds de cette moyenne (BERTScore, puis WER).

### Corpus médical (240 phrases)

| k-shot | Mistral (lemmes) | panta-v1 | panta-v2 |
|---|---|---|---|
| 0 | 0.505 / 0.111 / 0.289 / 1.015 | 0.548 / 0.167 / 0.304 / **0.773** | **0.557** / 0.148 / **0.347** / 0.865 |
| 2 | 0.542 / 0.124 / 0.291 / 0.956 | 0.636 / 0.281 / 0.475 / 0.625 | **0.638 / 0.294 / 0.490 / 0.613** |
| 4 | 0.564 / 0.152 / 0.332 / 0.850 | **0.652 / 0.307 / 0.507 / 0.597** | 0.643 / 0.305 / 0.501 / 0.613 |
| 8 | 0.605 / 0.221 / 0.411 / 0.728 | **0.662** / 0.323 / 0.524 / **0.578** | 0.661 / **0.324 / 0.525** / 0.589 |
| **moy. 1-10** | 0.580 / 0.182 / 0.373 / 0.805 (±0.007, ±0.021) | **0.651** / 0.305 / 0.505 / **0.597** (±0.004, ±0.009) | 0.649 / **0.308 / 0.510** / 0.604 (±0.006, ±0.011) |

### Corpus email (103 phrases)

| k-shot | Mistral (lemmes) | panta-v1 | panta-v2 |
|---|---|---|---|
| 0 | 0.504 / **0.173 / 0.402** / 0.916 | **0.513** / 0.143 / 0.365 / **0.815** | 0.502 / 0.146 / 0.367 / 0.850 |
| 2 | **0.558 / 0.225 / 0.439** / 0.743 | 0.530 / 0.186 / 0.394 / **0.739** | 0.518 / 0.171 / 0.378 / 0.780 |
| 4 | **0.557 / 0.220 / 0.442** / 0.739 | 0.555 / 0.199 / 0.428 / **0.710** | 0.537 / 0.180 / 0.397 / 0.789 |
| 8 | 0.571 / **0.249 / 0.460** / 0.695 | **0.574** / 0.218 / 0.450 / **0.687** | 0.550 / 0.193 / 0.417 / 0.772 |
| **moy. 1-10** | **0.561 / 0.232 / 0.446** / 0.726 (±0.005, ±0.008) | 0.559 / 0.206 / 0.431 / **0.706** (±0.004, ±0.007) | 0.540 / 0.186 / 0.402 / 0.780 (±0.003, ±0.017) |

En 0-shot, l'écart-type est nul : il n'y a pas d'exemple, donc la sortie est la même quelle que soit la seed.

## Ce qu'il faut retenir

1. **Médical : Panta est nettement au-dessus de Mistral.** Sur la moyenne 1-10, panta-v1 et panta-v2 gagnent environ
   +0.07 en BERTScore, +0.12 en BLEU et +0.13 en METEOR, et environ −0.20 en WER. L'écart se réduit quand k augmente
   (à 8-shot, le WER est de 0.58 pour Panta contre 0.73 pour Mistral). Selon `RAPPORT_COMPLET.md`, le style
   (tutoiement et « est-ce que » chez Mistral) explique environ 30 à 45 % de cet écart. Le reste vient de
   l'ambiguïté des lemmes, alors que Panta lit les images.
2. **Médical : panta-v1 ≈ panta-v2.** Les différences sont de 0.01 au plus, du même ordre que l'écart-type entre
   seeds. panta-v2 est un peu meilleur en 0-shot en BERTScore et METEOR, mais moins bon en WER (0.865 contre 0.773).
3. **Email : pas d'avance pour Panta.** Mistral est au niveau de panta-v1 en BERTScore (0.561 contre 0.559) et devant
   en BLEU et METEOR (+0.02 à +0.03). panta-v1 garde un WER un peu plus bas (0.706 contre 0.726). En BERTScore,
   Mistral est devant de 1 à 4 shots, panta-v1 est devant à 5, 6 et 8 à 10 shots, et ils sont à égalité à 7 shots.
4. **Email : panta-v2 est le moins bon des trois** à tous les k ≥ 1, avec un WER plus instable selon la seed
   (écart-type du WER jusqu'à 0.055 par k, contre 0.036 au plus pour Mistral et 0.024 pour panta-v1).
5. **Le corpus email est plus difficile pour tous les modèles**, avec des scores nettement plus bas que sur le
   médical. Il contient des prénoms sans picto (40 phrases sur 113), du tutoiement, des questions et un français
   parfois peu naturel. Le pool few-shot étant tiré du même corpus, le few-shot apprend aussi le style, ce qui
   avantage moins Panta que sur le médical où le style est très homogène.
6. **Le few-shot aide tout le monde.** De 0 à 8-shot, le WER passe sur le médical de 1.02 à 0.73 pour Mistral et de
   0.77 à 0.58 pour panta-v1. Sur l'email, il passe de 0.92 à 0.70 pour Mistral et de 0.82 à 0.69 pour panta-v1.

## Réserves

- Le corpus email est petit (103 phrases) : les écarts de 0.01 à 0.02 entre modèles sont dans le bruit des seeds.
- Les deux autres checkpoints (`instruct_full_model_fsdp_lr1e6_lrdec1e5` et `..._p2t_multiturn`) ne sont pas
  repris ici. Sur l'email, leurs résultats sont incomplets (1 à 2 seeds). Sur le médical, `p2t_multiturn` n'a que
  la seed 0.
- Aucune fuite détectée vers les données d'entraînement de Panta, pour les deux corpus. Tous les pictos ont un lemme
  pour Mistral.

## Fichiers

| Fichier | Contenu |
|---|---|
| `picto2text_system1/rapport_plain_medical.txt` | médical, `[plain]`, Mistral / panta-v1 / panta-v2 : moyenne et écart-type pour chaque k, puis détail par seed |
| `picto2text_system2/rapport_plain_email.txt` | même chose pour l'email |
| `picto2text_system2/rapport_complet.txt` | email, tous les checkpoints et toutes les configs (`train`, `plain`, `before`), avec la couverture des seeds |
| `picto2text_system1/RAPPORT_COMPLET.md` | analyse détaillée du médical : `before` / `plain`, tutoiement, contrefactuels |

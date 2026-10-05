# Évaluation picto → texte sur `corpus_medical_v2` : Panta vs Ministral-3-8B-Instruct

Date : 2026-10-02. Branche : `feat/training_instruct`.
Dossier : `src/panta_gen/evaluation/picto2text_system1/`.

Ce rapport récapitule l'évaluation few-shot picto → texte de Panta comparée à Mistral : protocole, prompts,
résultats, comparaison prompt `before` / `plain`, et ce qui a été modifié dans le dépôt. Le tableau brut par seed
est dans `rapport.txt`, les sorties phrase par phrase dans `results/`.

---

## 1. Ce qui a été fait

| Étape | Fichier(s) | État |
|---|---|---|
| Script d'évaluation few-shot 0 → 10 shots, 5 seeds, 3 modèles, reprise après timeout, génération du rapport | `eval_picto2text.py` | modifié, non commité |
| Job SLURM principal (Mistral + 2 checkpoints Panta, configs `train` et `plain`) | `jean_zay_instruct/eval_picto2text_medical_v2.slurm` | exécuté (array 0-2) |
| Job SLURM complémentaire (configs `before` seulement, 2 checkpoints Panta) | `jean_zay_instruct/eval_picto2text_medical_v2_before.slurm` | exécuté (array 0-1) |
| Rapport chiffré (tableaux par seed, moyenne, écart-type, analyse) | `rapport.txt` | généré par `--report_only` |
| Conservation des résultats dans git | `.gitignore` | 2 exceptions ajoutées |
| Analyse `before` − `plain` + mesure du tutoiement | ce fichier | nouveau |
| Correction : les métriques ne sont **pas** sensibles à la casse (affirmation fausse retirée) | `eval_picto2text.py`, `rapport.txt`, ce fichier | modifié |

### Modification du `.gitignore`

Les règles globales `**/*.json` et `**/*.txt` excluaient les résultats. Ajouté après l'exception déjà présente
pour le corpus :

```
!src/panta_gen/evaluation/picto2text_system1/corpus_medical_v2.json      (déjà présente)
!src/panta_gen/evaluation/picto2text_system1/results/**/*.json           (nouvelle)
!src/panta_gen/evaluation/picto2text_system1/rapport.txt                 (nouvelle)
```

Vérification avec `git status -uall` : les 275 JSON de `results/` (~18 Mo) et `rapport.txt` sont maintenant visibles
par git. **Rien n'a été commité.**

Remarque : `git` refuse de tourner dans ce dépôt (« propriétaire douteux »). Les commandes ont été lancées avec
`git -c safe.directory=<repo>`, sans modifier la config globale.

---

## 2. Protocole

### Données
- `corpus_medical_v2.json` : 250 phrases médicales (soignant → patient). Référence = champ `src`, entrée = suite d'ids
  de pictos ARASAAC.
- Split fixe (graine 42) : **10 phrases** forment le pool few-shot, **240 phrases** forment le test. Ce split est le
  même pour tous les modèles et toutes les seeds.
- Pour une seed `s`, le pool est mélangé avec `random.Random(s)` et le k-shot prend les k premiers exemples. Les seeds
  changent donc *quels* exemples sont choisis et *dans quel ordre*, de la même manière pour tous les modèles.
- Seeds : 0, 1, 2, 3, 4. Shots : 0 à 10.

Pool few-shot :

| # | Lemmes | Référence |
|---|---|---|
| 0 | tu \| changer \| lunettes \| passé \| ? | avez-vous changé de lunettes dernièrement ? |
| 1 | tu \| accident \| moto \| ? | avez-vous eu un accident de moto ? |
| 2 | futur \| je \| toucher \| ventre | je vais palper le ventre |
| 3 | tu \| obliger \| attendre \| salle d'attente | vous devez attendre en salle d'attente |
| 4 | futur \| nous \| analyse de sang | nous allons faire une prise de sang |
| 5 | électrocardiogramme \| mal \| ? | votre coeur bat-il de manière anormale ? |
| 6 | tu \| égal \| cogner \| visage \| ? | vous êtes-vous blessé au visage ? |
| 7 | âge \| tu \| ? | quel âge avez-vous ? |
| 8 | tu \| moucher \| ? | avez-vous le nez qui coule ? |
| 9 | tu \| consommation de drogues \| autres \| drogue \| ? | consommez-vous d'autres drogues ? |

Ordres du pool selon la seed : seed 0 `[7,8,1,5,3,4,2,0,9,6]`, seed 1 `[6,8,9,7,5,3,0,4,1,2]`,
seed 2 `[5,9,3,4,6,7,2,8,1,0]`, seed 3 `[1,5,6,0,9,4,7,2,8,3]`, seed 4 `[8,2,0,7,6,9,5,1,4,3]`.

### Modèles
| Nom court | Modèle | Entrée pictos |
|---|---|---|
| Mistral | `mistralai/Ministral-3-8B-Instruct-2512`, sans entraînement (FP8 déquantifié en bf16), poids locaux dans `pre_trained_weights/` | **lemmes** français ARASAAC (premier lemme de `arasaac-lexicon-multi.json`), séparés par ` \| ` |
| Panta lr1e6_lrdec1e5 | checkpoint `instruct_full_model_fsdp_lr1e6_lrdec1e5` | **images** (4 tokens `[IMG]` par picto) |
| Panta ft_7e6 | checkpoint `picto_to_text_ft_instruct_7e6` | **images** |

### Décodage et métriques
- Beam search 4, 80 nouveaux tokens au maximum, même post-traitement (`clean_answer`) pour tous les modèles.
- Métriques : **BERTScore**, **BLEU** (corpus), **METEOR**, **WER** (corpus), calculées par
  `metrics.evaluate_text_generation`, qui applique d'abord `metrics.normalize` aux références et aux sorties :
  passage en minuscules, suppression de la ponctuation, tirets remplacés par des espaces. Les scores sont donc
  **insensibles à la casse et à la ponctuation** (vérifié : le WER recalculé sur les sorties enregistrées après
  normalisation retombe exactement sur le score stocké, alors que le WER sans normalisation est différent).
  Pour les trois premières, plus haut = mieux. Pour le WER, plus bas = mieux.

---

## 3. Prompts utilisés

### Mistral : config `[plain]`
Le prompt est donné une seule fois en `system`. Les tours `user` ne contiennent que les lemmes, et les exemples
few-shot sont des tours user/assistant précédents.

```
Tu transcris des pictogrammes en français. Chaque pictogramme est donné par son lemme, séparés par "|".
Fais simple : écris une seule phrase courte et naturelle, avec des mots simples, qui suit les pictogrammes dans
l'ordre. Ajoute seulement les petits mots nécessaires (articles, prépositions, conjugaison). N'ajoute aucune idée
qui n'est pas dans les pictogrammes, n'explique rien, ne corrige rien. Si le dernier pictogramme est "?", c'est une
question.
Réponds uniquement avec la phrase.
```

Exemple en 2-shot :
```
[system]    <prompt>
[user]      âge | tu | ?                 [assistant] quel âge avez-vous ?
[user]      tu | moucher | ?             [assistant] avez-vous le nez qui coule ?
[user]      <lemmes de la phrase test>   [assistant] -> génération
```

### Panta : trois configs
Pas de prompt `system`. Le prompt est répété dans chaque tour `user`, avec les images des pictos.

- **`[train]`** (0-shot seulement) : prompt d'entraînement `PROMPT_INSTRUCT_PICTO2TEXT`, placé avant les pictos.
  ```
  Peux-tu m'expliquer ce que signifient ces pictogrammes ?
  ```
- **`[plain]`** : même texte que le prompt Mistral, adapté aux images (« Si le dernier pictogramme est un point
  d'interrogation, c'est une question »). En 0-shot, il est placé **avant** les pictos. Pour k ≥ 1, il est placé
  **après** les pictos.
- **`[before]`** (k ≥ 1) : même prompt que `[plain]`, mais **avant** les pictos dans chaque tour, comme à
  l'entraînement. Cette config a été ajoutée pour vérifier si la position du prompt explique les résultats.

```
[plain]   [user] <pictos ex. 1> <prompt>   [assistant] quel âge avez-vous ?
          [user] <pictos test>  <prompt>   [assistant] -> génération

[before]  [user] <prompt> <pictos ex. 1>   [assistant] quel âge avez-vous ?
          [user] <prompt> <pictos test>    [assistant] -> génération
```

---

## 4. Résultats (moyenne sur les 5 seeds)

| Config | Mistral BERTS / BLEU / METEOR / WER | Panta lr1e6_lrdec1e5 | Panta ft_7e6 |
|---|---|---|---|
| train 0-shot | – | 0.610 / 0.240 / 0.456 / 0.689 | 0.592 / 0.213 / 0.405 / 0.740 |
| plain 0-shot | 0.505 / 0.111 / 0.289 / 1.015 | 0.517 / 0.122 / 0.313 / 1.013 | 0.548 / 0.167 / 0.304 / 0.773 |
| plain 1-shot | 0.521 / 0.119 / 0.288 / 0.976 | 0.625 / 0.239 / 0.450 / 0.703 | 0.624 / 0.250 / 0.449 / 0.663 |
| plain 2-shot | 0.542 / 0.124 / 0.291 / 0.956 | 0.632 / 0.271 / 0.464 / 0.657 | 0.636 / 0.281 / 0.475 / 0.625 |
| plain 3-shot | 0.560 / 0.146 / 0.329 / 0.867 | 0.639 / 0.299 / 0.490 / 0.624 | 0.649 / 0.301 / 0.498 / 0.598 |
| plain 5-shot | 0.586 / 0.181 / 0.379 / 0.782 | 0.642 / 0.304 / 0.499 / 0.621 | 0.649 / 0.313 / 0.509 / 0.596 |
| plain 10-shot | 0.618 / 0.241 / 0.446 / 0.684 | 0.671 / 0.335 / 0.529 / 0.576 | 0.666 / 0.327 / 0.527 / 0.567 |
| **plain moy. 1-10** | **0.580 / 0.182 / 0.373 / 0.805** | **0.649 / 0.303 / 0.499 / 0.617** | **0.651 / 0.305 / 0.505 / 0.597** |
| **before moy. 1-10** | – | **0.642 / 0.288 / 0.486 / 0.635** | **0.634 / 0.290 / 0.484 / 0.615** |

Le détail pour tous les k et pour chaque seed, ainsi que les écarts-types, se trouve dans `rapport.txt`.
L'écart-type entre seeds est en général de 0.005 à 0.02 en BERTScore/BLEU/METEOR et de 0.01 à 0.04 en WER.

### Panta vs Mistral
- Panta est **nettement au-dessus de Mistral** pour tous les k ≥ 1. En moyenne sur 1-10 shots, il gagne environ
  +0.07 en BERTScore, +0.12 en BLEU et +0.13 en METEOR, et perd environ −0.2 de WER.
- L'écart se réduit quand k augmente : avec 10 exemples, Mistral apprend le style et rattrape une partie du retard
  (BLEU 0.24 contre 0.33).
- En 0-shot avec le prompt `[plain]`, les trois modèles sont faibles (WER ≈ 1.0 pour Mistral et Panta lr1e6). Le
  prompt d'entraînement `[train]` donne à Panta un 0-shot nettement meilleur que `[plain]`.
- Les deux checkpoints Panta sont très proches (≤ 0.02, du même ordre que l'écart-type) : **la différence n'est pas
  significative**.

### Le style explique-t-il l'avance de Panta sur Mistral ?
Écart de WER Mistral − Panta (positif = Panta meilleur), moyenne sur 5 seeds, calculé de quatre façons : (a) brut ;
(b) après conversion tu → vous ; (c) en plus, « est-ce que » retiré en début de phrase ; (d) seulement sur les
phrases où aucune des deux sorties ne tutoie.

| Panta | k | tutoiement Mistral / Panta | (a) brut | (b) tu → vous | (c) + sans « est-ce que » | (d) sans tutoiement |
|---|---|---|---|---|---|---|
| lr1e6 | 0 | 72 % / 78 % | +0.002 | +0.028 | −0.061 | +0.123 (n=48) |
| lr1e6 | 1 | 72 % / 23 % | +0.273 | +0.234 | +0.164 | +0.263 (n=59) |
| lr1e6 | 3 | 53 % / 4 % | +0.243 | +0.180 | +0.135 | +0.153 (n=111) |
| lr1e6 | 5 | 31 % / 0 % | +0.161 | +0.115 | +0.094 | +0.119 (n=165) |
| lr1e6 | 10 | 13 % / 0 % | +0.109 | +0.085 | +0.076 | +0.089 (n=208) |
| ft_7e6 | 1 | 72 % / 21 % | +0.313 | +0.271 | +0.203 | +0.278 (n=61) |
| ft_7e6 | 3 | 53 % / 4 % | +0.269 | +0.208 | +0.164 | +0.186 (n=111) |
| ft_7e6 | 10 | 13 % / 0 % | +0.117 | +0.093 | +0.084 | +0.093 (n=208) |

Lecture : Mistral garde le tutoiement beaucoup plus longtemps (72 % en 1-shot contre ~22 % pour Panta) et commence
souvent par « est-ce que » (39 % en 0-shot), alors que les références utilisent l'inversion (« avez-vous »). Ces
deux traits de style expliquent environ **30 à 45 %** de l'avance de Panta en WER (40 % en 1-shot, 30 % en
10-shot). Il reste un écart de contenu net de **0,08 à 0,20 de WER** en faveur de Panta, cohérent avec
l'ambiguïté des lemmes. En 0-shot avec le prompt `[plain]`, lr1e6 et Mistral sont à égalité.

---

## 5. Comparaison `before` − `plain` (Panta)

Valeurs = moyenne `before` − moyenne `plain` sur les 5 seeds. Pour BERTScore, BLEU et METEOR, une valeur négative
veut dire que `before` fait moins bien. Pour le WER, c'est une valeur positive qui veut dire que `before` fait moins
bien.

| k-shot | lr1e6_lrdec1e5 : BERTS / BLEU / METEOR / WER | ft_7e6 : BERTS / BLEU / METEOR / WER |
|---|---|---|
| 1 | −0.047 / −0.068 / −0.083 / **+0.129** | −0.020 / −0.023 / −0.042 / +0.010 |
| 2 | +0.001 / −0.026 / −0.007 / +0.019 | −0.006 / −0.010 / −0.013 / +0.002 |
| 3 | +0.001 / −0.024 / −0.010 / +0.018 | −0.018 / −0.016 / −0.019 / +0.014 |
| 4 | +0.008 / +0.002 / +0.004 / −0.004 | −0.018 / −0.016 / −0.021 / +0.018 |
| 5 | −0.004 / −0.013 / −0.010 / +0.005 | −0.018 / −0.020 / −0.024 / +0.021 |
| 6 | −0.001 / −0.002 / +0.000 / −0.003 | −0.020 / −0.014 / −0.021 / +0.025 |
| 7 | −0.003 / +0.000 / +0.003 / +0.000 | −0.014 / −0.007 / −0.012 / +0.013 |
| 8 | −0.011 / −0.012 / −0.011 / +0.010 | −0.015 / −0.011 / −0.014 / +0.016 |
| 9 | −0.008 / −0.007 / −0.011 / +0.005 | −0.021 / −0.017 / −0.024 / +0.028 |
| 10 | −0.007 / −0.008 / −0.006 / +0.001 | −0.020 / −0.016 / −0.018 / +0.029 |
| **moy. 1-10** | **−0.007 / −0.016 / −0.013 / +0.018** | **−0.017 / −0.015 / −0.021 / +0.018** |

### Pourquoi `before` fait moins bien quand k est petit : le style
Proportion des sorties qui tutoient (« tu », « -tu », « te », « ton »...), moyenne sur les 5 seeds. Les références
vouvoient toujours (0 % de tutoiement). Le tutoiement change les mots eux-mêmes (« as-tu » au lieu de
« avez-vous »), donc il est bien pénalisé par toutes les métriques, contrairement à la casse.

| k | lr1e6 plain | lr1e6 before | ft_7e6 plain | ft_7e6 before |
|---|---|---|---|---|
| 1 | 23 % | **59 %** | 21 % | 36 % |
| 2 | 12 % | 20 % | 12 % | 13 % |
| 3 | 4 % | 7 % | 4 % | 4 % |
| 5 | 0 % | 1 % | 1 % | 1 % |
| 10 | 0 % | 0 % | 0 % | 0 % |

Exemples (lr1e6, seed 0, 1-shot) :

| Référence | plain | before |
|---|---|---|
| depuis combien de jours avez-vous de la fièvre ? | depuis combien de jours avez-vous de la fièvre ? | Depuis combien de jours as-tu de la fièvre ? |
| dites-moi quand vous avez mal | Dites quand vous avez mal. | Dis quand tu as mal. |
| vous devez mettre les gouttes le matin | Vous devez mettre vos lentilles le matin. | Tu dois mettre les gouttes le matin. |

### Le tutoiement est-il déterminant ? Test contrefactuel
WER `before` − `plain` (moyenne sur 5 seeds, même normalisation que `metrics.normalize`) calculé de trois façons :
(a) brut ; (b) après conversion automatique tu → vous dans les sorties (« as-tu » → « avez-vous », « ton » →
« votre »...) ; (c) seulement sur les phrases où **aucune** des deux sorties ne tutoie.

| | k | (a) brut | (b) tu → vous | (c) sans tutoiement | n phrases (c) |
|---|---|---|---|---|---|
| lr1e6 | 1 | +0.130 | +0.091 | +0.037 | 95 / 240 |
| lr1e6 | 2 | +0.019 | +0.007 | +0.014 | 184 |
| lr1e6 | 3 | +0.017 | +0.013 | +0.016 | 219 |
| lr1e6 | 10 | +0.002 | +0.002 | +0.002 | 240 |
| ft_7e6 | 1 | +0.010 | −0.004 | −0.019 | 145 |
| ft_7e6 | 3 | +0.013 | +0.014 | +0.014 | 226 |
| ft_7e6 | 5 | +0.021 | +0.022 | +0.022 | 238 |
| ft_7e6 | 10 | +0.028 | +0.028 | +0.028 | 240 |

Effet du tutoiement sur le WER absolu (conversion tu → vous) :

| Modèle / config | tutoiement | WER brut | WER tu → vous |
|---|---|---|---|
| lr1e6 train 0-shot | 13 % | 0.689 | 0.672 |
| lr1e6 plain 0-shot | 78 % | 1.013 | 0.924 |
| lr1e6 plain 1-shot | 23 % | 0.703 | 0.668 |
| ft_7e6 plain 0-shot | 73 % | 0.773 | 0.692 |
| Mistral plain 0-shot | 72 % | 1.015 | 0.952 |
| Mistral plain 1-shot | 72 % | 0.976 | 0.902 |
| Mistral plain 10-shot | 13 % | 0.684 | 0.661 |

Lecture : le tutoiement est un facteur **réel mais secondaire**. Il coûte au plus ~0,06 à 0,09 de WER en 0/1-shot
et ne joue plus aucun rôle à partir de ~5-shot. Il explique environ 30 % de la chute de `before` en 1-shot pour
lr1e6 et toute la (petite) chute de ft_7e6 en 1-shot, mais **rien** de la perte de ft_7e6 à k ≥ 3, qui est
identique avec ou sans tutoiement. Il n'explique pas non plus l'écart `plain` 0-shot (1.013) / `train` 0-shot
(0.689) de lr1e6, ni l'avance de Panta sur Mistral : à 10-shot, Mistral ne tutoie que dans 13 % des cas et la
conversion ne lui fait gagner que 0,02 de WER.

### Conclusions
- **`before` ne fait jamais nettement mieux que `plain`, et fait même un peu moins bien en moyenne.**
- **lr1e6_lrdec1e5** : la perte est forte en 1-shot (BLEU −0.07, WER +0.13) et reste visible en 2 et 3-shot. Elle
  s'explique en partie par le style : quand le prompt est placé avant les pictos, comme à l'entraînement, le
  modèle reprend son comportement appris (tutoiement venant du picto « tu ») et copie moins le vouvoiement de
  l'exemple. Mais le tutoiement n'explique qu'**environ 30 %** de l'écart de WER en 1-shot (voir le tableau
  contrefactuel ci-dessous). Le reste vient de sorties plus longues et plus libres (7,8 mots contre 7,2, plus de
  « n'est-ce pas ? », de reformulations). À partir de 4-shot, l'écart (±0.01) est dans le bruit des seeds.
- **ft_7e6** : la perte est faible (≈ −0.015 à −0.02 en BERTScore/METEOR, +0.02 en WER) mais présente **à tous les
  k**, même à 10-shot où il n'y a plus de différence de style. Elle porte donc aussi sur le contenu. Elle est de
  l'ordre de l'écart-type, mais sa régularité la rend crédible.
- **Ce que ça change pour la réserve de `rapport.txt`** : le décalage de position du prompt entre l'entraînement
  (avant) et le few-shot (après) **ne désavantage pas Panta**. La position « après » est même légèrement meilleure.
  L'avance de Panta sur Mistral ne vient donc pas de ce choix de format. Avec `before`, les deux checkpoints restent
  à égalité.

---

## 6. Vérifications et réserves (reprises de `rapport.txt`)

- **Pas de fuite** : aucune des 248 séquences de pictos du corpus n'apparaît dans les données d'entraînement
  picto2text de Panta (`jean_zay_ptt/data/*.parquet`, ~1,8 M séquences).
- **Pas de lemme manquant pour Mistral** : les 1216 pictos du corpus ont tous un lemme.
- **Comparaison équitable** : même texte de prompt, mêmes exemples dans le même ordre, même décodage, même
  post-traitement. Chaque modèle a le format qui lui est le plus naturel.
- **Ambiguïté des lemmes** : l'écart Panta > Mistral vient surtout de là. Par exemple, « égal » ou « manger » (pour
  prendre un médicament) mènent Mistral à des contresens, alors que Panta lit les images ARASAAC.
- **Registre** : aucun prompt ne précise qu'un soignant parle au patient. Le tutoiement explique une partie du
  gain entre 0-shot et few-shot, mais pas la majorité (voir section 5) : le few-shot apprend aussi la longueur et
  la tournure des phrases de référence.
- **Casse et ponctuation** : sans effet sur les scores (normalisation dans `metrics.normalize`). L'ancienne réserve
  de `rapport.txt` qui disait le contraire était fausse et a été corrigée.
- **Domaine** : le corpus est 100 % médical, avec des phrases courtes et répétitives, et le pool few-shot vient du
  même corpus. Ces scores ne sont pas comparables à l'ancienne évaluation `picto2text_system1_archive`.

---

## 7. Reproduire

```bash
# Sur un nœud de login (internet) : télécharger Ministral une fois
uv run --no-sync python src/panta_gen/evaluation/picto2text_system1/eval_picto2text.py --download_only

# Sur Jean Zay (depuis jean_zay_instruct/)
sbatch eval_picto2text_medical_v2.slurm          # mistral + 2 checkpoints Panta, train/plain
sbatch eval_picto2text_medical_v2_before.slurm   # configs before seulement (les configs déjà calculées sont sautées)

# Régénérer rapport.txt à partir des résultats existants
uv run --no-sync python ../src/panta_gen/evaluation/picto2text_system1/eval_picto2text.py --report_only
```

Format d'un résultat : `results/<modèle>/seed<s>/<config>.json` avec les clés `model`, `config`, `scores` et
`outputs`. Chaque élément de `outputs` contient `id`, `lemmas`, `ref`, `hyp` (sortie nettoyée) et `raw` (sortie
brute).

## 8. Reste à faire

- Commiter `.gitignore`, `eval_picto2text.py`, `rapport.txt`, `results/` et ce fichier (si tu le souhaites).
- Pistes : ajouter au prompt le contexte « un soignant s'adresse au patient, vouvoiement » pour séparer la lecture
  des pictos de l'apprentissage du style.

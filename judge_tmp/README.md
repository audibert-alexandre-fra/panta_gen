# Juge LLM temporaire (Qwen3-32B + vLLM)

Dossier et environnement séparés de `panta-gen`, à supprimer une fois le jugement terminé : `rm -rf judge_tmp`.
Le premier filtrage n'est pas modifié : seules ses lignes gardées sont jugées, et le résultat va dans de nouveaux fichiers.

## Sur Jean Zay

Copier ce dossier, puis depuis `judge_tmp/` :

```bash
bash setup_login_node.sh                            # une fois, sur une frontale : environnement et modèle (65 Go)
sbatch --time=01:00:00 launch.slurm --sample 300    # échantillon : outputs/*_sample.jsonl, à relire avant la suite
sbatch launch.slurm                                 # tout : outputs/*_verdicts.jsonl (relançable s'il s'arrête)
```

## En local

Récupérer `outputs/` dans `judge_tmp/outputs/`, puis depuis la racine du dépôt :

```bash
python3 judge_tmp/apply_verdicts.py                 # ajouter --keep-incertain pour garder les réponses incertaines
```

Les jeux finaux sont écrits à côté des fichiers `_selected` : `<original>_selected_judged.jsonl`, avec le détail dans
`<original>_selected_judged_choices.jsonl`. Si `select_answers.py` est relancé, recopier les `_selected_choices.jsonl`
dans `inputs/` et refaire le jugement.

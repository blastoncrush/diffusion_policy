# Imposer des contraintes à une Diffusion Policy à l'inférence, sans réentraînement

*Push‑T, policy lowdim U‑Net. Branche `cost-guidance`.*

## 1. Objectif

Une Diffusion Policy apprend par imitation une distribution de trajectoires d'actions. Elle reproduit ce qu'elle a vu dans les démonstrations et ne sait rien des contraintes qui apparaissent *après* l'entraînement : une zone qu'on veut éviter, un obstacle ajouté dans la scène, une région dangereuse.

**Question :** peut-on imposer une contrainte spatiale à une policy déjà entraînée, **uniquement au moment de l'inférence**, sans nouvelles démonstrations ni réentraînement, tout en préservant sa capacité à réussir la tâche ?

On cherche donc à mesurer un **compromis** : faire baisser le taux de violation de la contrainte sans trop dégrader le taux de réussite.

## 2. Idée : guider le débruitage par un coût

La policy génère une trajectoire de H = 16 actions A en débruitant un bruit gaussien en K = 100 étapes (DDPM). À chaque étape t, le réseau prédit le bruit ε_θ(A_t, t, obs), ce qui revient à estimer le score ∇ log p(A_t | obs).

On définit un **coût différentiable** c(A) ≥ 0, nul lorsque la trajectoire respecte la contrainte. On modifie le bruit prédit comme dans le *classifier guidance* :

```
ε̂ = ε_θ(A_t, t) + λ · √(1 − ᾱ_t) · ∇_A c(Â_0)
Â_0 = (A_t − √(1 − ᾱ_t) · ε_θ) / √ᾱ_t      (trajectoire « propre » prédite)
```

Cela revient à échantillonner approximativement p(A | obs) · exp(−λ c(A)) : on penche la distribution apprise vers les trajectoires de faible coût.

- On évalue le coût sur la **prédiction propre Â_0** et non sur la trajectoire bruitée A_t, parce que le coût n'a de sens que pour une trajectoire réaliste.
- **λ** règle l'intensité : λ = 0 redonne la policy d'origine.
- Rien n'est réentraîné. Le réseau, les poids et la normalisation restent inchangés.

Implémentation : `DiffusionUnetLowdimPolicy._guide` et `conditional_sample` (`diffusion_policy/policy/diffusion_unet_lowdim_policy.py`).

## 3. Dispositif expérimental

**Tâche.** Push‑T : un agent circulaire de rayon 15 px pousse un bloc en T vers une cible, dans une arène de 512 × 512 px. L'épisode est réussi si la couverture de la cible dépasse 95 %. Le *score* est la couverture maximale atteinte, normalisée et plafonnée à 1.

**Policy.** Checkpoint officiel `pusht_lowdim_cnn_epoch0550_0.969.ckpt`, avec un horizon de 16 actions, 2 observations en contexte et 8 actions exécutées avant de replanifier. Les actions sont des **consignes de position** : l'agent les suit via un contrôleur PD (k_p = 100, k_v = 20, 10 sous-pas de 10 ms par action).

**Contraintes.** Les obstacles sont **virtuels** : la physique ne change pas, seul l'agent est contraint et le bloc peut traverser la zone.

| Contrainte | Géométrie | Coût c(A) |
|---|---|---|
| **Disque** (zone interdite) | centre (200, 400), rayon 50 px | Σ_k (relu(r − ‖a_k − centre‖) / r)², avec r = 50 + marge |
| **Mur** virtuel | segment (60,330)→(200,470), épaisseur 20 px | pénétration dans la bande du mur **et** dans tout le demi-plan opposé au point de départ, dans l'emprise du segment ; on peut le contourner par les extrémités |

- La **marge** de 15 px, égale au rayon de l'agent, est ajoutée dans le coût mais pas dans la mesure de violation.
- Les coûts sont définis en pixels puis composés avec la dé-normalisation des actions, qui est affine et donc différentiable.

**Métriques.** Elles sont mesurées sur les positions réelles de l'agent :
- taux de réussite et score moyen ;
- **taux de violation** : épisodes où le centre de l'agent entre dans la zone, ou traverse le mur entre deux pas ;
- **réussite sans violation**, la métrique principale : la tâche est réussie *et* la contrainte jamais violée ;
- les épisodes où l'agent **démarre dans la zone** (3 %) sont exclus, car la violation y est inévitable. Il reste n = 97 épisodes.

**Protocole.**
- 100 graines de test (4300000 à 4300099), identiques pour toutes les méthodes : les comparaisons sont **appariées**.
- `torch.manual_seed(0)` pour chaque λ.
- λ ∈ {0, 1, 3, 10, 30, 100}.
- Erreur standard d'environ ±0.05 par point : un écart inférieur à 0.1 entre deux variantes n'est pas significatif.

**Calcul.** Cluster avec des Tesla P100. 4 chunks de 25 épisodes tournent en parallèle par job, chaque processus utilisant un seul thread CPU et le job 24 Go de RAM. Il faut environ 5 min par λ et par chunk.

## 4. Expérience 1 : guidance seule

Commande : `guidance_experiment.py --constraint {disk,wall}`. Figures : `guidance_plot.py` produit `guidance_vs_lambda.png` et `guidance_rollouts.png`.

| | λ | Réussite | Violation | Réussite sans violation | Score |
|---|---|---|---|---|---|
| **Mur** | 0 | 0.55 | 0.47 | 0.31 | 0.93 |
| | 3 | 0.45 | 0.05 | 0.45 | 0.78 |
| | 10 | 0.49 | **0.01** | **0.49** | 0.78 |
| | 100 | 0.36 | 0.00 | 0.36 | 0.75 |
| **Disque** | 0 | 0.58 | 0.74 | 0.18 | 0.93 |
| | 10 | 0.53 | 0.44 | 0.33 | 0.90 |
| | 100 | 0.53 | **0.23** | **0.39** | 0.86 |

**Constats.**
- **La guidance fonctionne sans réentraînement.** La réussite sans violation passe de 0.31 à 0.49 pour le mur, et de 0.18 à 0.39 pour le disque.
- **Mur :** la contrainte est respectée dès λ ≈ 3–10. La baisse du score (0.93 → 0.78) vient d'épisodes où le mur bloque vraiment l'accès au bloc ; leur proportion avec un score inférieur à 0.2 passe de 5 % à 16 %. Un λ trop grand (100) fait chuter la réussite.
- **Disque :** les violations résiduelles sont des **effleurements**. La profondeur médiane est d'environ 10 px sur un rayon de 50, pendant environ 2 pas, et en milieu d'épisode.

**Deux diagnostics.**
1. **La guidance s'éteint en fin de débruitage.** Le facteur √(1 − ᾱ_t) tend vers 0 quand t → 0. Les derniers pas ne sont plus guidés, et le modèle peut ramener la trajectoire vers ses données d'entraînement, qui traversent la zone.
2. **Le suivi PD a du retard.** L'agent suit les consignes avec un retard moyen d'environ 13 px. Il peut entrer dans la zone même si toutes les consignes restent dehors.

## 5. Expérience 1 bis : variantes

Trois mécanismes complémentaires ont été ajoutés (`job_variants.sh`, analyse avec `guidance_compare.py`) :

- **Marge 25** : on élargit la zone dans le coût pour absorber le retard de suivi.
- **Projection finale** (`--final_proj 5`) : après le dernier pas de débruitage, 5 pas de gradient sur c directement sur les actions, en pixels. Le pas vaut s²/2, où s est le rayon (ou la demi-épaisseur) augmenté de la marge ; chaque point qui pénètre est ainsi déplacé exactement de sa profondeur de pénétration. Ce mécanisme corrige le diagnostic n°1.
- **Best‑of‑K** (`--best_of_k 16`) : on tire 16 trajectoires par observation et on garde celle de coût minimal. Avec λ = 0, c'est de l'échantillonnage par rejet pur.

**Disque** (réussite sans violation / violation / réussite) :

| Variante | λ=0 | λ=3 | λ=10 | λ=30 | λ=100 |
|---|---|---|---|---|---|
| Guidance (marge 15) | .18 / .74 / .58 | .22 / .66 / .55 | .33 / .44 / .53 | .28 / .37 / .39 | .39 / .23 / .53 |
| Marge 25 | — | .24 / .65 / .57 | .30 / .37 / .41 | .29 / .13 / .33 | .28 / .12 / .31 |
| + Projection | .23 / .54 / .43 | .33 / .36 / .51 | .34 / .30 / .47 | .36 / .26 / .51 | .38 / .23 / .52 |
| Marge 25 + projection | — | .30 / .29 / .44 | .32 / .19 / .39 | **.35 / .12 / .39** | — |
| Best‑of‑16 | .18 / .73 / .48 | .21 / .58 / .47 | .32 / .38 / .42 | — | — |

**Mur** : toutes les variantes atteignent 0–3 % de violation et 0.45–0.52 de réussite sans violation pour λ entre 3 et 30. La **projection seule, à λ = 0**, suffit déjà : 0 % de violation et 0.47 de réussite sans violation.

**Constats.**
- **La projection confirme le diagnostic n°1.** Sur le disque à λ = 3, elle fait passer la réussite sans violation de 0.22 à 0.33 et la violation de 0.66 à 0.36 : on obtient avec un petit λ ce que la guidance seule n'atteint qu'à λ = 100.
- **La marge 25 réduit fortement la violation (0.12), mais la réussite baisse (0.31–0.39).** La zone effective, de 75 px de rayon, bloque davantage de chemins.
- **Le best‑of‑16 n'apporte presque rien.** Les 16 échantillons tirés pour une même observation traversent presque tous la zone : la policy est quasi déterministe à l'échelle d'un horizon, et la multimodalité « contourner à gauche ou à droite » n'apparaît pas dans la distribution. Pour éviter l'obstacle, il faut *pousser* la trajectoire (guidance, projection) ; la *sélectionner* ne suffit pas.
- **Le diagnostic n°2 tient toujours.** Après projection à λ = 0, toutes les consignes sont à au moins 65 px du centre, et pourtant 54 % des épisodes entrent dans le rayon de 50 px. Ce n'est pas l'interpolation entre deux consignes : l'agent se déplace de 6 px par pas en médiane (42 px au maximum), alors qu'une corde ne pourrait entrer qu'avec un saut d'environ 83 px. C'est donc le retard du suivi.

**Meilleur compromis.** Pour le mur, guidance à λ ≈ 3–10, ou projection seule. Pour le disque, marge 25 + projection à λ = 30 : violation divisée par 6 (0.74 → 0.12) et réussite sans violation doublée (0.18 → 0.35). Le plafond reste la réussite sans contrainte, soit 0.58.

**Limites.**
- n = 97 épisodes par point, et une seule graine de modèle.
- Des obstacles virtuels uniquement, et une seule tâche.
- La réussite sans violation reste loin du plafond pour le disque.

## 6. Expérience 2 (proposée) : les violations résiduelles viennent-elles du suivi PD ?

### Hypothèse

Les violations qui persistent sur le disque ne viennent plus du *plan*, puisque la projection garantit des consignes hors de la zone. Elles viennent de l'**écart entre consigne et position réelle**, dû au contrôleur PD. On teste deux remèdes indépendants.

1. **Guidance consciente de la dynamique** (`--pd_aware`). Le contrôleur PD de Push‑T est **linéaire** :
   `v ← v + dt·(k_p(a − p) − k_v v)`, puis `p ← p + dt·v`.
   Les positions de l'agent à chacun des 150 sous-pas de l'horizon exécutable s'écrivent donc exactement `P = M·A + m_p·p_0 + m_v·v_0`, où p_0 et v_0 sont la position et la vitesse courantes de l'agent. Les matrices M, m_p et m_v sont précalculées. Le coût est évalué sur **ces positions simulées** plutôt que sur les consignes. Le modèle est différentiable, ne coûte qu'un produit matriciel, et reproduit pymunk **exactement** (erreur maximale vérifiée de 0,0 px).
2. **Replanifier plus souvent** (`--n_action_steps 4` ou `2` au lieu de 8). La policy réagit plus vite quand l'agent s'approche de la zone.

On ajoute aussi un **diagnostic** qui décompose chaque violation :
- `cmd` : les consignes elles-mêmes entrent dans la zone, l'erreur vient du plan ;
- `track` : l'agent entre alors qu'aucune consigne n'est dedans, l'erreur vient uniquement du suivi.

Sur 4 épisodes difficiles en test local, la projection seule donne `cmd = 0` mais `track = 0.25`, ce qui est une confirmation préliminaire. La guidance PD à λ = 30 donne 0 violation.

### Plan d'expérience

Pour le disque, on croise 3 configurations avec 3 fréquences de replanification (n_action_steps ∈ {8, 4, 2}) :

| Config | Arguments | λ |
|---|---|---|
| `none` | — | 0 (référence et diagnostic) |
| `proj` | `--final_proj 5` | 0, 3, 30 |
| `pd` | `--pd_aware --final_proj 5` | 3, 10, 30 |

On ajoute un contrôle sur le mur : `pd`, avec n_action_steps = 8 et λ ∈ {3, 10, 30}. Cela fait 10 tâches SLURM, chacune lançant 4 chunks de 25 épisodes.

**Prédictions.**
- **H1 :** avec `proj`, la part `track` est majoritaire et décroît quand on replanifie plus souvent.
- **H2 :** `pd` fait tomber `track` vers 0, et donc la violation sous les 12 % de « marge 25 + projection », *sans* le coût en réussite de la marge 25, puisque la zone n'est pas élargie.
- **H3 :** replanifier plus souvent coûte en temps de calcul mais peu en réussite.
- **Contrôle :** sur le mur, `pd` ne dégrade pas les résultats déjà bons.

### Commandes

Sur le Mac, pour pousser le code :

```bash
git add guidance_experiment.py guidance_replan.py job_replan.sh rapport.md
git commit -m "Experiment 2: PD-aware guidance, replanning frequency, tracking diagnostic"
git push fork cost-guidance
```

Sur le cluster, depuis le nœud de login :

```bash
cd ~/diffusion_policy && git pull
mkdir -p logs
sbatch job_replan.sh
```

Pour suivre l'avancement :

```bash
squeue -u evain-24
grep -c lambda= data/guidance_output/replan/*/chunk_*.log   # doit atteindre le nombre de λ de la config
grep -l Traceback data/guidance_output/replan/*/chunk_*.log  # doit être vide
```

Pour l'analyse :

```bash
python guidance_replan.py          # tableau + data/guidance_output/replan/replan_disk.png
```

**Durée estimée.** Environ 5 min par λ et par chunk avec n_action_steps = 8, 10 min avec 4 et 20 min avec 2. La tâche la plus longue (`pd`, n_action_steps = 2, 3 λ) dure environ 1 h. Avec la limite de 4 jobs simultanés, comptez environ 2 h 30 au total.

La figure `replan_disk.png` comporte trois panneaux : la réussite sans violation, le taux de violation, et la part des violations dues au seul suivi PD, chacun en fonction de la fréquence de replanification.

## 7. Reproductibilité

| Fichier | Rôle |
|---|---|
| `diffusion_policy/policy/diffusion_unet_lowdim_policy.py` | guidance (`_guide`), projection finale (`guidance_project`), best‑of‑K (`best_of_k`) |
| `guidance_experiment.py` | coûts (disque, mur, version PD), rollouts groupés, métriques et diagnostic `cmd`/`track` |
| `guidance_plot.py` | figures de l'expérience 1 |
| `guidance_compare.py` | comparaison des variantes (expérience 1 bis) |
| `guidance_replan.py` | analyse de l'expérience 2 |
| `job_variants.sh`, `job_replan.sh` | jobs SLURM (job arrays) |

Les résultats, dans `data/guidance_output/`, ne sont pas versionnés.

**Environnement minimal.** Le fichier `conda_environment.yaml` d'origine ne se résout pas en un temps raisonnable. On utilise à la place : Python 3.9, `gym=0.21.0` via conda-forge, torch 2.0.1 compilé pour CUDA 11.8, et par pip `numpy==1.23.5`, `diffusers==0.11.1`, `huggingface_hub==0.25.2`, `hydra-core==1.2.0`, `pandas==1.5.3`, `pymunk==6.2.1`, `shapely==1.8.4`, `pygame==2.1.2`, `zarr==2.12.0`, `numba==0.56.4`, `scikit-image==0.19.3`, `opencv-python-headless`, `wandb<0.16`.

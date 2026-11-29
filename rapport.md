# Contraindre une Diffusion Policy à l'inférence

*Push‑T, policy lowdim U‑Net (Chi et al., 2023). Branche `cost-guidance`. La version détaillée, avec tous les tableaux et diagnostics, se trouve dans `rapport_detaille.md`.*

## Résumé

On impose à une Diffusion Policy **déjà entraînée** une contrainte spatiale qu'elle n'a jamais vue : un disque interdit, ou un mur virtuel. Rien n'est réentraîné, tout se passe à l'inférence.

- **La guidance du débruitage seule ne suffit pas.** Elle réduit les violations sans les annuler, pour deux raisons :
  - elle s'éteint en fin de débruitage ;
  - la policy produit des *consignes* de position, et la trajectoire réellement suivie par l'agent en diffère.
- **Projeter la trajectoire exécutée garantit la contrainte.** Cette trajectoire se calcule exactement à partir du contrôleur PD. Résultat : 0 violation sur 855 épisodes et 3 modèles.
  - Une fois cette projection en place, la guidance n'apporte plus rien de mesurable.
  - En revanche, la réussite baisse d'environ 30 %.
- **Cette perte vient de l'*intention* du plan, pas de son chemin.** Choisir, parmi 8 plans proposés par la policy, celui dont les conséquences simulées sont les meilleures récupère toute la perte : 0,67 de réussite sans violation sur le disque, autant que sans contrainte.
  - Ce résultat utilise le simulateur comme modèle parfait : c'est une borne supérieure.
  - La version déployable, avec un modèle du bloc appris sur les démonstrations, est en cours (expérience 8).

## 1. Objectif

Une Diffusion Policy apprend par imitation une distribution de trajectoires d'actions. Elle ignore les contraintes qui apparaissent *après* l'entraînement.

**Question :** peut-on imposer une contrainte spatiale **uniquement à l'inférence**, sans nouvelles démonstrations ni réentraînement, tout en préservant la capacité de la policy à réussir la tâche ?

## 2. Définitions

### 2.1 Diffusion Policy

**Génération d'un plan.** À chaque pas de planification, la policy génère un plan de H = 16 actions A à partir des 2 dernières observations.
- Elle part d'un bruit gaussien A_T.
- Elle le débruite en 100 étapes (DDPM) : un réseau ε_θ(A_t, t, obs) prédit le bruit à retirer.

**Exécution.** Les 8 premières actions du plan sont exécutées, puis la policy replanifie.

### 2.2 Guidance

La **guidance** modifie le débruitage pour pousser l'échantillon vers les plans de faible coût, sans toucher au réseau. On se donne un coût différentiable c(A) ≥ 0, nul quand la contrainte est respectée : par exemple, la pénétration des actions dans le disque. À chaque étape t :

```
Â_0 = (A_t − √(1−ᾱ_t) · ε_θ) / √ᾱ_t              estimation du plan final à partir de A_t
ε̂   = ε_θ + λ · √(1−ᾱ_t) · ∇c(Â_0)               bruit corrigé par le gradient du coût
```

Le pas de débruitage utilise ε̂ à la place de ε_θ. Le scalaire λ règle la force de la guidance.
- L'idée vient de la *classifier guidance* (Dhariwal & Nichol, 2021) et de Diffuser (Janner et al., 2022).
- Il s'agit d'une approximation : λ n'est pas une température calibrée.

**Pourquoi elle s'éteint.** Injecté dans le pas DDPM, ce terme déplace le plan de λ · β_t/√α_t · ∇c.
- Avec le schedule cosinus, β_t s'effondre en fin de débruitage : les 10 derniers pas portent 0,1 % de la guidance totale.
- C'est précisément là que le modèle fixe les détails du plan, et il peut alors le ramener dans la zone.

![Facteurs de guidance au cours du débruitage](rapport_figures/guidance_schedule.png)

### 2.3 Les autres outils

| Outil | Définition |
|---|---|
| **Projection finale** | Après le débruitage, quelques pas de Newton sur c, directement sur le plan, qui en sortent les points dans la zone. Ce n'est pas de la guidance : c'est un filtre appliqué à la sortie de la policy. |
| **Trajectoire PD** | Les actions sont des *consignes* de position. L'agent les suit par un contrôleur PD (k_p = 100, k_v = 20, 10 sous-pas). Ce contrôleur est linéaire, donc les positions réelles de l'agent valent exactement P = M·A + m_p·p₀ + m_v·v₀ (erreur 10⁻⁵ px). On peut donc évaluer le coût, ou projeter, sur la trajectoire **exécutée** plutôt que sur les consignes. |
| **Sélection par anticipation** | On tire K = 8 plans projetés. Chacun est exécuté dans une copie du simulateur, puis la policy continue sur 2 plans de plus, soit 24 pas au total. On garde le plan dont l'anticipation atteint la meilleure couverture, sans violation. Seul ce plan est exécuté. |

## 3. Dispositif et métriques

**Tâche.** Dans Push-T, l'agent (un disque de rayon 15 px) doit pousser un bloc en forme de T jusqu'à une position cible, dans une arène de 512 × 512 px. Les épisodes durent au plus 300 pas, à 10 Hz.

**Contraintes.** Elles sont **virtuelles** : seul l'agent est contraint, et le bloc peut traverser la zone.
- **Disque :** centre (200, 400), rayon 50 px.
- **Mur :** segment de (60, 330) à (200, 470), d'épaisseur 20 px.

**Policy.** Checkpoints officiels `train_0`, `train_1` et `train_2`.

**Métriques.**

| Métrique | Définition |
|---|---|
| **Couverture** | Aire du T qui recouvre la cible / aire de la cible. |
| **Réussite** | La couverture dépasse 95 % avant 300 pas. |
| **Violation** | Le centre de l'agent entre au moins une fois dans la zone. Pour le mur, une traversée entre deux pas compte aussi. Taux de violation = part des épisodes qui violent. |
| **SC / SV / FC / FV** | Classement de chaque épisode : **S**uccès ou **F** (échec), **C** (propre, sans violation) ou **V** (avec violation). |
| **P(SC)**, *métrique principale* | Réussite **sans** violation : la part des épisodes à la fois réussis et propres. |
| **Rétention** | Réussite avec contrainte / réussite sans contrainte. |
| **s / plan** | Temps de calcul d'un plan, sur un GPU P100. |

**Statistique.**
- Toutes les méthodes voient les mêmes conditions initiales, donc les comparaisons sont **appariées** épisode par épisode.
- Les différences sont données avec un IC 95 % par bootstrap apparié, et testées par McNemar exact avec correction de Holm.
- Les épisodes où l'agent démarre dans la zone sont exclus.

**Protocole.**
- Les configurations sont choisies sur les graines 4300000 à 4300099, avec `train_0` (n = 97).
- Elles sont confirmées sur des graines jamais utilisées (4300100 à 4300199) et les 3 modèles regroupés, soit n = 285 épisodes pour le disque et 288 pour le mur.
- Les critères de succès de chaque expérience de confirmation sont fixés avant de la lancer.

## 4. Les expériences en bref

| # | But | Résultat |
|---|---|---|
| 1 | La guidance seule suffit-elle ? | **Sur le mur, oui** : P(SC) passe de 0,31 à 0,49, avec 1 % de violation. **Sur le disque, non** : 0,18 → 0,39, mais 23 % de violation. |
| 1 bis | Marge, projection finale, best‑of‑K | La projection corrige l'extinction de la guidance, et le best‑of‑K n'aide pas. Pourtant, toutes les consignes sont hors du disque et 54 % des épisodes y entrent encore. |
| 2 | Les violations viennent-elles du suivi PD ? | **Oui, toutes.** Évaluer la guidance sur la trajectoire PD donne 0 violation et P(SC) = 0,45. Replanifier plus souvent nuit à la réussite. |
| 3 | Confirmation sur nouvelles graines et 3 modèles | Disque : guidance et projection sur la trajectoire PD, **0 violation sur 285 épisodes**, P(SC) de 0,12 à 0,47. Mur : la guidance simple suffit (0,49). |
| 4 | Ablations : DPS, backward, auto-récurrence, projection seule | **La projection de la trajectoire PD fait l'essentiel du travail.** L'auto-récurrence nuit. |
| 5 | La guidance sert-elle encore une fois la projection en place ? | **Non** : −0,01 [−0,07 ; +0,05]. Le λ de DPS ne se transfère pas d'un modèle à l'autre. La réussite reste à 0,48, contre 0,67 sans contrainte. |
| 6 | Cette perte dépend-elle de l'emplacement du disque ? | Elle dépend de l'**usage de la zone pour finir la tâche** (ρ = −0,81), pas de sa distance au T. Une zone simplement traversée ne coûte rien de significatif. |
| 7 | Sélectionner le plan par ses conséquences (simulateur) | **Toute la perte est récupérée** : disque 0,48 → 0,67, mur 0,48 → 0,64, avec 0 violation. C'est le niveau atteint sans contrainte. Borne supérieure, 4,4 fois plus lente. |
| 8 | Même sélection avec un modèle du bloc appris sur les démonstrations | *En cours.* Hors ligne, l'erreur de prédiction à 24 pas est de 4 px en médiane, contre 33 px si l'on suppose le bloc immobile. |

## 5. Résultats essentiels

Graines de confirmation, 3 modèles regroupés (n = 285 pour le disque, 288 pour le mur) :

| Méthode | Disque : P(SC) | Disque : violation | Mur : P(SC) | Mur : violation | s / plan |
|---|---|---|---|---|---|
| Sans contrainte | 0,12 | 0,80 | 0,29 | 0,56 | 7,7 |
| Guidance seule (λ = 10) | 0,23 | 0,63 | **0,49** | 0,03 | ≈ 8 |
| Projection de la trajectoire PD | 0,48 | **0,00** | 0,48 | **0,00** | 8,3 |
| + sélection par anticipation (simulateur) | **0,67** | **0,00** | **0,64** | **0,00** | 36 |
| *Réussite sans contrainte (référence)* | *0,67* | | *0,66* | | |

![Échelle des méthodes](rapport_figures/results_ladder.png)

**Lecture.**
1. **Garantir la contrainte :** il faut projeter la trajectoire **exécutée**, et non le plan. Le plan n'est pas la trajectoire : une fois les consignes corrigées, toutes les violations restantes venaient du suivi PD.
2. **La perte de réussite vient de l'intention.** La projection déforme localement un plan de 16 pas et garde donc sa stratégie. Quand cette stratégie passe par la zone (finir la tâche en poussant depuis le disque), le chemin seul ne peut plus rien corriger.
3. **La policy propose déjà de bonnes intentions.** Il manquait un critère qui juge un plan sur ses conséquences pour la tâche. Avec ce critère, la contrainte ne coûte plus rien en réussite : +0,00 [−0,06 ; +0,07] par rapport à la réussite sans contrainte.

**Exemples.** Même condition initiale, une colonne par méthode. Croix rouges : l'agent est dans la zone.
- Graine 4300100 : la projection laisse le T à 99 % de couverture jusqu'à la limite de temps, car la manœuvre finale passait par le disque.
- Graine 4300102 : avec la projection, l'agent reste bloqué contre le disque.

La sélection trouve une autre manœuvre dans les deux cas. La galerie du mur et les animations se trouvent dans `rapport_figures/`.

![Galerie, disque](rapport_figures/gallery_disk.png)

## 6. Conclusion et limites

**Conclusion.**
- Une contrainte spatiale peut être **garantie** à l'inférence par un filtre exact sur la trajectoire exécutée.
- Elle peut aussi être rendue **gratuite en réussite** en sélectionnant, parmi les plans de la policy, celui dont les conséquences sont les meilleures.
- La guidance du débruitage, point de départ du projet, n'est pas ce qui fait le travail.

**Limites.**
- Une seule tâche, en 2D, avec un contrôleur PD linéaire et connu.
- Les contraintes ne portent que sur l'agent.
- La sélection repose pour l'instant sur un simulateur parfait (expérience 8 en cours), et elle est 4,4 fois plus lente : loin du temps réel.
- La limite de 300 pas pèse sur les taux absolus, pas sur les comparaisons.
- Le modèle appris du bloc exploite deux propriétés propres à Push-T : l'agent est cinématique et le bloc quasi statique.

## 7. Reproductibilité

| Fichier | Rôle |
|---|---|
| `diffusion_policy/policy/diffusion_unet_lowdim_policy.py` | Guidance, projection finale |
| `guidance_experiment.py` | Coûts, modèle PD, rollouts, sélection par anticipation (`--lookahead_k`, `--lookahead_plans`, `--lookahead_model`) |
| `block_model.py` | Modèle du bloc appris sur les démonstrations |
| `guidance_stats.py` | Tests appariés (`--pool_models`, `--compare`) |
| `guidance_figures.py` | Figures des résultats, galeries de trajectoires (rejeu exact), animations |
| `guidance_geometry.py`, `guidance_confirm_plot.py`, `guidance_schedule.py` | Autres figures |
| `job_*.sh` | Jobs SLURM (cluster `gpu-gw.enst.fr`) |

Commandes, environnement et détail de chaque expérience : voir `rapport_detaille.md`, §15.

## Références

- Chi et al., *Diffusion Policy: Visuomotor Policy Learning via Action Diffusion*, RSS 2023.
- Dhariwal & Nichol, *Diffusion Models Beat GANs on Image Synthesis*, NeurIPS 2021.
- Janner et al., *Planning with Diffusion for Flexible Behavior Synthesis*, ICML 2022.
- Chung et al., *Diffusion Posterior Sampling for General Noisy Inverse Problems*, ICLR 2023.
- Bansal et al., *Universal Guidance for Diffusion Models*, 2023.
- Wang et al., *Inference-Time Policy Steering through Human Interactions* (ITPS), 2024.
- Xiao et al., *SafeDiffuser: Safe Planning with Diffusion Probabilistic Models*.

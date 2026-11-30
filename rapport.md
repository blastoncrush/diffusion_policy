# Contraindre une Diffusion Policy à l'inférence

*Tâche Push‑T, Diffusion Policy « lowdim » pré-entraînée (Chi et al., 2023), branche `cost-guidance`. Tous les tableaux, diagnostics et protocoles se trouvent dans `rapport_detaille.md`.*

## En bref

On impose à une policy **déjà entraînée** une contrainte spatiale qu'elle n'a jamais vue : un disque interdit, un mur, une barrière, ou un cadre dont l'agent ne doit pas sortir. Rien n'est réentraîné, tout se passe à l'inférence.

- **Garantir la contrainte.** Il faut corriger la trajectoire que l'agent va réellement suivre, et non le plan de la policy. Cette trajectoire se calcule exactement à partir du contrôleur PD. On obtient **0 violation** dans toutes les expériences, sauf pour les agents qui démarrent dans la zone.
- **Garder la réussite.** On choisit, parmi plusieurs plans de la policy, celui dont les conséquences prédites par un modèle appris sur les démonstrations sont les meilleures. Sur le disque, la réussite sans violation passe de 0,12 (policy seule) à **0,70**, pour 0,67 sans contrainte.
- **Les limites.** Quand la bonne manœuvre ne fait jamais partie des plans de la policy, il faut la lui proposer. Des contournements géométriques font passer la barrière de 0,17 à 0,32. Quand la contrainte rend la tâche impossible (un cadre serré), aucune méthode à l'inférence ne compense.
- **La guidance du débruitage,** point de départ du projet, ne fait pas le travail : elle s'éteint en fin de débruitage, et elle agit sur le plan au lieu de la trajectoire.

## 1. Le problème

**La tâche.** Dans Push‑T (Florence et al., 2021 ; Chi et al., 2023), un agent, un disque de 15 px de rayon, doit pousser un bloc en T jusqu'à une position cible, dans une arène de 512 × 512 px. Un épisode dure au plus 300 pas, à 10 Hz.

**La policy.** On utilise les trois checkpoints officiels de la Diffusion Policy lowdim. Ils sont entraînés par imitation, **sans contrainte**, et ne sont jamais modifiés.

**La contrainte.**
- C'est une zone interdite au **centre de l'agent**, ou, pour le cadre, une zone qu'il ne doit pas quitter.
- Elle est *virtuelle* : le bloc peut la traverser.
- Elle n'est connue qu'au moment de l'inférence.

![Les contraintes testées](poster/poster_11_constraints.png)

**Le critère.** La métrique principale est **P(SC)**, la part des épisodes à la fois **réussis** (couverture de la cible ≥ 95 %) et **propres** (aucune violation). Les autres métriques sont au §3.

## 2. L'inférence, étape par étape

![Une étape d'inférence](poster/poster_10_inference.png)

| Étape | Diffusion Policy d'origine | Avec la contrainte | Code |
|---|---|---|---|
| Observation | 2 dernières observations : agent + 9 points du bloc | inchangée | — |
| Débruitage | DDPM, 100 étapes, U-Net ε_θ conditionné par l'observation | inchangé ; tiré K fois (*guidance* testée, non retenue) | `diffusion_unet_lowdim_policy.py` |
| ① Projection PD | — | les consignes sont corrigées pour que la trajectoire **exécutée** reste hors de la zone | `guidance_experiment.py` |
| ② Candidats | 1 plan | K plans projetés, plus jusqu'à 8 contournements géométriques | `detour.py` |
| ③ Anticipation | — | les (M + 1) × 8 pas suivants de chaque candidat sont prédits : agent par le PD exact, bloc par un modèle appris | `block_model.py` |
| ④ Choix | — | le candidat au meilleur score est gardé | `guidance_experiment.py` |
| Exécution | 8 premières consignes via le contrôleur PD, puis replanification | inchangée | — |

### 2.1 Ce qui ne change pas

**Débruitage.**
- La policy part d'un bruit gaussien A_T sur un plan de H = 16 consignes de position.
- Elle le débruite en 100 étapes DDPM (Ho et al., 2020 ; schedule cosinus, Nichol & Dhariwal, 2021) :

  A_{t−1} = (A_t − β_t/√(1−ᾱ_t) · ε_θ(A_t, t, o)) / √α_t + σ_t z

- Le réseau ε_θ est un U-Net 1D conditionné par l'observation o (Chi et al., 2023). Ses poids ne sont jamais modifiés.

**Exécution.**
- Les 8 premières consignes du plan sont exécutées, puis la policy replanifie : c'est un horizon glissant.
- Push‑T déplace l'agent vers chaque consigne a par un contrôleur PD, en 10 sous-pas de dt = 0,01 s :

  v ← v + dt · (k_p (a − p) − k_v v),  p ← p + dt · v,  avec k_p = 100 et k_v = 20

- Ce contrôleur est **linéaire**, et l'agent est un corps cinématique : il n'est pas freiné par les contacts. Les positions réelles de l'agent valent donc exactement :

  P = M · A + m_p · p₀ + m_v · v₀

  où M, m_p et m_v sont des matrices fixes. L'erreur mesurée est de 10⁻⁵ px. **Toute la méthode repose sur cette propriété.**

### 2.2 Ce que la contrainte modifie

**Coût de la contrainte.**
- On définit un coût c(P) = Σ_k (pen_k / s)², où pen_k est la profondeur de pénétration du point k dans la zone, élargie d'une marge de 15 px (le rayon de l'agent), et s une échelle.
- Pour un obstacle fait de plusieurs pièces, les coûts s'additionnent.

**Option testée puis abandonnée : la guidance** (exp. 1 à 5).
- Elle corrige chaque étape de débruitage par le gradient du coût évalué sur le plan final estimé Â₀ (Dhariwal & Nichol, 2021 ; Janner et al., 2022 ; Chung et al., 2023 ; Bansal et al., 2024). Carvalho et al. (2023) l'utilisent déjà pour éviter des obstacles :

  ε̂ = ε_θ + λ · √(1−ᾱ_t) · ∇c(Â₀)

- **Premier défaut :** le pas effectif vaut λ · β_t/√α_t · ∇c. Avec le schedule cosinus, β_t s'effondre en fin de débruitage : les 10 dernières étapes ne portent que 0,1 % de la guidance, alors que c'est là que le plan se fixe.
- **Second défaut :** elle agit sur les consignes, pas sur la trajectoire suivie. L'agent coupe les virages, et 54 % des épisodes entrent encore dans le disque alors que toutes les consignes en sont sorties.
- Une fois l'étape ① en place, elle n'apporte plus rien de mesurable.

![La guidance s'éteint](poster/poster_1_guidance_fade.png)

**① Projection de la trajectoire exécutée (filtre de sûreté).**
- Après le débruitage, quelques pas de Gauss-Newton sur les consignes A minimisent c(M·A + m_p·p₀ + m_v·v₀). Ils déplacent le moins possible les consignes qui mènent l'agent dans la zone.
- Comme le modèle PD est exact, la trajectoire réelle respecte la contrainte : **0 violation**.
- C'est l'idée d'un filtre de sûreté, comme les fonctions barrières de contrôle (Ames et al., 2019), SafeDiffuser (Xiao et al., 2023) ou la diffusion prédictive sous contraintes (Römer et al., 2024). Ici, elle est appliquée à la trajectoire *exécutée* plutôt qu'au plan.
- **Son défaut :** elle garde l'intention du plan. Quand la stratégie de la policy passe par la zone, par exemple pour finir la tâche en poussant depuis le disque, l'agent s'arrête au bord, et la réussite chute de 0,67 à 0,48.

![Le plan n'est pas la trajectoire](poster/poster_2_plan_vs_traj.png)

**② Candidats.**
- La policy est tirée K fois, avec des bruits initiaux différents. Chaque plan est projeté (étape ①).
- **Contournements** (exp. 12 et 13) : on y ajoute jusqu'à 8 routes géométriques.
  - L'agent s'écarte de la contrainte et du bloc, puis rejoint un point autour du bloc par le plus court chemin évitant les obstacles (graphe de visibilité).
  - La policy reprend ensuite la main.
  - Ces routes proposent des manœuvres que la policy ne génère jamais, comme contourner une barrière.

**③ Anticipation.**
- Pour chaque candidat, on prédit les (M + 1) × 8 pas suivants : le candidat, puis M plans de plus générés par la policy sur les observations prédites.
- **L'agent** est prédit exactement par le PD.
- **Le bloc** est prédit par un modèle appris (`block_model.py`) :
  - C'est un MLP. Il prend en entrée le chemin de l'agent exprimé dans le repère du bloc, et prédit le déplacement du bloc dans ce même repère.
  - Une porte géométrique impose un déplacement nul quand il n'y a pas de contact.
  - Il est entraîné sur les 206 démonstrations seulement, en 12 s sur CPU, sans accès au simulateur. La méthode est donc déployable.
  - Le simulateur lui-même, utilisé comme modèle parfait, sert seulement de borne supérieure (exp. 7).

**④ Choix.**
- Chaque candidat reçoit le score suivant :

  max couverture prédite − 10 × violation prédite − 0,1 × (distance prédite du bloc à la cible) / 100 px

- Le candidat au meilleur score est exécuté. En cas d'égalité, le premier plan de la policy est gardé.
- Dans l'expérience 13, un contournement doit en plus battre le meilleur plan de la policy d'au moins 0,1.
- Cette sélection rejoint la commande prédictive par échantillonnage (MPPI, Williams et al., 2017) et le reclassement d'actions d'une policy générative par un critère externe (Nakamoto et al., 2024 ; Wang et al., 2024).

![Proposer, prédire, choisir](poster/poster_3_selection.png)

**Coût de calcul** (GPU P100, 25 épisodes en lot) :

| Configuration | Temps par plan |
|---|---|
| Policy seule | 8 s |
| + projection | 8 s |
| + sélection, 8 candidats sur 24 pas | 39 s |
| + sélection, 16 candidats sur 40 pas | 97 s |
| + contournements | 110 s |

## 3. Métriques et protocole

| Métrique | Définition |
|---|---|
| Couverture | Aire du T qui recouvre la cible, divisée par l'aire de la cible. |
| Réussite | La couverture atteint 95 % avant 300 pas. |
| Violation | Le centre de l'agent entre dans la zone, ou traverse le mur entre deux pas. Pour un cadre : il en sort après y être entré. |
| **P(SC)** | Part des épisodes à la fois réussis et sans violation. **C'est la métrique principale.** |
| Rétention | Réussite avec contrainte, divisée par la réussite sans contrainte (0,67). |

**Protocole.**
- Toutes les méthodes voient les mêmes conditions initiales : 100 graines × 3 modèles, soit environ 290 épisodes par configuration.
- Les comparaisons sont **appariées**, épisode par épisode, avec un IC 95 % par bootstrap et un test exact de McNemar.
- Les réglages sont choisis sur d'autres graines que celles des résultats.
- Les agents qui démarrent dans la zone sont exclus.

## 4. Les expériences

| # | Question | Réponse | Chiffres clés : P(SC) |
|---|---|---|---|
| 1 | La guidance seule suffit-elle ? | Sur le mur, oui. Sur le disque, non. | disque 0,18 → 0,39 avec 23 % de violation ; mur 0,31 → 0,49 |
| 2 | D'où viennent les violations restantes ? | Toutes du suivi PD : l'agent coupe les virages. | guidance sur la trajectoire PD : 0 violation, 0,45 |
| 3 | Confirmation sur de nouvelles graines et 3 modèles | Oui, avec la projection de la trajectoire PD. | disque 0,12 → 0,47, **0 violation** sur 285 épisodes |
| 4 | Quelle brique fait le travail ? | La projection PD. DPS, backward et auto-récurrence n'apportent rien. | — |
| 5 | La guidance sert-elle encore une fois la projection en place ? | Non. | −0,01 [−0,07 ; +0,05] |
| 6 | Pourquoi la projection perd-elle de la réussite ? | La zone sert à finir la tâche, et la projection garde le plan. | perte corrélée à l'usage de la zone en fin d'épisode (ρ = −0,81) |
| 7 | Choisir le plan par ses conséquences (simulateur parfait) ? | Gain net. C'est la borne supérieure. | disque 0,48 → 0,67 ; mur 0,48 → 0,64 |
| 8 | Même choix avec un modèle du bloc appris ? | Déployable : 62 % du gain du simulateur. | disque 0,60 ; mur 0,58 |
| 9 | Un cadre à ne pas quitter (380, 320 et 260 px) ? | 0 violation, mais la réussite s'effondre quand le cadre se resserre. | 0,55 / 0,32 / 0,10 (policy seule : 0,25 / 0,11 / 0,02) |
| 10 | Plus dur : cadre de 220 px, barrière au milieu | Le cadre est infaisable. La barrière n'est qu'à moitié résolue. | cadre 0,01 → 0,02 ; barrière 0,04 → 0,17 |
| 11 | Chercher plus : 16 candidats, 40 pas, terme de distance | Aide le disque, pas la barrière. Le terme de distance est neutre. | disque 0,60 → **0,70** ; barrière 0,17 → 0,18 |
| 12 | Proposer des contournements géométriques | Débloque la barrière, mais nuit au disque. | barrière 0,18 → **0,32** ; disque 0,70 → 0,61 |
| 13 | Nouveaux obstacles et contournements filtrés | En cours (§6). | — |

## 5. Résultats clés

![Réussite sans violation, par contrainte](poster/poster_5_results.png)

**1. Garantir la contrainte est résolu.** La projection de la trajectoire exécutée donne 0 violation partout : plus de 5 000 épisodes, toutes formes de zone confondues. C'est une conséquence directe du modèle PD exact.

**2. La réussite se récupère en choisissant parmi les plans.**
- Sur le disque, le mur et le grand cadre, la sélection apprise ramène P(SC) près de la réussite sans contrainte : 0,70, 0,58 et 0,55, pour 0,67.
- Le modèle appris rattrape le simulateur parfait en cherchant un peu plus : 16 candidats contre 8.

![Chercher plus, proposer des contournements](poster/poster_8_search.png)

**3. Choisir ne suffit pas quand la policy ne propose jamais la bonne manœuvre.**
- Sur la barrière, 77 % des échecs ne passent jamais de l'autre côté, et chercher plus ne change rien (+0).
- Proposer explicitement des contournements fait passer la barrière de 0,18 à 0,32.
- Sur le disque, en revanche, ces contournements remplacent de bons plans de la policy sur la foi de petits avantages prédits, et coûtent 0,08. D'où le filtre testé dans l'expérience 13.

![Barrière : l'agent reste plaqué de son côté](poster/poster_9_barrier.png)

**4. Certaines contraintes rendent la tâche impossible.**
- Avec un cadre serré, finir la tâche demanderait de pousser le bloc depuis l'extérieur.
- Les échecs ont une couverture nulle, et aucune méthode à l'inférence ne les récupère : 0,02 avec le cadre de 220 px.

**Exemples.** Même condition initiale, policy seule à gauche, sélection apprise à droite. Animations : `poster/poster_7_*.gif`.

![Trajectoires](poster/poster_6_trajectories.png)

## 6. Limites et suite

**Limites.**
- **Une seule tâche,** en 2D, avec un contrôleur PD linéaire et connu. Sans modèle exact de l'agent, la garantie de l'étape ① devient approximative.
- **Le modèle du bloc** exploite deux propriétés propres à Push‑T : l'agent est cinématique et le bloc quasi statique. Son erreur s'accumule au-delà de 8 pas.
- **Le calcul :** la sélection coûte 5 à 14 fois plus qu'un plan seul (39 à 110 s par plan). La distiller dans la policy lèverait ce coût.
- **Les contournements** sont géométriques et ne connaissent pas la tâche. Ils aident là où la policy est bloquée, mais nuisent là où elle se débrouille.

**Expérience 13 (en cours, `job_exp13.sh`).**
- **Trois nouveaux obstacles**, faits de plusieurs pièces (figure du §1) :
  - **piliers :** 4 petits disques autour de la cible, soit un encombrement et des passages étroits ;
  - **cul-de-sac :** un U de 3 murs autour de la cible, ouvert en haut, où il faut entrer par l'ouverture ;
  - **barrière basse :** une longue barrière qui ne coupe pas la cible, mais que l'agent doit contourner pour suivre un bloc poussé de l'autre côté.
- **Méthodes :** policy seule ; sélection à 16 candidats ; sélection avec contournements **filtrés**, c'est-à-dire gardés seulement s'ils battent le meilleur plan de la policy d'au moins 0,1.
- **Contrôle du filtre :** on relance aussi le filtre sur le disque et la barrière, pour vérifier qu'il évite la perte sur le disque sans perdre le gain sur la barrière.

## Reproductibilité

| Fichier | Rôle |
|---|---|
| `diffusion_policy/policy/diffusion_unet_lowdim_policy.py` | Guidance, projection finale (seul fichier de la policy modifié, désactivé par défaut) |
| `guidance_experiment.py` | Coûts, modèle PD, projection, sélection, rollouts |
| `block_model.py` | Modèle du bloc appris sur les démonstrations : `python block_model.py` |
| `detour.py` | Contournements géométriques |
| `guidance_stats.py` | Tests appariés : `python guidance_stats.py -r <dossier> --pool_models` |
| `poster_figures.py`, `guidance_figures.py` | Figures du poster et du rapport |
| `job_exp*.sh` | Jobs SLURM, un par expérience |

## Références

- Chi, C., et al. *Diffusion Policy: Visuomotor Policy Learning via Action Diffusion.* RSS 2023.
- Florence, P., et al. *Implicit Behavioral Cloning.* CoRL 2021. (Origine de la tâche Push‑T.)
- Ho, J., Jain, A., Abbeel, P. *Denoising Diffusion Probabilistic Models.* NeurIPS 2020.
- Nichol, A., Dhariwal, P. *Improved Denoising Diffusion Probabilistic Models.* ICML 2021.
- Dhariwal, P., Nichol, A. *Diffusion Models Beat GANs on Image Synthesis.* NeurIPS 2021.
- Janner, M., et al. *Planning with Diffusion for Flexible Behavior Synthesis.* ICML 2022.
- Chung, H., et al. *Diffusion Posterior Sampling for General Noisy Inverse Problems.* ICLR 2023.
- Bansal, A., et al. *Universal Guidance for Diffusion Models.* ICLR 2024.
- Carvalho, J., et al. *Motion Planning Diffusion: Learning and Planning of Robot Motions with Diffusion Models.* IROS 2023.
- Xiao, W., et al. *SafeDiffuser: Safe Planning with Diffusion Probabilistic Models.* arXiv 2023.
- Römer, R., von Rohr, A., Schoellig, A. P. *Diffusion Predictive Control with Constraints.* arXiv 2024.
- Ames, A. D., et al. *Control Barrier Functions: Theory and Applications.* ECC 2019.
- Williams, G., et al. *Information Theoretic MPC for Model-Based Reinforcement Learning.* ICRA 2017.
- Nakamoto, M., et al. *Steering Your Generalists: Improving Robotic Foundation Models via Value Guidance.* CoRL 2024.
- Wang, Y., et al. *Inference-Time Policy Steering through Human Interactions.* 2024.

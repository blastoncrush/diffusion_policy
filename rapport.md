# Contraindre une Diffusion Policy à l'inférence

*Tâche Push‑T, Diffusion Policy « lowdim » pré-entraînée (Chi et al., 2023), branche `cost-guidance`. Tous les tableaux, diagnostics et protocoles se trouvent dans `rapport_detaille.md`.*

## En bref

On impose à une policy **déjà entraînée** une contrainte spatiale qu'elle n'a jamais vue : un disque interdit, un mur, une barrière, ou un cadre dont l'agent ne doit pas sortir. Rien n'est réentraîné, tout se passe à l'inférence.

- **Garantir la contrainte.** Il faut corriger la trajectoire que l'agent va réellement suivre, et non le plan de la policy. Cette trajectoire se calcule exactement à partir du contrôleur PD. On obtient **0 violation** dans toutes les expériences, sauf pour les agents qui démarrent dans la zone.
- **Garder la réussite.** On choisit, parmi plusieurs plans de la policy, celui dont les conséquences prédites par un modèle appris sur les démonstrations sont les meilleures. Sur le disque, la réussite sans violation passe de 0,12 (policy seule) à **0,73**, au niveau de la policy sans contrainte (0,67).
- **Proposer ce que la policy ne propose pas.** Quand la bonne manœuvre ne fait jamais partie des plans de la policy, comme contourner une longue barrière, on ajoute des contournements géométriques, gardés seulement s'ils battent nettement les plans de la policy. La barrière passe de 0,17 à 0,32, sans rien perdre ailleurs.
- **Les limites.** Avec un cul-de-sac, des piliers ou un cadre serré, on reste loin de la policy libre (0,15 à 0,39, contre 0,67). L'agent n'y amène jamais le bloc vers la cible, et ce n'est plus une question de choix de trajectoire.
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

### 2.3 Les trois méthodes comparées en détail

Les résultats comparent trois méthodes. Chacune ajoute quelque chose à la précédente.

| | Projection PD | Sélection · simulateur | Sélection · modèle appris |
|---|---|---|---|
| Étapes utilisées | ① | ① ② ③ ④, bloc prédit par le simulateur | ① ② ③ ④, bloc prédit par le modèle appris |
| Ce qu'il faut connaître | contrôleur PD de l'agent, géométrie de la zone | **tout l'état du simulateur** (privilégié) | contrôleur PD, géométrie de la zone, démonstrations |
| Déployable sur un vrai robot | oui | **non** (c'est une borne supérieure) | oui |
| Garantie de contrainte | oui (modèle PD exact) | oui (chaque candidat est projeté) | oui (chaque candidat est projeté) |
| P(SC), disque / mur | 0,48 / 0,48 | 0,67 / 0,64 | 0,60 / 0,58 (0,70 sur le disque avec 16 candidats) |
| Temps par plan | 8 s | 36 s | 39 s (97 s avec 16 candidats) |

#### Projection PD (`--proj_target pd --final_proj 10`)

C'est un **filtre** placé entre la policy et le robot. Il ne change pas *ce que* la policy veut faire, seulement *où* passe l'agent.

1. La policy produit un plan de 16 consignes A, débruité normalement.
2. On mesure l'état actuel de l'agent : sa position p₀ et sa vitesse v₀.
3. On calcule les positions que l'agent va réellement traverser, sous-pas par sous-pas (10 par consigne) : P(A) = M·A + m_p·p₀ + m_v·v₀. C'est exact, car le contrôleur PD de Push‑T est linéaire.
4. On évalue le coût c(P(A)), soit la somme des profondeurs de pénétration au carré, sur ces positions et non sur les consignes.
5. On fait 10 pas de descente sur A, chacun préconditionné par la diagonale de Gauss-Newton (n_sous-pas / Σ M²), amorti d'un facteur 0,5 et plafonné à s px par consigne.
   - Chaque pas recule la consigne fautive juste assez pour que l'agent ne coupe plus le virage.
   - Les consignes sans risque ne bougent pas.
6. Les 8 premières consignes corrigées sont exécutées, puis on replanifie.

**Pourquoi elle est nécessaire.** Corriger seulement les consignes ne suffit pas : l'agent suit le PD avec retard et coupe les virages. Avec des consignes toutes hors du disque, 54 % des épisodes y entraient encore (exp. 1 bis).

**Ce qu'elle ne fait pas.** Elle déforme localement le plan sans en changer la stratégie. Si la policy veut finir la tâche en poussant depuis l'intérieur du disque, l'agent s'arrête au bord et l'épisode échoue, souvent à 99 % de couverture.

#### Sélection par anticipation, avec le simulateur (`--lookahead_k 8 --lookahead_plans 2`)

Plutôt que de corriger un seul plan, on en **compare plusieurs** selon leurs conséquences.

1. La policy est tirée K = 8 fois sur la même observation, avec des bruits initiaux différents. On obtient 8 plans, souvent des stratégies différentes : pousser par la gauche, par la droite, repositionner l'agent… Chacun est projeté (projection PD), donc sans violation.
2. Pour chaque candidat, on **copie l'état complet du simulateur** Push‑T (pymunk) : position et vitesse de l'agent, pose et vitesse du bloc.
3. Dans cette copie privée, on exécute les 8 consignes du candidat. On laisse ensuite la même méthode, policy puis projection, planifier et exécuter M = 2 plans de plus. Au total, on observe 24 pas.
4. On note la couverture maximale atteinte et une éventuelle violation. Le score vaut couverture max − 10 × violation.
5. Seul le meilleur candidat est exécuté, et seulement ses 8 premières consignes. Puis on recommence.

Le simulateur prédit parfaitement les contacts entre l'agent et le bloc, mais c'est une **information privilégiée**. Sur un vrai robot, on ne dispose pas d'une copie exacte du monde. Cette variante mesure donc *combien on gagnerait au mieux* à choisir le plan : c'est une borne supérieure, pas une méthode déployable.

#### Sélection par anticipation, avec le modèle appris (`--lookahead_model data/block_model.pt`)

C'est la même procédure, mais **sans simulateur**. La copie du monde est remplacée par deux modèles.

**L'agent : le modèle PD exact.** On applique les mêmes équations qu'à l'étape ①, sous-pas par sous-pas. L'agent est cinématique : les contacts ne le freinent pas, donc cette prédiction est exacte même quand il pousse le bloc.

**Le bloc : un modèle appris** (`block_model.py`).
- Dans Push‑T, le bloc est quasi statique. Il perd sa vitesse à chaque sous-pas, et ne bouge que lorsque l'agent le pousse. Son déplacement sur un pas dépend donc seulement de sa pose et du chemin parcouru par l'agent.
- **Entrée :** les 10 positions de l'agent pendant le pas, exprimées dans le repère du bloc (20 nombres). Le modèle est ainsi invariant par translation et rotation.
- **Sortie :** le déplacement du bloc (Δx, Δy, Δθ) dans son repère.
- **Réseau :** un MLP à 3 couches cachées de 256 neurones.
- **Porte de contact :** si aucun point du chemin ne passe à moins de 18 px du T, le déplacement est exactement nul. Le bloc ne dérive donc jamais sans contact.
- **Données :** les 206 démonstrations, et rien d'autre. Les transitions sont extraites en rejouant le PD sur les actions enregistrées. L'entraînement prend 12 s sur CPU.
- **Précision, sur des démonstrations jamais vues :**

  | Horizon | Erreur médiane sur les coins du T | Bloc supposé immobile |
  |---|---|---|
  | 1 pas | 0,9 px | 4,1 px |
  | 24 pas, en boucle ouverte | 4,2 px | 33 px |

**Déroulement de l'anticipation.** À chaque pas prédit :
1. on avance l'agent par le modèle PD et le bloc par le modèle appris ;
2. on reconstruit l'observation que la policy aurait vue (agent + 9 points du bloc prédit), pour qu'elle planifie les M plans suivants ;
3. on calcule la couverture géométriquement, par l'intersection du T prédit et de la cible.

Le score et le choix sont ceux de la variante simulateur.

**Bilan.** La méthode est **déployable** : elle n'utilise que les démonstrations, le contrôleur de l'agent et la géométrie de la contrainte.
- Avec 8 candidats sur 24 pas, elle conserve 62 % du gain du simulateur.
- Ce qu'elle perd vient de l'erreur du modèle du bloc, qui s'accumule au-delà de 8 pas : sur 8 pas seulement, elle égale le simulateur (0,58 contre 0,58).
- Elle rattrape ce retard en cherchant plus. Avec 16 candidats sur 40 pas, elle atteint 0,70 sur le disque, au-dessus du simulateur à 8 candidats (0,67).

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
| 13 | Nouveaux obstacles ; contournements **filtrés** (gardés s'ils gagnent au moins 0,1 de score) | Le filtre supprime la perte sur le disque et garde les gains. **C'est la méthode finale.** | disque **0,73** ; barrière **0,32** ; barrière basse 0,24 → **0,32** ; piliers 0,39 ; U 0,15 |
| 14 | Détecter le conflit (la policy veut traverser la zone) et ne le résoudre que là | Imaginer la policy libre et viser là où elle ressort aide la barrière, mais nuit au disque sans filtre. Un horizon plus long n'apporte rien. | barrière **0,35** (+0,18) ; disque 0,63 (−0,07) ; horizon long : +0,03, n.s., pour +55 % de calcul |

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
- Sur le disque, sans filtre, ces contournements remplacent de bons plans de la policy sur la foi de petits avantages prédits, et coûtent 0,08.
- **Avec un filtre** (un contournement doit battre le meilleur plan de la policy de 0,1 de score), la perte disparaît (disque 0,73) et les gains restent : barrière 0,32, barrière basse +0,08.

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

**Ce que les expériences 13 et 14 ajoutent.**
- **Le filtre suffit.** Garder un contournement seulement s'il bat nettement les plans de la policy supprime la perte sur le disque (0,61 → 0,73, contre 0,70 sans contournement) et conserve le gain sur la barrière (0,32).
- **Détecter le conflit marche, mais il se déclenche trop souvent.**
  - Sur la barrière, la policy libre imaginée donne le meilleur score (0,35), avec 58 épisodes gagnés pour 7 perdus. C'est aussi la seule variante qui réduit vraiment l'hésitation : dans les échecs, elle tombe de 19 % à 7 % des pas. Avec les contournements filtrés, P(SC) est le même (0,32), mais les échecs hésitent toujours autant (18 %).
  - Sur le disque, en revanche, le détecteur se déclenche dans 66 % des épisodes. Sans filtre, les contournements choisis y font perdre 0,07 : 63 % des épisodes perdus en avaient suivi un.
  - Sur le cadre, aucune variante ne change ni la réussite ni l'hésitation : la manœuvre qui manque, pousser depuis l'extérieur, reste interdite.
- **Un horizon plus long ne sert à rien.** Le déclencher seulement en cas de conflit n'apporte aucun gain significatif (+0,03), pour 40 à 55 % de calcul en plus sur la barrière et le cadre.
- **Les nouveaux obstacles.** Les contournements filtrés aident la barrière basse (+0,08, p = 5·10⁻⁴), mais pas les piliers ni le U (+0,02, n.s.). Dans le U, les échecs ont une couverture nulle : le bloc n'y entre jamais, et aucune manœuvre de l'agent seul n'y change rien.

**Expérience 15 (proposée, `job_exp15.sh`) : consolider.**
- **A. Une seule méthode partout.** La méthode finale (16 candidats et contournements filtrés) est lancée sur le mur et les trois cadres, pour que le tableau final compare la même méthode sur toutes les contraintes.
- **B. Le détecteur avec le filtre.** On combine les contournements ciblés de l'expérience 14 et le filtre de l'expérience 13 : le gain sur la barrière (0,35) reste-t-il, sans la perte sur le disque ? Testé sur le disque, la barrière, la barrière basse, les piliers et le U.
- 27 tâches, environ 10 h.

**Perspective : des sous-buts pour le bloc.** Pour le U et les cadres serrés, il faudrait déplacer le bloc vers une pose intermédiaire, ce que la policy, entraînée vers une cible fixe, ne fait jamais.
- Un test rapide montre qu'on peut l'y amener. On déplace le repère de l'observation pour qu'un sous-but coïncide avec la cible, puis on ramène les actions dans le repère réel.
- Pour un sous-but décalé de (−90, +40) px et 0,4 rad, 5 épisodes sur 6 amènent le bloc à moins de 13 px du sous-but. Pour un décalage plus grand, seulement 3 sur 6.
- Des candidats « vers un sous-but » pourraient donc compléter les contournements de l'agent, à condition de savoir évaluer l'intérêt d'un sous-but au-delà de 40 pas.

## Reproductibilité

| Fichier | Rôle |
|---|---|
| `diffusion_policy/policy/diffusion_unet_lowdim_policy.py` | Guidance, projection finale (seul fichier de la policy modifié, désactivé par défaut) |
| `guidance_experiment.py` | Coûts, modèle PD, projection, sélection, rollouts |
| `block_model.py` | Modèle du bloc appris sur les démonstrations : `python block_model.py` |
| `detour.py` | Contournements géométriques |
| `hesitation.py` | Mesure de l'hésitation : `python hesitation.py -r <dossier>` |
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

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
- **Choisir le plan par ses conséquences améliore nettement la réussite, sans violation.** Parmi 8 plans proposés par la policy, on garde celui dont les 24 pas suivants, simulés, avancent le plus la tâche.
  - Avec le simulateur comme modèle parfait (borne supérieure) : disque 0,48 → 0,67, mur 0,48 → 0,64.
  - Avec un modèle du bloc appris sur les seules démonstrations, donc déployable : disque 0,60, mur 0,58. C'est 62 % du gain oracle.
- **Mais la contrainte coûte toujours environ un quart de la réussite.** La même sélection *sans* contrainte atteint 0,90 : la sélection améliore la policy en général, pas seulement face à la contrainte. À sélection égale, la rétention reste de 0,74, comme sans sélection (0,72).
- **Expérience 9, un cadre que l'agent ne doit pas quitter :** le filtre garantit encore 0 violation, sur 900 épisodes, et la sélection aide pour chaque taille de cadre. Mais plus le cadre est serré, plus la réussite s'effondre : quand le bloc est près du bord, l'agent ne peut plus le pousser depuis l'extérieur.
- **Expériences 10 et 11, contraintes plus dures et recherche plus large :**
  - Une sélection apprise plus large (16 candidats sur 40 pas) atteint **0,70 sur le disque**. Elle dépasse le simulateur parfait à 8 candidats (0,67), au prix de 2,5 fois plus de calcul.
  - Elle n'aide pas sur une longue barrière au milieu de l'écran (0,17 → 0,18) : dans 77 % des échecs, l'agent ne passe jamais de l'autre côté. La policy ne *propose* jamais le contournement, donc choisir parmi ses plans ne suffit pas.
  - L'expérience 12 ajoute donc des candidats de contournement géométriques (§7.3).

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
| **Sélection par anticipation** | On tire K = 8 plans projetés. Pour chacun, on prédit la suite : le plan, puis 2 plans de plus de la policy, soit 24 pas. On garde le plan dont la prédiction atteint la meilleure couverture, sans violation. Seul ce plan est exécuté. La prédiction vient soit d'une copie du **simulateur** (modèle parfait et privilégié, borne supérieure), soit d'un **modèle appris** (ligne suivante). |
| **Modèle appris du bloc** | L'agent est un corps cinématique, donc sa trajectoire est exacte par le PD. Le bloc est quasi statique : il ne bouge que poussé. Un MLP prédit le déplacement du bloc, dans son propre repère, à partir du chemin de l'agent. Une porte géométrique impose un déplacement nul sans contact. Il est entraîné sur les 206 démonstrations seulement, en 12 s sur CPU. |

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
| 7 | Sélectionner le plan par ses conséquences (simulateur) | **Gain net** : disque 0,48 → 0,67 (+0,19 [+0,13 ; +0,26]), mur 0,48 → 0,64 (+0,16 [+0,11 ; +0,22]), avec 0 violation. Sélectionner sur 24 pas plutôt que 8 apporte +0,09. Borne supérieure, 4,4 fois plus lente. |
| 8 | Même sélection avec le modèle appris, et contrôle sans contrainte | **Déployable et utile** : disque +0,12 [+0,06 ; +0,18], mur +0,10 [+0,04 ; +0,16], soit 62 % du gain oracle (critère ≥ 50 % rempli). Sur 8 pas, le modèle appris égale le simulateur (0,58 contre 0,58). Sur 24 pas, il perd 0,07 : l'erreur s'accumule. **Contrôle :** sans contrainte, la sélection oracle atteint 0,90. À sélection égale, la contrainte coûte donc −0,23 [−0,28 ; −0,18]. |
| 9 | Un cadre que l'agent ne doit pas quitter (3 tailles) | **0 violation** sur 900 épisodes. La sélection apprise dépasse la projection pour les 3 tailles (+0,10, +0,07, +0,04). La rétention s'effondre quand le cadre se resserre (0,68 → 0,38 → 0,09) : il faudrait pousser le bloc depuis l'extérieur (§7). |
| 10 | Deux contraintes plus dures : cadre de 220 px, barrière au milieu de l'écran | **Barrière :** la sélection apprise passe de 0,04 à 0,17 (+0,13 [+0,09 ; +0,17]) avec 0 violation, mais les échecs restent bloqués contre la barrière. **Cadre de 220 px :** infaisable (0,01 → 0,02, non significatif) (§7.1). |
| 11 | Améliorer la sélection : terme dense (distance du bloc à la cible), 16 candidats sur 40 pas | **Recherche plus large :** disque 0,60 → 0,70 (+0,10 [+0,05 ; +0,16]), cadre de 320 px 0,32 → 0,36 (+0,04 [+0,01 ; +0,08]), barrière 0,17 → 0,18 (n.s.). **Terme dense :** aucun effet mesurable (§7.2). |
| 12 | Candidats de contournement géométriques | Expérience en cours (§7.3). |

## 5. Résultats essentiels

Graines de confirmation, 3 modèles regroupés (n = 285 pour le disque, 288 pour le mur) :

| Méthode | Disque : P(SC) | Disque : violation | Mur : P(SC) | Mur : violation | s / plan |
|---|---|---|---|---|---|
| Sans contrainte | 0,12 | 0,80 | 0,29 | 0,56 | 7,7 |
| Guidance seule (λ = 10) | 0,23 | 0,63 | **0,49** | 0,03 | ≈ 8 |
| Projection de la trajectoire PD | 0,48 | **0,00** | 0,48 | **0,00** | 8,3 |
| + sélection · modèle appris (déployable) | 0,60 | **0,00** | 0,58 | **0,00** | 37 |
| + sélection · simulateur (borne supérieure) | 0,67 | **0,00** | **0,64** | **0,00** | 36 |
| + sélection · modèle appris, 16 candidats sur 40 pas (exp. 11) | **0,70** | **0,00** | — | — | 85 |
| *Réussite sans contrainte, sans sélection* | *0,67* | | *0,66* | | |
| *Réussite sans contrainte, sélection · simulateur* | *0,90* | | — | | |

![Échelle des méthodes](rapport_figures/results_ladder.png)

![Tests appariés](rapport_figures/results_tests.png)

**Lecture.**
1. **Garantir la contrainte.** Il faut projeter la trajectoire **exécutée**, et non le plan. Une fois les consignes corrigées, toutes les violations restantes venaient du suivi PD.
2. **La projection perd de la réussite parce qu'elle garde l'intention du plan.** Elle déforme localement un plan de 16 pas. Quand la stratégie choisie passe par la zone, par exemple pour finir la tâche en poussant depuis le disque, le chemin seul ne peut plus rien corriger (expérience 6).
3. **Juger un plan sur ses conséquences sur 24 pas aide, et c'est déployable.** Le modèle appris sur les démonstrations conserve 62 % du gain du simulateur, avec 0 violation. Ce qu'il perd vient de l'accumulation d'erreur au-delà de 8 pas. Ce retard se rattrape en cherchant plus : avec 16 candidats sur 40 pas, le modèle appris atteint 0,70 et dépasse le simulateur à 8 candidats (expérience 11).
4. **Ce n'est pas pour autant une solution « à la contrainte ».** La sélection améliore autant la policy sans contrainte (0,67 → 0,90). À méthode égale, le disque coûte toujours environ 25 % de la réussite. Cette part du coût est liée à l'emplacement de la zone, qui sert à finir la tâche, et aucune méthode testée ne la supprime.

**Exemples.** Même condition initiale, une colonne par méthode. Croix rouges : l'agent est dans la zone. Dans les trois cas, la projection reste propre mais échoue, souvent à 99 % de couverture quand la limite de temps tombe, parce que la manœuvre finale passait par le disque. Les deux sélections trouvent une autre manœuvre. La galerie du mur et les animations se trouvent dans `rapport_figures/`.

![Galerie, disque](rapport_figures/gallery_disk.png)

## 6. Conclusion et limites

**Conclusion.**
- Une contrainte spatiale, à éviter (disque, mur) ou à ne pas quitter (cadre), peut être **garantie** à l'inférence par un filtre exact sur la trajectoire exécutée : 0 violation sur plus de 2 500 épisodes.
- Sélectionner, parmi les plans de la policy, celui dont les conséquences prédites sont les meilleures ramène la réussite au niveau de la policy libre, sans violation.
  - Avec un modèle du bloc appris sur les démonstrations, la méthode est déployable et conserve 62 % de ce gain.
- Ce gain n'est pas propre à la contrainte : à méthode égale, une zone qui sert à finir la tâche coûte toujours environ un quart de la réussite.
- Quand la contrainte rend la tâche infaisable, par exemple avec un cadre serré et un bloc près du bord, aucune méthode à l'inférence ne compense.
- La guidance du débruitage, point de départ du projet, n'est pas ce qui fait le travail.

**Limites.**
- Une seule tâche, en 2D, avec un contrôleur PD linéaire et connu.
- Les contraintes ne portent que sur l'agent.
- La sélection coûte 4,5 fois plus de calcul (37 s par plan sur P100), et 11 fois plus dans sa version large (85 s), loin du temps réel. La distiller dans la policy lèverait ce coût.
- La sélection ne choisit que parmi les plans de la policy. Quand la bonne manœuvre n'en fait jamais partie, comme le contournement d'une longue barrière, elle ne peut rien (expérience 11).
- Le modèle appris du bloc exploite deux propriétés propres à Push-T : l'agent est cinématique et le bloc quasi statique. Son erreur s'accumule au-delà de 8 pas.
- La limite de 300 pas pèse sur les taux absolus, pas sur les comparaisons.

## 7. Expérience 9 : un cadre que l'agent ne doit pas quitter

**But.** Le disque et le mur sont des zones à *éviter*. Le cadre est une zone dont l'agent ne doit pas *sortir* : un carré centré sur la cible, comme un espace de travail limité.
- L'ensemble admissible est convexe.
- Le cadre limite surtout les poussées depuis l'extérieur.

**Définition.**
- **Violation :** le centre de l'agent sort du cadre après y être entré. Push-T place l'agent n'importe où dans [50, 450]², donc il peut démarrer dehors. Aucun épisode n'est exclu.
- **Cadres :** demi-largeur de 190, 160 et 130 px, soit des carrés de 380, 320 et 260 px. La cible tient dans ±90 px.
- **Méthodes :** policy seule, projection PD, sélection par modèle appris.
- **Échantillon :** graines de confirmation × 3 modèles, n = 300 par configuration (`job_exp9.sh`).

| Cadre | P(SC) policy seule (violation) | P(SC) projection PD | P(SC) sélection apprise | Δ sélection − projection [IC 95 %] | Rétention (projection / sélection) |
|---|---|---|---|---|---|
| 380 px | 0,25 (0,63) | 0,45 | **0,55** | +0,10 [+0,05 ; +0,15] | 0,68 / 0,83 |
| 320 px | 0,11 (0,86) | 0,25 | **0,32** | +0,07 [+0,03 ; +0,12] | 0,38 / 0,48 |
| 260 px | 0,02 (0,98) | 0,06 | **0,10** | +0,04 [+0,01 ; +0,07] | 0,09 / 0,15 |

*La réussite sans contrainte vaut 0,67 dans les trois cas. Toutes les configurations avec projection ont 0 violation.*

**Verdict des critères fixés à l'avance.**
- **H9a, remplie :** 0 violation sur les 900 épisodes avec projection. Le filtre exact s'applique aussi à une contrainte « rester dedans ».
- **H9b, remplie :** la sélection apprise dépasse la projection pour chaque cadre (p de McNemar = 5·10⁻⁴, 0,004 et 0,012 ; tous significatifs après Holm).
- **H9c, remplie :** la rétention baisse fortement quand le cadre se resserre. Elle suit la part des succès sans contrainte qui sortent du cadre : 62 %, 84 % puis 97 %.

**Pourquoi le cadre coûte autant.**
- Le coût vient de la position du **bloc**, pas de celle de l'agent. Avec le cadre de 380 px, la sélection réussit 71 % des épisodes où le bloc démarre à plus de 60 px du bord, contre 31 % quand il en est plus proche.
- Démarrer hors du cadre ne pénalise pas l'agent (0,58 contre 0,55) : il y entre, puis y reste.
- Les échecs ont une couverture maximale médiane **nulle** : le bloc n'est jamais amené vers la cible. Pour le rapprocher du centre, il faudrait passer derrière lui, donc sortir du cadre.
- Pour le disque, au contraire, les échecs étaient des quasi-succès.
- **Conclusion :** aucune méthode à l'inférence ne peut récupérer ces épisodes. Une partie importante des tâches devient *infaisable* sous la contrainte. La sélection trouve les solutions qui existent encore, sans en créer.

![Galerie, cadre de 320 px](rapport_figures/gallery_frame160.png)

### 7.1 Expérience 10 : cadre de 220 px et barrière au milieu

**But.** Pousser les deux familles de contraintes à l'extrême, en ne comparant que la policy seule et la sélection apprise (`job_exp10.sh`, n = 300 par configuration).
- **Cadre de 220 px :** la suite de la série 380 → 320 → 260 px.
- **Barrière :** y = 256, de x = 100 à 412, épaisse de 20 px. Elle coupe la cible en deux. Pour finir la tâche, l'agent doit pousser des deux côtés, donc contourner la barrière par un bout (environ 150 px de détour).

| Contrainte | P(SC) policy seule (violation) | P(SC) sélection apprise | Δ [IC 95 %] | Couverture max. médiane des échecs (sélection) |
|---|---|---|---|---|
| Barrière | 0,04 (0,93) | **0,17** | +0,13 [+0,09 ; +0,17], p = 9·10⁻⁹ | 0,28 |
| Cadre 220 px | 0,01 (0,97) | 0,02 | +0,01 [−0,01 ; +0,03], n.s. | 0,01 |

*La réussite sans contrainte vaut 0,67. La sélection a 0 violation dans les deux cas.*

**Lecture.**
- **Cadre de 220 px :** la tâche est infaisable. Seuls 2 % des succès sans contrainte restent dans le cadre, et les échecs ont une couverture nulle. C'est le point final de la série de l'expérience 9.
- **Barrière :** la contrainte reste faisable, et la sélection gagne nettement, mais la rétention n'est que de 0,26.
  - Les échecs ne sont pas nuls (couverture médiane 0,28) : l'agent pousse le bloc d'un côté, puis reste coincé contre la barrière.
  - Un contournement prend plus que les 24 pas de l'horizon de sélection. Les candidats qui partent faire le détour n'améliorent pas la couverture dans la fenêtre. Ils sont donc à égalité avec ceux qui poussent contre la barrière, et le premier candidat l'emporte.
- **Hypothèse testée ensuite (expérience 11) :** le critère de sélection, ou son horizon, empêche de choisir le détour.

![Trajectoires : policy seule et sélection apprise](poster/poster_6_trajectories.png)

### 7.2 Expérience 11 : un meilleur critère, une recherche plus large

**But.** Corriger la sélection apprise de deux façons (`job_exp11.sh`, mêmes graines, appariées avec la sélection de référence à 8 candidats sur 24 pas) :
- **Terme dense** (`--lookahead_dense 0.1`) : le score d'un candidat perd 0,1 par 100 px de distance entre le bloc prédit en fin de fenêtre et la cible. Les égalités de couverture sont alors départagées par le progrès.
- **Recherche plus large** : 16 candidats, dont chacun est anticipé sur 40 pas au lieu de 24.

| Contrainte | Référence (8 cand. · 24 pas) | + terme dense | 16 cand. · 40 pas | les deux | Δ les deux − référence [IC 95 %] |
|---|---|---|---|---|---|
| Disque | 0,60 | 0,62 | 0,69 | **0,70** | **+0,10 [+0,05 ; +0,16]**, p = 3·10⁻⁴ |
| Cadre 320 px | 0,32 | 0,31 | 0,33 | **0,36** | +0,04 [+0,01 ; +0,08], p = 0,04 |
| Barrière | 0,17 | 0,16 | 0,18 | 0,18 | +0,00 [−0,03 ; +0,04], n.s. |
| *Temps par plan (P100)* | *≈ 39 s* | *≈ 39 s* | *≈ 98 s* | *≈ 97 s* | |

*n = 285 à 300 épisodes appariés par case, 0 violation partout.*

**Verdicts.**
- **H11a, rejetée :** le terme dense ne change rien à budget égal (−0,01 à +0,03, tous n.s.).
- **H11b, remplie sur le disque seulement :** la recherche plus large gagne +0,10 sur le disque, et dépasse même le simulateur parfait à 8 candidats (0,67). Sur le cadre, le gain est faible (+0,04), il ne survit pas à une correction pour tests multiples. Sur la barrière, il est nul.
- **H11c, remplie :** rien ne se dégrade.

**Pourquoi rien n'aide sur la barrière.**
- Les échecs ont la même couverture médiane (0,28) dans les quatre configurations.
- Dans 77 % des échecs, l'agent ne passe jamais de l'autre côté de la barrière. Pendant les 100 derniers pas, il passe 66 % de son temps collé contre elle, à mi-vitesse.
- **Conclusion :** le problème n'est ni le critère ni l'horizon. La policy ne *propose* jamais le contournement, et la sélection ne peut choisir que parmi ce qu'on lui propose. Le cadre serré pose le même problème, en pire : la manœuvre qui manque, pousser depuis l'extérieur, y est interdite.

![Recherche plus large](poster/poster_8_search.png)

![Diagnostic de la barrière](poster/poster_9_barrier.png)

### 7.3 Expérience 12 (en cours) : proposer les contournements

**Idée.** Ajouter aux candidats de la policy jusqu'à 8 **routes de repositionnement géométriques** (`detour.py`, `--detour 8`) :
- l'agent s'écarte de la contrainte et du bloc, puis contourne l'obstacle (par exemple par un bout de la barrière) jusqu'à un point situé tout autour du bloc ;
- la policy reprend ensuite la main, à l'intérieur de la fenêtre d'anticipation ;
- le modèle appris juge ces candidats comme les autres, sur le même horizon. En cas d'égalité, c'est un plan de la policy qui est gardé.

La méthode reste déployable : elle n'utilise que la cinématique de l'agent et la géométrie de la contrainte. Sans détour, le code reproduit exactement les résultats précédents (vérifié).

**Hypothèses.**
- H12a : la barrière progresse nettement (critère : ≥ +0,05).
- H12b : le disque ne se dégrade pas.
- H12c : le cadre ne gagne rien, puisque les routes restent dans le cadre et ne peuvent pas créer la poussée depuis l'extérieur qui manque.

## 8. Reproductibilité

| Fichier | Rôle |
|---|---|
| `diffusion_policy/policy/diffusion_unet_lowdim_policy.py` | Guidance, projection finale |
| `guidance_experiment.py` | Coûts, modèle PD, rollouts, sélection par anticipation (`--lookahead_k`, `--lookahead_plans`, `--lookahead_model`, `--lookahead_dense`, `--detour`) |
| `detour.py` | Routes de contournement géométriques (expérience 12) |
| `block_model.py` | Modèle du bloc appris sur les démonstrations |
| `guidance_stats.py` | Tests appariés (`--pool_models`, `--compare`) |
| `guidance_figures.py` | Figures des résultats, galeries de trajectoires (rejeu exact), animations |
| `guidance_geometry.py`, `guidance_confirm_plot.py`, `guidance_schedule.py` | Autres figures |
| `poster_figures.py` | Visuels du poster (`poster/`, PDF vectoriel + PNG 300 dpi) |
| `job_*.sh` | Jobs SLURM (cluster `gpu-gw.enst.fr`) ; `job_exp9.sh` à `job_exp12.sh` pour les expériences 9 à 12 |

Commandes, environnement et détail de chaque expérience : voir `rapport_detaille.md`, §15.

## Références

- Chi et al., *Diffusion Policy: Visuomotor Policy Learning via Action Diffusion*, RSS 2023.
- Dhariwal & Nichol, *Diffusion Models Beat GANs on Image Synthesis*, NeurIPS 2021.
- Janner et al., *Planning with Diffusion for Flexible Behavior Synthesis*, ICML 2022.
- Chung et al., *Diffusion Posterior Sampling for General Noisy Inverse Problems*, ICLR 2023.
- Bansal et al., *Universal Guidance for Diffusion Models*, 2023.
- Wang et al., *Inference-Time Policy Steering through Human Interactions* (ITPS), 2024.
- Xiao et al., *SafeDiffuser: Safe Planning with Diffusion Probabilistic Models*.

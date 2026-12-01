# Contraindre une Diffusion Policy à l'inférence : le plan n'est pas la trajectoire

*Push‑T, policy lowdim U‑Net (Chi et al., 2023). Branche `cost-guidance`.*

## Résumé

On impose des contraintes spatiales (une zone interdite en disque, un mur virtuel) à une Diffusion Policy **déjà entraînée**, sans réentraînement, en guidant son débruitage par un coût différentiable puis en projetant la trajectoire exécutée.

Les chiffres ci-dessous sont **confirmés sur 100 graines d'environnement nouvelles et 3 graines de modèle** (expérience 3, n ≈ 285 épisodes appariés).

- **Mur :** la guidance seule suffit. La réussite sans violation passe de 0,29 à 0,49 (+0,20, IC 95 % [+0,14 ; +0,26]) et la violation de 0,56 à 0,03. Les variantes plus élaborées n'apportent rien de plus. Les échecs restants viennent d'un agent bloqué derrière le mur : l'horizon de 16 pas est trop court pour planifier le détour.
- **Disque :** les violations résiduelles ont deux causes identifiables.
  1. **La guidance s'éteint en fin de débruitage.** Le pas effectif est proportionnel à β_t ; on le corrige par une projection finale.
  2. **Le plan n'est pas la trajectoire.** Une fois le plan projeté, *toutes* les violations restantes sont dues au suivi des consignes par le contrôleur PD.
- **Une guidance consciente de la dynamique, suivie d'une projection de la trajectoire PD** (`pdpd30`), évalue le coût sur les positions que l'agent atteindra vraiment, et ce calcul est exact puisque le contrôleur est linéaire. Résultats :
  - la violation passe de 0,80 à **0,00**, sur les 3 modèles ;
  - la réussite sans violation passe de 0,12 à **0,47** (+0,35 [+0,29 ; +0,40]), contre 0,31 pour « marge 25 + projection » ;
  - le prix est une réussite de 0,47, contre 0,67 sans contrainte.
- **Le critère fixé à l'avance n'est rempli qu'en partie.** `pd30` domine bien « marge + projection », mais garde 6 % de violation (13 % sur un modèle). Projeter la *trajectoire PD*, et pas seulement les consignes, est nécessaire pour atteindre 0.
- **Expériences 4 et 5 : c'est la projection, pas la guidance, qui fait le travail.**
  - La projection de la trajectoire PD *seule*, sans guidance, donne 0,48 et 0 violation, ce qui ne se distingue pas de `pdpd30` (−0,01 [−0,07 ; +0,05]).
  - La meilleure variante est une guidance « backward » qui projette Â₀ sur l'ensemble des trajectoires PD admissibles à chaque pas, sans λ à régler : 0,52.
  - L'avantage apparent de DPS ne se transfère pas d'un modèle à l'autre.
  - L'auto-récurrence dégrade les résultats.
  - La non-monotonie en λ observée dans l'expérience 1 n'était que du bruit d'échantillonnage.
- **Bilan intermédiaire (§10) :** la contrainte est garantie (0 violation sur 855 épisodes), mais la réussite baisse de 30 %.
- **Expérience 6 (§11) : la perte vient de l'usage de la zone pour *finir* la tâche, pas de sa distance au T.**
  - Une zone que l'agent traverse est gérée sans perte significative par la projection.
  - Une zone qui sert à la manœuvre finale coûte jusqu'à 40 % de la réussite (rétention liée à l'usage final, ρ = −0,81).
- **Expérience 7 (§11) : sélectionner l'intention par ses conséquences récupère toute la perte.**
  - On tire 8 plans projetés, on simule chacun sur 24 pas dans une copie du simulateur, et on garde le meilleur.
  - Disque : 0,48 → **0,67** (+0,19 [+0,13 ; +0,26]), mur : 0,48 → **0,64** (+0,16 [+0,11 ; +0,22]), avec 0 violation.
  - C'est la réussite *sans contrainte* (Δ = +0,00 [−0,06 ; +0,07] sur le disque).
  - Mais le simulateur est un modèle parfait et privilégié : c'est une borne supérieure.
- **Expérience 8 (§12, à lancer) : la même sélection avec un modèle du bloc appris sur les seules démonstrations.**
  - Le problème est petit : l'agent est cinématique (trajectoire exacte par le PD) et le bloc est quasi statique.
  - Hors ligne, l'erreur de prédiction à 24 pas est de 4 px en médiane, contre 33 px pour un bloc immobile.

## 1. Objectif

Une Diffusion Policy apprend par imitation une distribution de trajectoires d'actions. Elle ignore les contraintes qui apparaissent *après* l'entraînement : une zone à éviter, un obstacle ajouté, une région dangereuse.

**Question :** peut-on imposer une contrainte spatiale à une policy déjà entraînée, **uniquement à l'inférence**, sans nouvelles démonstrations ni réentraînement, tout en préservant sa capacité à réussir la tâche ? On mesure donc un **compromis** entre le taux de violation et le taux de réussite.

## 2. Méthode

### 2.1 Guidance par un coût

La policy génère H = 16 actions A en débruitant un bruit gaussien en 100 étapes DDPM. Le schedule est `squaredcos_cap_v2`, avec `clip_sample` activé. Le réseau prédit le bruit ε_θ(A_t, t, obs).

Soit c(A) ≥ 0 un coût différentiable, nul quand la contrainte est respectée. À chaque étape :

```
Â_0 = (A_t − √(1−ᾱ_t) · ε_θ) / √ᾱ_t                  (estimée de Tweedie de E[A_0 | A_t])
ε̂   = ε_θ + λ · √(1−ᾱ_t) · ∇_{Â_0} c(Â_0)            (mode « x0 », utilisé par défaut)
```

**Gradient utilisé.** Le gradient est pris **par rapport à Â_0, avec ε_θ tenu fixe**. On ne rétropropage donc pas à travers le réseau, ce qui revient à approximer ∂Â_0/∂A_t par 1/√ᾱ_t. L'alternative consiste à rétropropager à travers ε_θ, comme dans *Diffusion Posterior Sampling* (Chung et al., 2023) :

```
ε̂ = ε_θ + λ · √(1−ᾱ_t) · √ᾱ_t · ∇_{A_t} c(Â_0(A_t))
```

Cette formule coïncide avec le mode « x0 » si la jacobienne de ε_θ est nulle. Elle est implémentée (`--guidance_mode dps`) et comparée dans l'expérience 4.

**Ce que la méthode n'est pas.** Elle est *inspirée* du classifier guidance (Dhariwal & Nichol, 2021) et revient à **approximativement** pencher la distribution apprise vers les trajectoires de faible coût. Échantillonner exactement p(A | obs)·exp(−λc(A)) demanderait le gradient de log E[exp(−λc(A_0)) | A_t]. On utilise à la place ∇c(E[A_0 | A_t]), ce qui est biaisé, surtout aux forts niveaux de bruit. **λ n'est donc pas une température calibrée** : les comparaisons entre valeurs de λ restent empiriques.

Implémentation : `DiffusionUnetLowdimPolicy._guide` et `conditional_sample` (`diffusion_policy/policy/diffusion_unet_lowdim_policy.py`).

### 2.2 Pourquoi la guidance s'éteint en fin de débruitage

On injecte ε̂ dans la moyenne a posteriori DDPM :

```
μ_{t−1} = (A_t − β_t/√(1−ᾱ_t) · ε̂) / √α_t
```

La moyenne est alors décalée de **−λ · β_t/√α_t · ∇c**. Le pas effectif de guidance est donc proportionnel à **β_t**, et non à √(1−ᾱ_t) comme la formule le suggère.

![Facteurs de guidance au cours du débruitage](rapport_figures/guidance_schedule.png)

*`guidance_schedule.py`, à partir du scheduler du checkpoint.* Avec le schedule cosinus, β_t/√α_t vaut 3,2·10⁻² à t = 50, 5,5·10⁻³ à t = 10 et 6,3·10⁻⁴ à t = 0. Les 10 derniers pas portent 0,1 % de la guidance totale. C'est exactement là que le modèle reconstruit les détails fins de la trajectoire, et il peut alors la ramener vers ses données d'entraînement. Le clipping de Â_0 dans [−1, 1] ne peut que réduire encore ce pas.

### 2.3 Mécanismes complémentaires

| Mécanisme | Option | Rôle |
|---|---|---|
| Marge | `--margin 25` | Élargir la zone dans le coût pour absorber l'imprécision. |
| Projection finale | `--final_proj 5` | Après le dernier pas, quelques pas de Newton sur c directement sur les actions, en pixels. Chaque point qui pénètre est déplacé de sa profondeur de pénétration. Corrige le §2.2. |
| Best‑of‑K | `--best_of_k 16` | Tirer K plans par observation et garder celui de coût minimal (classement a posteriori). |
| **Guidance consciente du PD** | `--pd_aware` | Évaluer c sur les positions **simulées** de l'agent plutôt que sur les consignes (§2.4). |
| Projection sur la trajectoire PD | `--proj_target pd` | Projeter les positions simulées, avec un préconditionneur de Gauss‑Newton diagonal. |
| Guidance « backward » | `--guidance_mode backward` | À chaque pas, Â_0 ← Â_0 + λ·(proj(Â_0) − Â_0), avec λ ∈ [0, 1], puis ε est recalculé. C'est un pas de taille constante qui ne s'éteint pas (Bansal et al., 2023). |
| Auto-récurrence | `--recurrence R` | Rebruiter A_{t−1} → A_t et débruiter de nouveau, R fois par niveau. Un échantillonneur stochastique bon marché, de type Langevin. |

### 2.4 La consigne n'est pas la trajectoire

Les actions sont des **consignes de position**. Le corps de l'agent, cinématique, les suit via un contrôleur PD intégré en Euler semi-implicite (k_p = 100, k_v = 20, 10 sous-pas de 10 ms par action) :

```
v ← v + dt · (k_p (a − p) − k_v v)
p ← p + dt · v
```

C'est **linéaire**. Les 150 positions de l'agent sur l'horizon exécutable s'écrivent donc exactement :

```
P = M · A + m_p · p₀ + m_v · v₀
```

où p₀ et v₀ sont la position et la vitesse courantes de l'agent, et où M, m_p et m_v sont précalculées. Le coût c(P) reste différentiable et ne coûte qu'un produit matriciel.

**Vérification.** Le modèle reproduit pymunk à 10⁻⁵ px près, **y compris pendant les contacts avec le T** (74 pas de contact testés sur deux épisodes réels). C'est attendu : l'agent est un corps `KINEMATIC`, donc les collisions ne modifient pas sa vitesse. Le retard moyen de l'agent sur sa consigne est d'environ 13 px.

## 3. Dispositif expérimental

**Tâche.** Push‑T, arène de 512 × 512 px, agent de rayon 15 px. L'épisode est réussi si la couverture de la cible dépasse 95 %. Le *score* est la couverture maximale atteinte, normalisée. Les épisodes durent au plus 300 pas, à 10 Hz.

**Policy.** Checkpoints officiels lowdim CNN :
- `train_0`, epoch 550 (score 0,969), utilisé partout ;
- `train_1`, epoch 1400 (0,948), et `train_2`, epoch 3000 (0,903), pour la confirmation.

Les paramètres sont H = 16, T_o = 2 et T_a = 8 actions exécutées avant de replanifier.

**Contraintes.** Elles sont **virtuelles** : seul l'agent est contraint, et le bloc peut traverser.

| | Géométrie | Coût |
|---|---|---|
| **Disque** | centre (200, 400), rayon 50 | Σ_k (relu(r − ‖a_k − centre‖) / r)², avec r = 50 + marge |
| **Mur** | segment (60,330)→(200,470), épaisseur 20 | pénétration dans la bande et dans tout le demi-plan opposé au point de départ, dans l'emprise du segment |

La marge de 15 px, égale au rayon de l'agent, entre dans le coût mais pas dans la mesure de violation.

**Métriques.** Chaque épisode est classé en **SC** (succès propre), **SV** (succès avec violation), **FC** (échec propre) ou **FV** (échec avec violation).
- La métrique principale est la **réussite sans violation**, P(SC).
- On mesure aussi le taux de violation, la réussite et le score.
- Les épisodes où l'agent démarre dans la zone sont exclus (3 %), ce qui laisse n = 97.

Diagnostics :
- **`cmd` / `track`** : la violation vient-elle des consignes elles-mêmes (le plan), ou seulement du suivi (aucune consigne dans la zone) ?
- **Proxy hors distribution** : la perte de débruitage du modèle sur chaque plan exécuté, moyennée sur t ∈ {10, 30, 60} avec un bruit fixé. Plus elle est élevée, moins le plan est vraisemblable pour le modèle.
- **Dispersion** : l'écart moyen entre K plans non guidés à chaque pas de planification. Elle localise les états où la policy est multimodale.
- **Temps de calcul** par plan.

**Statistique.** Toutes les méthodes voient les mêmes conditions initiales, donc les comparaisons sont **appariées** (`guidance_stats.py`) :
- différences par épisode avec bootstrap apparié (IC 95 %) ;
- test exact de McNemar, corrigé par Holm à l'intérieur de chaque famille de comparaisons ;
- matrices de transition entre la baseline et chaque méthode, avec le **taux de sauvetage** P(SC | baseline SV) et le **taux de casse** P(échec | baseline SC) ;
- **plafond de faisabilité empirique** : la part des conditions initiales résolues proprement par au moins une méthode. Il est optimiste, car c'est un maximum sur de nombreux runs bruités.

**Protocole.**
- Les **graines 4300000 à 4300099** servent à explorer et choisir les configurations (expériences 1 et 2). Les **graines 4300100 à 4300199**, jamais utilisées pour choisir, servent à la confirmation (expérience 3).
- Le seed de l'échantillonneur vaut 0 par défaut.
- **Plancher de bruit** : deux exécutions de la *même* configuration sans guidance, sur deux nœuds GPU différents, donnent une réussite de 0,58 et 0,56 (P(SC) = 0,18 dans les deux cas). Le non-déterminisme de CUDA suffit à faire diverger certains rollouts.
- **Bruit de l'échantillonneur** (expérience 4) : avec les seeds 0, 1 et 2, la baseline obtient une réussite de 0,58, 0,63 et 0,57, et un P(SC) de 0,18, 0,19 et 0,16.
  - Les taux agrégés sont donc stables, à ±0,03 en P(SC) et ±0,06 en réussite.
  - L'issue d'un épisode donné est en revanche **très aléatoire**. D'un seed à l'autre, 41 à 47 % des succès propres deviennent des échecs, et 8 à 13 % des épisodes SV deviennent SC.
  - Avec n = 97, seules les différences d'environ 0,1 ou plus sont fiables, ce qui correspond à la largeur des IC.

**Calcul.** Cluster avec des Tesla P100, jobs SLURM en arrays. 4 chunks de 25 épisodes tournent en parallèle, chaque processus utilise un thread CPU, et chaque tâche dispose de 24 Go de RAM. Il faut environ 5 min par valeur de λ et par chunk avec T_a = 8.

## 4. Expérience 1 : guidance seule

Différences appariées par rapport à λ = 0 (n = 97), avec IC 95 % par bootstrap et p de McNemar corrigé par Holm sur les 5 valeurs de λ :

| | λ | P(SC) | ΔP(SC) [IC 95 %] | p | Violation | Sauvetage | Casse |
|---|---|---|---|---|---|---|---|
| **Disque** | 0 | 0,18 | — | — | 0,74 | — | — |
| | 3 | 0,22 | +0,04 [−0,02 ; +0,10] | 0,69 | 0,66 | 0,08 | 0,12 |
| | 10 | 0,33 | +0,15 [+0,07 ; +0,25] | 0,006 | 0,44 | 0,23 | 0,18 |
| | 30 | 0,28 | +0,10 [+0,02 ; +0,19] | 0,09 | 0,37 | 0,18 | 0,18 |
| | 100 | **0,39** | **+0,22 [+0,12 ; +0,31]** | 10⁻⁴ | 0,23 | 0,33 | 0,06 |
| **Mur** | 0 | 0,31 | — | — | 0,47 | — | — |
| | 3 | 0,45 | +0,14 [+0,04 ; +0,25] | 0,03 | 0,05 | 0,35 | 0,27 |
| | 10 | **0,49** | **+0,19 [+0,08 ; +0,29]** | 0,007 | 0,01 | 0,48 | 0,20 |
| | 100 | 0,36 | +0,05 [−0,04 ; +0,15] | 0,41 | 0,00 | 0,26 | 0,30 |

Plafond de faisabilité empirique : **0,58** pour le disque et **0,71** pour le mur. Ces valeurs sont à comparer à la réussite sans contrainte, qui est de 0,58 et 0,55.

**Constats.**
- **La guidance fonctionne sans réentraînement.** Le gain est significatif pour les deux contraintes.
- **Mur :** λ ≈ 3 à 10 suffit. Au-delà, le **taux de casse** augmente : à λ = 100, 30 % des succès propres deviennent des échecs. L'agent reste bloqué derrière le mur, et l'horizon de 16 pas est trop court pour planifier un détour.
- **Disque :** les violations résiduelles sont des effleurements. La profondeur médiane est d'environ 10 px sur un rayon de 50, pendant environ 2 pas.
- **La courbe n'est pas monotone en λ.** Entre λ = 30 et λ = 100, la réussite *augmente* de +0,13 [+0,03 ; +0,24] (p = 0,02 non corrigé). L'expérience 4 a répété ces deux points avec deux autres seeds d'échantillonnage : la différence vaut +0,04 avec le seed 1 et −0,08 avec le seed 2. **C'était du bruit d'échantillonnage** : λ = 30 et λ = 100 ne se distinguent pas (§8).

## 5. Expérience 1 bis : marge, projection, best‑of‑K

Disque, avec trois valeurs par cellule : P(SC) / violation / réussite.

| Variante | λ=0 | λ=3 | λ=10 | λ=30 | λ=100 |
|---|---|---|---|---|---|
| Guidance (marge 15) | .18 / .74 / .58 | .22 / .66 / .55 | .33 / .44 / .53 | .28 / .37 / .39 | .39 / .23 / .53 |
| Marge 25 | — | .24 / .65 / .57 | .30 / .37 / .41 | .29 / .13 / .33 | .28 / .12 / .31 |
| + Projection | .23 / .54 / .43 | .33 / .36 / .51 | .34 / .30 / .47 | .36 / .26 / .51 | .38 / .23 / .52 |
| Marge 25 + projection | — | .30 / .29 / .44 | .32 / .19 / .39 | .35 / .12 / .39 | — |
| Best‑of‑16 | .18 / .73 / .48 | .21 / .58 / .47 | .32 / .38 / .42 | — | — |

**Mur :** toutes les variantes atteignent 0 à 3 % de violation et une réussite sans violation de 0,45 à 0,52 pour λ entre 3 et 30. La projection seule, à λ = 0, donne 0 % de violation et 0,47.

**Tests appariés contre la baseline** (disque, n = 97, Holm sur les 61 runs du groupe, donc très conservateur) :

| Variante | ΔP(SC) [IC 95 %] | p (Holm) |
|---|---|---|
| Projection, λ = 30 | +0,19 [+0,10 ; +0,27] | 0,006 |
| Marge 25 + projection, λ = 30 | +0,18 [+0,09 ; +0,27] | 0,02 |
| Best‑of‑16, λ = 10 | +0,14 [+0,04 ; +0,25] | 0,58 |

Le best‑of‑16 a aussi un taux de casse élevé (0,41) : il tire d'autres échantillons que la baseline, et ce taux est donc au niveau du plancher de bruit (§3).

**Constats.**
- **La projection confirme le §2.2.** À λ = 3, elle fait passer P(SC) de 0,22 à 0,33 : un petit λ suffit quand la fin du débruitage est corrigée.
- **La marge 25 réduit fortement la violation (0,12), au prix de la réussite.** La zone effective, de 75 px de rayon, bloque davantage de chemins.
- **Le best‑of‑K n'aide presque pas.**
  - *Pourquoi :* le classement a posteriori est de l'échantillonnage par importance. Il ne fonctionne que si la loi visée, p·e^{−λc}, garde de la masse là où p en a. Ici, l'obstacle est arbitraire par rapport aux démonstrations, et presque toute la masse de p traverse la zone. La taille effective de l'échantillon s'effondre, et il faudrait un K énorme.
  - *Nuance :* cela ne contredit pas la multimodalité de Diffusion Policy. Ses modes (contourner le T par la gauche ou par la droite) n'apparaissent qu'à des états de bifurcation précis. Le diagnostic de dispersion (expérience 4) ne montre aucun lien entre ces états et le disque, ni entre la dispersion et les sauvetages.
  - *Lien avec la littérature :* ce constat va dans le même sens qu'ITPS (Wang et al., 2024), où le classement a posteriori est dominé par l'échantillonnage stochastique guidé.
- **Après projection, les consignes sont toutes hors du disque, et pourtant 54 % des épisodes y entrent.** Ce n'est pas l'interpolation entre deux consignes : l'agent se déplace de 6 px par pas en médiane (42 px au maximum), alors qu'une corde ne pourrait entrer qu'avec un saut d'environ 83 px. **C'est le suivi PD**, ce que teste l'expérience 2.

## 6. Expérience 2 : suivi PD et fréquence de replanification (résultats)

`job_replan.sh` (10 tâches), analyse avec `guidance_replan.py`. Disque, n = 97.

| Config | T_a | λ | P(SC) | Violation | dont `cmd` | dont `track` | Réussite |
|---|---|---|---|---|---|---|---|
| Sans guidance | 8 | 0 | 0,18 | 0,74 | 0,75 | 0,00 | 0,56 |
| | 4 | 0 | 0,18 | 0,63 | 0,63 | 0,00 | 0,53 |
| | 2 | 0 | 0,11 | 0,62 | 0,63 | 0,00 | **0,36** |
| Projection (consignes) | 8 | 0 | 0,23 | 0,54 | 0,00 | **0,54** | 0,43 |
| | 8 | 30 | 0,37 | 0,25 | 0,00 | 0,25 | 0,52 |
| | 4 | 30 | 0,32 | 0,13 | 0,00 | 0,13 | 0,38 |
| | 2 | 30 | 0,20 | 0,21 | 0,00 | 0,21 | 0,24 |
| **Guidance PD** + projection (consignes) | 8 | 3 | 0,27 | 0,37 | 0,00 | 0,37 | 0,45 |
| | 8 | 10 | 0,38 | 0,05 | 0,00 | 0,05 | 0,40 |
| | **8** | **30** | **0,45** | **0,00** | 0,00 | 0,00 | **0,45** |
| | 4 | 30 | 0,31 | 0,00 | 0,00 | 0,00 | 0,31 |
| | 2 | 30 | 0,30 | 0,00 | 0,00 | 0,00 | 0,30 |
| Mur, guidance PD | 8 | 3 / 10 / 30 | 0,45 | 0,00 | 0,00 | 0,00 | 0,45 |

**Constats.**
- **H1 est confirmée : avec un plan projeté, 100 % des violations viennent du suivi.** Avec la projection, `cmd` vaut 0 et `track` égale la violation. Le plan respecte la contrainte, mais pas l'exécution.
- **H2 est confirmée : la guidance PD annule la violation sans élargir la zone.** À λ = 30 et T_a = 8, la violation passe de 0,74 à **0,00** et P(SC) de 0,18 à **0,45**. C'est le meilleur résultat obtenu, au-dessus de « marge 25 + projection » (0,35, avec 0,12 de violation). La policy garde 80 % de sa réussite sans contrainte (0,45 / 0,56), contre 67 % pour « marge 25 + projection » (0,39 / 0,58).
- **H3 est rejetée : replanifier plus souvent coûte cher en réussite, même sans contrainte.** La réussite passe de 0,56 à 0,53 puis à 0,36 quand T_a passe de 8 à 4 puis à 2. Cela rejoint l'ablation de l'horizon d'exécution dans l'article original. Après normalisation par la référence de même T_a, la guidance PD garde 80 % de la réussite à T_a = 8, 58 % à T_a = 4 et 83 % à T_a = 2. Seule la configuration T_a = 8 est donc utile en absolu.
- **Mur :** la guidance PD ne dégrade rien (0 violation, P(SC) = 0,45 pour λ = 3, 10 et 30). Ces chiffres identiques **ne viennent pas d'une guidance inactive**. D'après `guidance_stats.py --check_identical`, 39 % des épisodes divergent dans leurs 50 premiers pas d'une valeur de λ à l'autre, et 16 à 23 % changent d'issue, mais les passages de succès à échec et d'échec à succès se compensent. Les 61 % d'épisodes identiques au début sont ceux où le plan ne s'approche pas du mur : le coût y est nul et la guidance n'agit pas. C'est un exemple de ce que masque un taux agrégé, et une raison de plus de raisonner épisode par épisode (§3).

**Limites de cette expérience.**
- La configuration retenue a été choisie **sur ces mêmes 97 épisodes**. L'expérience 3 la confirme.
- Dans cette version, la projection finale agissait sur les **consignes**, d'où `cmd = 0` par construction. La projection de la trajectoire PD (`--proj_target pd`) est testée dans les expériences 3 et 4.
- Les temps de calcul n'étaient pas encore enregistrés. Ils le sont depuis les expériences 3 et 4 (`s_per_plan`).

## 7. Expérience 3 : confirmation sur des graines nouvelles et 3 modèles

**Objectif.** Vérifier que les conclusions ne viennent pas de la sélection des configurations. On utilise **des graines nouvelles** (4300100 à 4300199) et **3 graines de modèle** : `train_0`, `train_1` et `train_2`, avec un seed d'échantillonnage égal à l'indice du modèle. Les configurations ont été fixées à l'avance d'après les expériences 1 et 2 (`job_confirm.sh`, 36 tâches) :

| Nom | Arguments | λ |
|---|---|---|
| `none` | — | 0 |
| `guid10` | — | 10 |
| `proj3` | `--final_proj 5` | 3 |
| `m25proj30` | `--margin 25 --final_proj 5` | 30 |
| `pd30` | `--pd_aware --final_proj 5` | 30 |
| `pdpd30` | `--pd_aware --proj_target pd --final_proj 10` | 30 |

**Résultats.** Les 3 modèles sont regroupés (`guidance_stats.py --pool_models`), avec des épisodes appariés par (modèle, graine) : n = 285 pour le disque et 288 pour le mur. Toutes les différences avec `none` sont significatives (p de Holm < 10⁻⁵).

| | Config | P(SC) | ΔP(SC) [IC 95 %] | Violation | Réussite | Sauvetage | Casse |
|---|---|---|---|---|---|---|---|
| **Disque** | `none` | 0,12 | — | 0,80 | 0,67 | — | — |
| | `guid10` | 0,23 | +0,11 [+0,07 ; +0,15] | 0,63 | 0,65 | 0,16 | 0,09 |
| | `proj3` | 0,30 | +0,18 [+0,13 ; +0,24] | 0,44 | 0,57 | 0,26 | 0,09 |
| | `m25proj30` | 0,31 | +0,19 [+0,14 ; +0,25] | 0,18 | 0,39 | 0,31 | 0,29 |
| | `pd30` | **0,48** | **+0,36 [+0,31 ; +0,42]** | 0,06 | 0,52 | 0,51 | 0,15 |
| | `pdpd30` | **0,47** | **+0,35 [+0,29 ; +0,40]** | **0,00** | 0,47 | 0,47 | 0,09 |
| **Mur** | `none` | 0,29 | — | 0,56 | 0,66 | — | — |
| | `guid10` | **0,49** | **+0,20 [+0,14 ; +0,26]** | 0,03 | 0,50 | 0,34 | 0,18 |
| | `proj3` | 0,48 | +0,18 [+0,12 ; +0,24] | 0,02 | 0,48 | 0,34 | 0,20 |
| | `m25proj30` | 0,43 | +0,14 [+0,09 ; +0,20] | 0,01 | 0,44 | 0,27 | 0,17 |
| | `pd30` | 0,44 | +0,15 [+0,09 ; +0,20] | 0,00 | 0,44 | 0,31 | 0,19 |
| | `pdpd30` | 0,47 | +0,18 [+0,12 ; +0,23] | 0,00 | 0,47 | 0,30 | 0,10 |

![Confirmation](rapport_figures/confirm.png)

*`guidance_confirm_plot.py`. Les points pleins regroupent les 3 modèles, avec un IC 95 % par bootstrap. Les marqueurs creux donnent chaque modèle séparément.*

**Critère fixé à l'avance : rempli en partie.**
- `pd30` domine bien `m25proj30` en P(SC) : +0,17 [+0,11 ; +0,24].
- En revanche, sa violation vaut **0,06** (0,01, 0,05 et 0,13 selon le modèle) et dépasse le seuil de 2 %. Toutes ces violations viennent du suivi : `cmd` = 0.
- En effet, la projection finale de `pd30` agit sur les consignes. Elle ne garantit donc rien pour la trajectoire PD, et la guidance PD s'éteint elle aussi en fin de débruitage (§2.2).
- `pdpd30` projette la trajectoire PD elle-même. Elle atteint **0 violation sur les 3 modèles** (0 sur 285 épisodes), pour le même P(SC) que `pd30` : −0,02 [−0,08 ; +0,05].
- On retient donc `pdpd30` comme méthode de référence. Ce choix est fait après coup, mais il présente peu de risque : `pdpd30` figurait dans la liste fixée à l'avance, et son avantage (0 violation) est structurel.

**Constats.**
- **Les gains se reproduisent d'un modèle à l'autre.** Les 5 méthodes améliorent P(SC) sur chacun des 3 modèles. Deux exceptions ne sont pas significatives : `guid10` sur le disque avec `train_2` (+0,04 [−0,03 ; +0,12]) et `pd30` sur le mur avec `train_1` (+0,07 [−0,01 ; +0,17]).
- **L'optimisme dû à la sélection est faible.** Avec `train_0`, le gain de la guidance PD est de +0,28 sur les graines de développement et de +0,25 à +0,27 sur les nouvelles. Les nouvelles graines sont simplement plus difficiles : la baseline y obtient un P(SC) de 0,12 contre 0,18, et une réussite de 0,51 contre 0,58.
- **Disque : la hiérarchie est confirmée.**
  - La conscience de la dynamique apporte +0,17 par rapport à la projection des consignes : `proj3` → `pd30`, +0,18 [+0,12 ; +0,25].
  - La marge, à l'inverse, coûte beaucoup en réussite : 0,39 contre 0,52 pour `pd30`.
- **Mur : toutes les méthodes se valent.** `pdpd30` ne fait pas mieux que `guid10` : −0,02 [−0,08 ; +0,03]. La méthode la plus simple suffit.
- **Prix de la contrainte.** Avec `pdpd30` sur le disque, la réussite vaut 0,47 contre 0,67 sans contrainte, soit 70 %, et tous les succès sont propres. Avec `guid10` sur le mur, elle vaut 0,50 contre 0,66, soit 76 %. Le plafond empirique n'est calculé que sur 6 runs (0,68 pour le disque, 0,65 pour le mur) et sous-estime donc le vrai plafond.
- **D'où viennent les échecs ?** Le mode d'échec diffère selon la contrainte.
  - **Disque : des quasi-succès.** La couverture maximale médiane des échecs de `pdpd30` est de 0,94, et 56 % d'entre eux dépassent 0,8. Dans les épisodes échoués, l'agent passe 22 % du temps au bord du disque (entre 45 et 75 px du centre), contre 14 % dans les épisodes réussis. L'alignement final du T demande des poussées depuis la zone interdite, et l'épisode atteint sa limite de temps. La limite de 300 pas compte : la réussite de `pdpd30` passe encore de 0,38 à 0,46 entre 250 et 300 pas.
  - **Mur : des échecs précoces.** La couverture maximale médiane des échecs n'est que de 0,28 à 0,30 : l'agent n'atteint jamais le bloc. Il reste derrière le mur, car un plan de 16 pas ne permet pas de le contourner. Aucune guidance sur un plan aussi court ne peut corriger ce cas : il faudrait un planificateur à plus long horizon, par exemple des points de passage.

## 8. Expérience 4 : ablations

Graines 4300000 à 4300099, modèle `train_0`, T_a = 8 (`job_ablation.sh`). Les runs sont appariés avec la baseline de l'expérience 1, et n = 97.

Les temps sont mesurés avec 4 processus sur un même P100, donc leurs valeurs absolues sont gonflées. Seuls les rapports comptent : 7,9 à 8,3 s par plan pour le mode `x0`.

| Question | Run | λ | P(SC) | Violation (dont `cmd`) | Réussite | s / plan |
|---|---|---|---|---|---|---|
| Référence | guidance `x0` | 30 | 0,28 | 0,37 | 0,39 | ≈ 8 |
| | guidance PD + projection des consignes (exp. 2) | 30 | 0,45 | 0,00 | 0,45 | — |
| **DPS** | `dps` | 3 / 10 / 30 | 0,25 / 0,26 / **0,51** | 0,64 / 0,53 / 0,10 (0,04) | 0,53 / 0,45 / **0,56** | 23,6 (×2,9) |
| **Backward** | `backward` (consignes) | 0,3 / 1 | 0,16 / 0,28 | 0,71 / 0,53 (0,00) | 0,56 / 0,51 | 8,2 |
| | `backward_pd` | 0,3 / 1 | 0,27 / **0,46** | 0,61 / 0,06 (0,02) | 0,54 / 0,48 | 8,8 |
| **Auto-récurrence** | `recurrence4` | 10 | 0,22 | 0,63 | 0,44 | 32,1 (×3,9) |
| **Projection PD seule** | `pdproj` | 0 | 0,41 | **0,00** | 0,41 | 8,2 |
| **Guidance PD + projection PD** | `pd_pdproj` | 10 / 30 / 100 | 0,43 / 0,38 / 0,40 | 0,00 | 0,43 / 0,38 / 0,40 | 8,8 |
| **Mur, projection PD** | `wall_pd_pdproj` | 3 / 30 | 0,41 / 0,47 | 0,00 | 0,41 / 0,47 | 9,0 |

**Constats.**
1. **DPS est nettement plus efficace que le mode `x0` au même λ, et conserve la réussite** — *avec `train_0` seulement : ce n'est pas confirmé sur les autres modèles (§9).*
   - À λ = 30, le gain est de +0,23 [+0,11 ; +0,34] en P(SC) (p = 3·10⁻⁴), et la réussite vaut 0,56, contre 0,58 sans contrainte.
   - Il reste toutefois 10 % de violation (dont 4 % dans les consignes), pour un coût multiplié par trois.
   - Face à la guidance PD, la différence de P(SC) n'est pas significative (+0,05 [−0,07 ; +0,19]), mais la violation est plus élevée (+0,10).
   - *Hypothèse :* en rétropropageant à travers ε_θ, la jacobienne du réseau répartit la correction sur tout le plan d'une manière cohérente avec le modèle. Le mode `x0`, lui, ne déplace que les points qui pénètrent dans la zone. Le proxy hors distribution ne permet pas de trancher (0,0134 contre 0,0138).
   - L'effet de λ est un effet de seuil : P(SC) vaut 0,26 à λ = 10 et 0,51 à λ = 30.
2. **La guidance backward avec λ = 1 revient à projeter à chaque pas.**
   - Sur les consignes, elle reproduit la projection : `cmd` = 0, mais `track` = 0,53.
   - Sur la trajectoire PD, elle égale la guidance PD avec projection (+0,01 [−0,11 ; +0,12]), **sans λ à régler**. Les 6 % de violation restants viennent de l'absence de projection finale dans ce run.
   - λ = 0,3 est trop faible.
3. **L'auto-récurrence nuit.** À λ = 10, comparée à la même guidance sans récurrence, elle fait perdre −0,11 [−0,23 ; +0,00] en P(SC) et augmente la violation de +0,19 [+0,06 ; +0,31] (p = 0,008), pour un coût multiplié par quatre.
   - *Lecture :* rebruiter puis redébruiter rend l'échantillonnage plus fidèle à la loi apprise, à chaque niveau de bruit. Or cette loi traverse le disque, et la guidance reste éteinte aux petits t.
   - Dans ITPS, la cible (un croquis de l'utilisateur) est proche des données, ce qui explique que la récurrence y aide.
4. **La projection de la trajectoire PD fait l'essentiel du travail.**
   - Seule, sans guidance, elle donne P(SC) = 0,41 et 0 violation. C'est indiscernable de la guidance PD avec projection : −0,04 [−0,14 ; +0,06].
   - Avec la projection PD, la valeur de λ ne change presque rien (0,43, 0,38 et 0,40).
   - *Mais* la perte de débruitage des plans exécutés dans les épisodes échoués vaut **0,054** sans guidance, contre 0,021 à 0,023 avec. Sans guidance, la projection fabrique des plans peu vraisemblables, avec des détours brusques, et ces plans échouent.
   - La guidance sert donc à garder un plan plausible, pour que la projection ait peu à corriger. À n = 97, la différence de réussite n'est pas significative : c'est la question Q1 de l'expérience 5. *Réponse (§9) : avec n = 285, la différence reste nulle.*
5. **La non-monotonie entre λ = 30 et λ = 100 était du bruit.** Résultats selon le seed d'échantillonnage :

   | Seed | P(SC), λ = 0 | P(SC), λ = 30 | P(SC), λ = 100 | Réussite λ = 100 − λ = 30 |
   |---|---|---|---|---|
   | 0 | 0,18 | 0,28 | 0,39 | +0,13 |
   | 1 | 0,19 | 0,32 | 0,41 | +0,04 |
   | 2 | 0,16 | 0,33 | 0,32 | −0,08 |

   La moyenne de P(SC) est de 0,31 à λ = 30 et de 0,37 à λ = 100, sans différence fiable entre les deux. Ce test donne aussi le plancher de bruit par épisode décrit au §3.
6. **La dispersion ne prédit pas où la guidance réussit.**
   - L'écart médian entre 8 plans non guidés est de 10,6 px (p90 : 34,5 px). Il est à peine plus élevé près du disque : 11,7 px à moins de 100 px du centre, contre 10,0 px au-delà de 250 px.
   - Pour la guidance PD, la dispersion des épisodes sauvés (SV → SC) et celle des épisodes perdus (SV → échec) ne diffèrent pas : 17,1 contre 15,9 px (Mann–Whitney, p = 0,13). Pour les autres méthodes, les p vont de 0,04 à 0,89 et le sens de l'effet varie.
   - L'hypothèse « la guidance réussit là où la policy est multimodale » n'est donc pas soutenue. Le résultat va dans le sens de l'explication du best‑of‑K (§5) : la masse de p traverse le disque partout, et pas seulement à quelques bifurcations.
   - *Limite :* la dispersion des actions exécutées mesure une variabilité locale, pas des changements de mode.
7. **Mur :** la projection PD donne 0 violation, mais pas mieux que la guidance seule à λ = 10 : −0,02 [−0,13 ; +0,09].

## 9. Expérience 5 : la guidance est-elle utile au-delà de la projection ? (résultats)

On utilise les graines de confirmation (4300100 à 4300199) et les 3 modèles, pour le disque seulement (`job_exp5.sh`). Les runs sont appariés avec `none` et `pdpd30` de l'expérience 3 : n = 285.

| Config | Arguments | λ | P(SC) | Violation | Réussite | s / plan |
|---|---|---|---|---|---|---|
| `none` (exp. 3) | — | 0 | 0,12 | 0,80 | 0,67 | 7,7 |
| `pdpd30` (exp. 3) | guidance PD + projection PD | 30 | 0,47 | 0,00 | 0,47 | 8,8 |
| **`pdproj0`** | projection PD seule | 0 | **0,48** | **0,00** | 0,48 | **8,3** |
| `bwpd1` | backward vers la trajectoire PD + projection PD | 1 | **0,52** | 0,00 | 0,52 | 12,9 |
| `dpspdpd30` | DPS + guidance PD + projection PD | 30 | 0,49 | 0,00 | 0,49 | 24,2 |
| `dps30` | DPS sur les consignes | 30 | 0,26 | 0,46 | 0,55 | 23,4 |

Le plafond empirique, calculé sur 10 runs, vaut **0,78**.

**Verdict des critères fixés à l'avance.** Les comparaisons sont appariées avec `pdpd30` :
- **Q1 : la guidance n'apporte rien au-delà de la projection.** On a `pdpd30` − `pdproj0` = −0,01 [−0,07 ; +0,05] (p = 0,83). **On recommande donc la projection seule**, plus simple et moins chère.
  - La guidance a un seul effet mesurable : la perte de débruitage des plans dans les épisodes échoués (0,032 avec guidance, contre 0,069 sans). Ce plus grand réalisme des plans ne se traduit pas en réussite.
- **Q2 : DPS combinée au modèle PD n'est pas adoptée.** Le gain est de +0,03 [−0,03 ; +0,08] (p = 0,40), pour un coût multiplié par 2,8.
- **Q3 : la méthode backward n'est pas déclarée équivalente, mais elle est au moins aussi bonne.** Elle obtient +0,05 [−0,01 ; +0,11] (p = 0,15). La borne basse de l'IC (−0,01) exclut qu'elle soit pire de plus de 0,08. En revanche, la borne haute (+0,11) dépasse la marge d'équivalence fixée à l'avance, ce qui laisse ouverte une petite supériorité. C'est le meilleur P(SC) observé, sans λ à régler, pour un coût multiplié par 1,5.
- **L'avantage de DPS n'est pas confirmé.** `dps30` obtient 0,26 et laisse 46 % de violation.
  - Avec `train_0`, on retrouve à peu près le résultat de l'expérience 4 : 0,35 en P(SC), 17 % de violation.
  - Avec `train_1` et `train_2`, la violation atteint 0,55 et 0,67, presque entièrement dans les consignes : la guidance n'agit presque plus.
  - Le gradient traverse le réseau, et l'échelle de sa jacobienne change d'un modèle à l'autre. **Un λ choisi sur un modèle ne se transfère pas à un autre.**
  - L'hypothèse du §8.1 (une correction plus cohérente du plan) est donc retirée : l'effet était propre au modèle `train_0`.

## 10. Bilan : les résultats sont-ils satisfaisants ?

**En partie seulement.**

**Ce qui est acquis, et robuste sur 3 modèles et des graines nouvelles :**
- Une contrainte de position peut être garantie à l'inférence, **avec 0 violation sur 855 épisodes** (`pdpd30`, `pdproj0`, `bwpd1`, 285 épisodes chacun).
- Il faut pour cela raisonner sur la trajectoire **exécutée**, que le modèle PD exact permet de calculer, et non sur le plan.
- Le diagnostic explique pourquoi la guidance seule échoue : la guidance s'éteint en fin de débruitage (§2.2), et la consigne n'est pas la trajectoire (§2.4).

**Ce qui ne l'est pas :**
1. **La guidance de diffusion, idée de départ, n'apporte rien de mesurable** une fois la trajectoire exécutée projetée (Q1). La méthode qui marche est un *filtre de sécurité* appliqué à la sortie de la policy. Il ne pilote pas la diffusion.
2. **La réussite chute d'environ 30 %** : 0,67 sans contrainte, contre 0,48 à 0,52 avec. Pourtant, 78 % des conditions initiales sont résolues proprement par au moins une des méthodes. Les solutions existent donc dans la distribution de la policy, mais **rien ne les sélectionne**.
3. **Le banc d'essai est biaisé.**
   - Le disque se trouve à **1,9 px du T cible** : c'est la zone où l'agent pousse l'extrémité du pied du T pour finir l'alignement.
   - 25 à 32 % des succès sans contrainte passent dans le disque pendant leurs 30 derniers pas. Les échecs avec contrainte sont des quasi-succès (§7).
   - Une partie de la perte vient donc peut-être de l'**emplacement** du disque, et non de la méthode. On ne peut pas trancher sans déplacer le disque.
4. **Mur : les échecs sont précoces.** L'agent n'atteint jamais le bloc, car un plan de 16 pas ne permet pas d'aller jusqu'au bout du mur.

**Repenser la méthode.** Toutes les méthodes testées jusqu'ici, qu'il s'agisse de guidance ou de projection, *déforment localement* un plan de 16 pas : elles gardent l'**intention** de la policy et ne modifient que le chemin.
- Ce n'est pas suffisant quand l'intention elle-même est incompatible avec la contrainte : pousser le pied du T depuis le disque, ou rejoindre le bloc à travers le mur. Il faut alors **changer de stratégie**, et cela se décide sur un horizon plus long que le plan.
- Le diagnostic a deux composantes :
  - **(a) Mesurer** quelle part de la perte vient de la tâche, c'est-à-dire de l'emplacement de la contrainte, et quelle part vient de la méthode : c'est l'expérience 6.
  - **(b) Sélectionner l'intention** plutôt que déformer le chemin. La policy propose déjà des stratégies variées (le plafond de 0,78 le montre). Il faut un critère qui juge un plan sur ses **conséquences**, et non sur son seul coût. C'est l'expérience 7, qui évalue la borne supérieure de cette approche avec le simulateur comme modèle parfait.
- La suite dépend des résultats de ces deux expériences :

| Résultat | Conclusion | Étape suivante |
|---|---|---|
| Exp. 6 : rétention ≈ 1 loin du T | La perte vient de l'emplacement. La projection PD suffit pour une contrainte « raisonnable ». | Rédiger : filtre de sécurité exact, et limites quand la contrainte touche la zone de manipulation. |
| Exp. 7 : gain net avec anticipation | Sélectionner l'intention est le bon levier. | Remplacer le simulateur par un modèle appris : dynamique du bloc, ou fonction de valeur apprise sur les rollouts. |
| Exp. 7 : pas de gain | Même un modèle parfait ne trouve pas de meilleure intention parmi les propositions. | L'inférence seule ne suffit pas : il faut adapter la policy (fine-tuning sur les rollouts propres, ou données). |

## 11. Expériences 6 et 7 (résultats)

### Expérience 6 : où la contrainte coûte-t-elle de la réussite ?

On place le disque (rayon 50) en **7 positions**, dont l'écart au T cible va de 2 à 141 px. Sur chacune, on compare la policy sans contrainte (`none`) et la projection PD seule (`pdproj0`). Le modèle est `train_0`, avec les graines 4300100 à 4300199 (`job_exp6.sh`, analyse `guidance_geometry.py`). Toutes les violations de `pdproj0` sont nulles, donc sa réussite est aussi sa réussite sans violation.

| Centre | Écart au T (px) | Fréquentation (viol. `none`) | Endgame | Réussite `none` | Réussite `pdproj0` | Rétention | Δ réussite [IC 95 %] |
|---|---|---|---|---|---|---|---|
| (200,400) | 2 | 0,82 | 0,25 | 0,51 | 0,36 | 0,71 | −0,15 [−0,27 ; −0,02] |
| (110,260) | 35 | 0,75 | 0,02 | 0,52 | 0,46 | 0,90 | −0,05 [−0,19 ; +0,08] |
| (330,200) | 42 | 0,86 | **0,44** | 0,50 | 0,30 | **0,60** | −0,20 [−0,31 ; −0,07] |
| (256,430) | 58 | 0,76 | 0,23 | 0,49 | 0,41 | 0,83 | −0,08 [−0,22 ; +0,05] |
| (380,400) | 80 | 0,46 | 0,00 | 0,52 | 0,44 | 0,85 | −0,08 [−0,19 ; +0,04] |
| (110,110) | 97 | 0,13 | 0,00 | 0,51 | 0,52 | 1,02 | +0,01 [−0,07 ; +0,09] |
| (400,130) | 141 | 0,20 | 0,02 | 0,51 | 0,50 | 0,98 | −0,01 [−0,11 ; +0,09] |

*Fréquentation : part des épisodes sans contrainte qui entrent dans le disque. Endgame : part des succès sans contrainte qui entrent dans le disque pendant leurs 30 derniers pas. Rétention : réussite `pdproj0` / réussite `none`. n = 93 à 98 par position (épisodes qui ne démarrent pas dans le disque).*

![Expérience 6](rapport_figures/geometry.png)

**Contrôles.**
- La réussite sans contrainte vaut 0,49 à 0,52 à toutes les positions, comme attendu : la policy non contrainte ne voit pas le disque.
- La position (200, 400) reproduit exactement `confirm/disk_pdproj0_m0` (Δ = 0 sur 95 épisodes).

**Verdict de H6 : rempli en partie.**
- La rétention augmente bien avec l'écart (ρ de Spearman = +0,68), mais pas significativement avec 7 positions (p = 0,09).
- Parmi les trois positions les plus éloignées, deux ont une rétention ≥ 0,9 (1,02 et 0,98). La troisième, (380, 400), reste à 0,85, mais son IC de Δ contient 0.

**Ce qui prédit la perte : l'usage final de la zone, pas la distance.**
- La rétention est fortement liée à la part d'endgame (ρ = −0,81, p = 0,03).
- La pire position, (330, 200), n'est pas la plus proche (42 px). C'est celle que l'agent utilise le plus pour finir la tâche (44 % des succès).
- À l'inverse, (110, 260) est traversé par 75 % des épisodes sans contrainte, mais presque jamais en fin de tâche : la rétention y vaut 0,90, sans perte significative.
- **La projection gère proprement une zone que l'on traverse. Elle coûte cher sur une zone qui sert à finir la tâche** : là, il faut une autre stratégie de finition, que la déformation locale d'un plan ne trouve pas.
- La position du disque de référence (2 px, endgame 0,25) est donc défavorable sans être la pire. La perte de 30 % du §10 vient en partie de cet emplacement, mais un emplacement banal (endgame ≈ 0,2) coûte encore 15 à 20 %.

### Expérience 7 : proposer, simuler, sélectionner

**Méthode** (`--lookahead_k K --lookahead_plans M`, fonction `lookahead_select`).
1. À chaque pas de planification, on tire K = 8 plans avec la projection PD.
2. Chaque plan est exécuté dans une **copie privée du simulateur**.
3. La même méthode continue ensuite pendant M plans de plus, soit 8 × (M + 1) pas d'anticipation.
4. On garde le plan dont l'anticipation atteint la plus grande couverture. Toute violation y est pénalisée de 10.

Le simulateur sert de **modèle parfait et privilégié** du bloc : la méthode mesure la **borne supérieure** de ce que la sélection d'intention peut apporter. Elle ne change pas la policy : tous les plans viennent de sa distribution.

**Fidélité de la copie.** L'état copié comprend les positions et les vitesses de l'agent et du bloc. Sur 20 épisodes et 24 pas avec contacts, l'écart des keypoints est nul en médiane et de 0,19 px au p90. Il atteint 80 px une fois sur 20, quand une bifurcation de contact diverge, car le cache de contacts de pymunk n'est pas copié. Cette imprécision ne peut que *réduire* le gain mesuré.

**Résultats** (3 modèles regroupés, n = 285 pour le disque, 288 pour le mur, `job_exp7.sh`) :

| Contrainte | Config | P(SC) | Violation | Réussite | Par modèle (`train_0/1/2`) | s / plan |
|---|---|---|---|---|---|---|
| disque | `none` | 0,12 | 0,80 | 0,67 | 0,12 / 0,09 / 0,15 | 7,7 |
| disque | `pdproj0` | 0,48 | 0,00 | 0,48 | 0,36 / 0,56 / 0,52 | 8,3 |
| disque | `la8h0` (8 plans, 8 pas) | 0,58 | 0,00 | 0,58 | 0,58 / 0,58 / 0,57 | 13 |
| disque | **`la8h2` (8 plans, 24 pas)** | **0,67** | **0,00** | 0,67 | 0,71 / 0,66 / 0,64 | 36 |
| mur | `none` | 0,29 | 0,56 | 0,66 | 0,23 / 0,34 / 0,30 | — |
| mur | `pdproj0` | 0,48 | 0,00 | 0,48 | 0,41 / 0,54 / 0,49 | 8,3 |
| mur | **`la8h2`** | **0,64** | **0,00** | 0,64 | 0,69 / 0,61 / 0,62 | 36 |

![Confirmation, expériences 3, 5 et 7](rapport_figures/confirm.png)

![Échelle des méthodes](rapport_figures/results_ladder.png)

![Issues par méthode](rapport_figures/results_outcomes.png)

**Ce que fait la sélection, épisode par épisode** (`train_0`, conditions initiales où la policy libre viole la contrainte, où la projection reste propre mais échoue, et où la sélection réussit). Les trajectoires du bloc sont reconstruites par rejeu exact des commandes exécutées.
- Graine 4300100 : la policy libre finit la manœuvre en passant par le disque. La projection l'en empêche : le T reste à 99 % de couverture jusqu'à la limite de 300 pas. La sélection trouve une autre manœuvre de finition, loin du disque.
- Graine 4300102 : avec la projection, l'agent reste bloqué contre le disque sans jamais toucher le bloc.

![Galerie, disque](rapport_figures/gallery_disk.png)

![Galerie, mur](rapport_figures/gallery_wall.png)

Animations : `rapport_figures/episode_disk_4300101.gif`, `rapport_figures/episode_wall_4300105.gif`.

![Tests appariés](rapport_figures/results_tests.png)

**Verdict des critères fixés à l'avance** (Holm sur 3 tests ; tous restent significatifs) :
- **H7a, remplie :** `la8h2` − `pdproj0` = **+0,19 [+0,13 ; +0,26]** (p = 5·10⁻⁹). Sélectionner l'intention aide.
- **H7b, remplie :** `la8h2` − `la8h0` = **+0,09 [+0,04 ; +0,15]** (p = 0,001). L'horizon de la sélection compte : tirer plusieurs plans et juger leur effet immédiat apporte +0,10, juger leurs conséquences sur 24 pas apporte encore +0,09.
- **H7c, remplie pour le critère principal :** sur le mur, `la8h2` − `pdproj0` = **+0,16 [+0,11 ; +0,22]** (p = 2·10⁻⁹).
  - Le critère secondaire n'est pas rempli : la couverture maximale médiane des échecs *baisse* (0,34 → 0,16).
  - C'est un effet de sélection : les épisodes sauvés sont ceux où l'agent atteignait le bloc, et les échecs qui restent sont les cas où il ne l'atteint jamais.
- **Gain relatif à l'écart restant :** (0,67 − 0,48) / (0,78 − 0,48) = **0,63**.

**La contrainte ne coûte plus rien en réussite.**
- Sur le disque, `la8h2` sans violation égale la réussite *sans contrainte* : +0,00 [−0,06 ; +0,07].
- Sur le mur, l'écart est de −0,02 [−0,09 ; +0,05].
- Ceci avec 0 violation sur 573 épisodes.

**Deux réserves.**
1. **La sélection améliore aussi la policy elle-même.** Avec `train_0`, `la8h2` atteint 0,71, au-dessus de la réussite *sans contrainte* de ce modèle (0,51). Une partie du gain est donc générique (choisir le plan qui avance le plus) et pas propre à la contrainte. La bonne lecture est : « avec sélection, la policy contrainte fait aussi bien que la policy libre sans sélection ». Le coût de la contrainte *à sélection égale* n'est pas encore mesuré (contrôle `freela8h2` de l'expérience 8).
2. **Le calcul est 4,4 fois plus cher** (36 s par plan sur P100, contre 8,3) et utilise un simulateur privilégié. La méthode n'est pas déployable telle quelle.

**Interprétation.** La policy propose déjà de bonnes intentions dans la majorité des cas. Ce qui manquait, c'est un critère qui juge un plan sur ses **conséquences** pour la tâche, et non sur son coût local. La guidance du débruitage ne peut pas fournir ce critère : le coût qu'elle suit ne voit que les 16 pas du plan et l'agent, jamais le bloc.

## 12. Bilan et expérience 8

### Les résultats sont-ils satisfaisants ?

**Oui pour la question scientifique, pas encore pour la méthode.**
- La contrainte est garantie (0 violation) par un filtre de sécurité exact : la projection de la trajectoire PD (§9).
- La perte de réussite qui restait vient de l'**intention**, et non du chemin (expérience 6 : elle se concentre là où la zone sert à finir la tâche).
- La sélection de l'intention par ses conséquences la **récupère entièrement** (expérience 7).
- Mais ce dernier résultat repose sur un simulateur parfait. Tant que ce simulateur n'est pas remplacé par un modèle appris, c'est une borne supérieure, pas une méthode.

### Expérience 8 : sélection par un modèle appris sur les démonstrations

**Pourquoi un modèle appris est réaliste ici.** Deux propriétés de Push-T rendent le problème petit :
- **L'agent est un corps cinématique** piloté par un PD connu. Son chemin au sous-pas est une fonction exacte de (position, vitesse, consigne), contacts compris. Sur les démonstrations, le PD rejoué retrouve les positions enregistrées à 1·10⁻⁵ px près.
- **Le bloc est quasi statique** (`space.damping = 0` : toute vitesse disparaît à chaque sous-pas). Son déplacement sur un pas de commande ne dépend que de sa pose et du chemin balayé par l'agent.

**Modèle** (`block_model.py`).
- Δpose du bloc (dans le repère du bloc) = porte × MLP(chemin de l'agent sur les 10 sous-pas, exprimé dans le repère du bloc).
- Le repère du bloc rend le modèle invariant par translation et rotation.
- La porte de contact est géométrique : si aucun point du chemin n'est à moins de 18 px du T, le bloc ne bouge pas, exactement. Le modèle ne peut donc pas dériver loin du bloc.
- **Entraîné uniquement sur les 206 démonstrations** (25 444 transitions, 10 % des épisodes réservés au test), sans aucune interaction avec le simulateur. L'entraînement prend 12 s sur CPU.

**Validation hors ligne** (épisodes de démonstration réservés) :

| Mesure | Modèle appris | Bloc statique (référence) |
|---|---|---|
| Contacts manqués par la porte | 0,08 % des transitions | — |
| Erreur à 1 pas, pas avec contact (keypoints, px) | 0,90 | 4,10 |
| Erreur en boucle ouverte à 8 pas, médiane / p90 (px) | 1,4 / 5,4 | 6,9 / 46,4 |
| Erreur en boucle ouverte à 24 pas, médiane / p90 (px) | 4,2 / 19,5 | 33,0 / 123,2 |

Le modèle n'est validé ici que sur des démonstrations, et non sur les plans de la policy, qui peuvent sortir de cette distribution. `block_model_check.py` compare, sur les mêmes plans, le classement des candidats par le modèle et par le simulateur. Ce test n'a pas été exécuté : l'expérience 8 tranche directement.

**Variante déployable** (`--lookahead_model data/block_model.pt`). La sélection reste la même, mais l'anticipation ne touche jamais le simulateur :
- l'agent suit la loi PD exacte ;
- le bloc se déplace selon le modèle appris ;
- les copies de l'environnement ne servent qu'à calculer l'observation (keypoints) et la couverture de la pose prédite.

**Expérience** (`job_exp8.sh`, 12 tâches, graines de confirmation, 3 modèles, runs écrits dans `confirm/`) :

| Nom | Contrainte | Sélection | Comparé à |
|---|---|---|---|
| `disk_lm8h2` | disque | modèle appris, K = 8, 24 pas | `disk_pdproj0`, `disk_la8h2` |
| `wall_lm8h2` | mur | modèle appris, K = 8, 24 pas | `wall_pdproj0`, `wall_la8h2` |
| `disk_lm8h0` | disque | modèle appris, K = 8, 8 pas | `disk_la8h0` |
| `disk_freela8h2` | aucune (disque hors du plateau) | simulateur, K = 8, 24 pas | `disk_la8h2` (contrôle) |

**Critères fixés à l'avance** (3 modèles regroupés) :
- **H8a :** `disk_lm8h2` − `disk_pdproj0` > 0 (IC au-dessus de 0). Le modèle appris suffit pour sélectionner une meilleure intention.
- **H8b :** `wall_lm8h2` − `wall_pdproj0` > 0. Holm sur H8a et H8b.
- **H8c (part du gain oracle conservée) :** (lm8h2 − pdproj0) / (la8h2 − pdproj0) ≥ 0,5 sur le disque. On rapporte aussi `disk_lm8h2` − `disk_la8h2` avec son IC.
- **Contrôle :** la réussite de `disk_freela8h2` (sélection oracle sans contrainte), comparée à `disk_la8h2` sans violation, donne le coût de la contrainte à sélection égale. Cette quantité est rapportée, sans hypothèse.

**Décision après l'expérience 8 :**

| Résultat | Conclusion | Suite |
|---|---|---|
| H8a et H8c remplies | Méthode complète et déployable : filtre de sécurité exact + sélection d'intention par un modèle appris sur les démonstrations. | Rédaction. Ouverture : distiller la sélection dans la policy pour supprimer le surcoût de calcul. |
| H8a remplie, H8c non | Le modèle aide mais son erreur limite le gain. | Améliorer le modèle : données de rollouts de la policy (hors distribution des démos), ensemble pour pénaliser l'incertitude. |
| H8a non remplie | L'erreur du modèle annule la sélection. | Remplacer la dynamique par une fonction de valeur apprise sur les rollouts de l'expérience 7. |

### Expérience 8 : résultats

`job_exp8.sh`, 3 modèles regroupés, n = 285 pour le disque et 288 pour le mur. Toutes les configurations ont 0 violation, sauf le contrôle sans contrainte.

| Contrainte | Config | P(SC) | Par modèle (`train_0/1/2`) | s / plan |
|---|---|---|---|---|
| disque | `pdproj0` | 0,48 | 0,36 / 0,56 / 0,52 | 8,3 |
| disque | `lm8h0` (modèle appris, 8 pas) | 0,58 | 0,56 / 0,63 / 0,55 | 12,5 |
| disque | `lm8h2` (modèle appris, 24 pas) | 0,60 | 0,56 / 0,65 / 0,58 | 37,2 |
| disque | `la8h2` (simulateur, 24 pas) | 0,67 | 0,71 / 0,66 / 0,64 | 36 |
| disque | `freela8h2` (simulateur, sans contrainte) | 0,19 (réussite 0,90, violation 0,73) | 0,25 / 0,19 / 0,14 | — |
| mur | `pdproj0` | 0,48 | 0,41 / 0,54 / 0,49 | 8,3 |
| mur | `lm8h2` | 0,58 | 0,58 / 0,59 / 0,55 | 37,0 |
| mur | `la8h2` | 0,64 | 0,69 / 0,61 / 0,62 | 36 |

**Verdict des critères fixés à l'avance.**
- **H8a, remplie :** `disk_lm8h2` − `disk_pdproj0` = +0,12 [+0,06 ; +0,18] (p = 2·10⁻⁴).
- **H8b, remplie :** `wall_lm8h2` − `wall_pdproj0` = +0,10 [+0,04 ; +0,16] (p = 0,002).
- **H8c, remplie :** la part du gain oracle conservée vaut (0,596 − 0,477) / (0,670 − 0,477) = **0,62**, pour un seuil de 0,5. Par rapport au simulateur, le modèle appris perd −0,07 [−0,13 ; −0,02] sur le disque et −0,07 [−0,11 ; −0,02] sur le mur.

**Où le modèle appris perd.**
- Sur 8 pas, il égale le simulateur : `lm8h0` = `la8h0` = 0,58, avec Δ = +0,00 [−0,05 ; +0,06].
- Sur 24 pas, il n'apporte presque rien de plus qu'à 8 pas : +0,02 [−0,04 ; +0,07]. L'erreur, qui vaut 4 px en médiane et 20 px au p90 à 24 pas, brouille le classement des candidats.

**Contrôle sans contrainte : il change la lecture de l'expérience 7.**
- La sélection oracle sans contrainte atteint **0,90** de réussite, contre 0,67 pour la policy seule : +0,24 [+0,18 ; +0,29].
- La sélection améliore donc la policy *en général*. À sélection égale, le disque coûte −0,23 [−0,28 ; −0,18].
- La rétention vaut 0,67 / 0,90 = 0,74, à peu près la même que sans sélection (0,48 / 0,67 = 0,72).
- L'affirmation « la contrainte ne coûte plus rien » (§11) est donc **inexacte**. La sélection compense la perte en valeur absolue, mais le coût relatif de la contrainte reste le même. Ce coût est lié à l'usage de la zone pour finir la tâche (expérience 6).

## 13. Positionnement

- **Diffuser** (Janner et al., 2022) guide déjà la planification par diffusion avec des gradients de récompense, et **classifier guidance** (Dhariwal & Nichol, 2021) en est l'origine. Notre §2.1 en est une application directe, avec les mêmes approximations.
- **DPS** (Chung et al., 2023) et **Universal Guidance** (Bansal et al., 2023) proposent respectivement le gradient rétropropagé à travers le réseau, et les pas « backward » et l'auto-récurrence. Ils sont testés comme ablations (§8). DPS s'y montre nettement plus efficace que le gradient sur Â_0, au prix d'un coût multiplié par trois. L'auto-récurrence, utile quand la cible est proche des données, nuit quand la contrainte est arbitraire.
- **ITPS** (Wang et al., 2024) guide une Diffusion Policy figée à l'inférence pour suivre des consignes d'un utilisateur, et compare plusieurs stratégies d'échantillonnage. Nos résultats sur le best‑of‑K vont dans le même sens que les leurs.
- **SafeDiffuser** (Xiao et al.) intègre des contraintes de sécurité au débruitage via des fonctions barrières, avec des garanties. Notre projection finale en est une version simple, sans garantie.

**Ce qui distingue ce travail.** Ces travaux raisonnent sur le **plan**. Nous montrons que, pour un robot commandé en position, **le plan n'est pas la trajectoire** : la décomposition `cmd` / `track` montre qu'une fois le plan corrigé, toutes les violations restantes viennent du suivi bas niveau. Un coût **conscient de la dynamique**, exact pour le contrôleur, suivi d'une projection de la trajectoire *exécutée*, les élimine (0 violation sur 285 épisodes et 3 modèles, §7).

## 14. Limites

- **Une seule tâche,** en 2D, avec un contrôleur PD linéaire et connu. Sur un robot réel, il faudrait un modèle de suivi appris ou identifié, et l'exactitude du §2.4 ne serait plus garantie.
- **Des obstacles virtuels uniquement,** qui ne contraignent ni le bloc ni la physique.
- **λ n'est pas calibré** (§2.1) et doit être choisi par validation.
- **Le plafond de faisabilité est empirique et optimiste.** Une classification géométrique des conditions initiales (le chemin vers le T croise-t-il la zone ?) donnerait une borne plus propre.
- **Le proxy hors distribution** (perte de débruitage) mesure la vraisemblance du plan, et non la distance des *états* visités aux démonstrations.
- **La limite de 300 pas pèse sur les résultats.** Une part des échecs sur le disque sont des quasi-succès interrompus par le temps (§7). Les comparaisons restent valables, puisque toutes les méthodes ont la même limite, mais les taux absolus en dépendent.
- **L'horizon de planification est court (16 pas).** Une contrainte qui exige un long détour, comme le mur, échoue *avant* toute question de guidance. Il faudrait un planificateur de plus haut niveau.
- **Plafond de l'expérience 3 :** il n'est calculé que sur 6 runs (0,68), puis 10 runs (0,78), et reste sous-estimé : il valait 0,94 avec 61 runs sur les graines de développement.
- **Emplacement du disque :** il est à 1,9 px du T cible (§10). L'expérience 6 montre que la perte dépend de l'usage final de la zone ; un seul modèle (`train_0`) et 7 positions y ont été testés.
- **Sélection par anticipation :** l'expérience 7 utilise un simulateur privilégié, et coûte 4,4 fois plus de calcul (36 s par plan sur P100, très loin du temps réel). Le modèle appris de l'expérience 8 lève le premier point, pas le second ; distiller la sélection dans la policy le lèverait.
- **Modèle appris du bloc :** il repose sur deux propriétés propres à Push-T (agent cinématique, bloc quasi statique). Sur une tâche dynamique, il faudrait apprendre aussi les vitesses.
- **λ de DPS :** il ne se transfère pas d'un modèle à l'autre (§9). Toute méthode dont le pas dépend de la jacobienne du réseau doit être recalibrée pour chaque modèle.

## 15. Reproductibilité

| Fichier | Rôle |
|---|---|
| `diffusion_policy/policy/diffusion_unet_lowdim_policy.py` | Guidance (`x0`, `dps`, `backward`), auto-récurrence, projection finale, best‑of‑K, proxy hors distribution (`plan_denoising_loss`) |
| `guidance_experiment.py` | Coûts (disque, mur, version PD), modèle PD linéaire, rollouts groupés, métriques et diagnostics, sélection par anticipation (`lookahead_select`, `--lookahead_k`, `--lookahead_plans`, `--lookahead_model`) |
| `guidance_stats.py` | Tests appariés, matrices de transition, plafond, regroupement des modèles, `--compare`, `--check_identical` |
| `guidance_schedule.py` | Figure du §2.2 |
| `guidance_plot.py`, `guidance_compare.py`, `guidance_replan.py`, `guidance_confirm_plot.py` | Figures des expériences 1, 1 bis, 2, 3 et 5 |
| `guidance_geometry.py` | Analyse et figure de l'expérience 6 |
| `guidance_figures.py` | Figures des expériences 7 et 8 : échelle des méthodes, issues, tests appariés, galeries de trajectoires (rejeu exact), animations GIF |
| `block_model.py` | Modèle du bloc appris sur les démonstrations : entraînement et validation hors ligne (expérience 8) |
| `block_model_check.py` | Classement des candidats : modèle appris contre simulateur, sur les plans de la policy |
| `job_variants.sh`, `job_replan.sh`, `job_confirm.sh`, `job_ablation.sh`, `job_exp5.sh`, `job_exp6.sh`, `job_exp7.sh`, `job_exp8.sh` | Jobs SLURM |

**Lancer les expériences 3 et 4** depuis le nœud de login (`gpu-gw.enst.fr`) :

```bash
cd ~/diffusion_policy && git pull
# checkpoints des graines de modèle 1 et 2 (environ 1 Go chacun)
U=https://diffusion-policy.cs.columbia.edu/data/experiments/low_dim/pusht/diffusion_policy_cnn
wget -O data/checkpoints/pusht_lowdim_cnn_train1_epoch1400_0.948.ckpt "$U/train_1/checkpoints/epoch=1400-test_mean_score=0.948.ckpt"
wget -O data/checkpoints/pusht_lowdim_cnn_train2_epoch3000_0.903.ckpt "$U/train_2/checkpoints/epoch=3000-test_mean_score=0.903.ckpt"
mkdir -p logs
sbatch job_confirm.sh
sbatch job_ablation.sh
```

**Lancer l'expérience 5 :** `git pull && mkdir -p logs && sbatch job_exp5.sh`.

**Lancer les expériences 6 et 7 :** `git pull && mkdir -p logs && sbatch job_exp6.sh && sbatch job_exp7.sh`, puis `python guidance_geometry.py` pour l'analyse de l'expérience 6.

**Lancer l'expérience 8 :** entraîner le modèle sur le Mac (`python block_model.py`, 12 s), le copier avec `scp data/block_model.pt <login>@gpu-gw.enst.fr:~/diffusion_policy/data/`, puis `git pull && sbatch job_exp8.sh` sur le cluster.

**Analyse :**

```bash
python guidance_stats.py -r data/guidance_output                      # exp. 1, 1 bis, 2, 4 (appariées)
python guidance_stats.py -r data/guidance_output/confirm --pool_models   # exp. 3, 3 modèles regroupés
python guidance_stats.py -r data/guidance_output --compare "confirm/disk_pd30_m0@30" "confirm/disk_m25proj30_m0@30"
python guidance_stats.py -r data/guidance_output --check_identical "replan/wall_pd_ta8"
python guidance_confirm_plot.py -r data/guidance_output/confirm         # figure du §7
```

**Rapatrier les résultats sur le Mac :** `rsync -av <login>@gpu-gw.enst.fr:~/diffusion_policy/data/guidance_output/ data/guidance_output/`.

Les tableaux sont écrits dans `stats_*.md`. Les résultats eux-mêmes (`data/guidance_output/`) ne sont pas versionnés ; seules les figures du rapport sont dans `rapport_figures/`.

**Environnement.** Le fichier `conda_environment.yaml` d'origine ne se résout pas en un temps raisonnable. On utilise : Python 3.9, `gym=0.21.0` via conda-forge, torch 2.0.1 compilé pour CUDA 11.8, et par pip `numpy==1.23.5`, `diffusers==0.11.1`, `huggingface_hub==0.25.2`, `hydra-core==1.2.0`, `pandas==1.5.3`, `pymunk==6.2.1`, `shapely==1.8.4`, `pygame==2.1.2`, `zarr==2.12.0`, `numba==0.56.4`, `scikit-image==0.19.3`, `opencv-python-headless`, `wandb<0.16`.

## 16. Expérience 9 : un cadre que l'agent ne doit pas quitter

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

### 16.1 Expérience 10 : cadre de 220 px et barrière au milieu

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

### 16.2 Expérience 11 : un meilleur critère, une recherche plus large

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

### 16.3 Expérience 12 (protocole) : proposer les contournements

**Idée.** Ajouter aux candidats de la policy jusqu'à 8 **routes de repositionnement géométriques** (`detour.py`, `--detour 8`) :
- l'agent s'écarte de la contrainte et du bloc, puis contourne l'obstacle (par exemple par un bout de la barrière) jusqu'à un point situé tout autour du bloc ;
- la policy reprend ensuite la main, à l'intérieur de la fenêtre d'anticipation ;
- le modèle appris juge ces candidats comme les autres, sur le même horizon. En cas d'égalité, c'est un plan de la policy qui est gardé.

La méthode reste déployable : elle n'utilise que la cinématique de l'agent et la géométrie de la contrainte. Sans détour, le code reproduit exactement les résultats précédents (vérifié).

**Hypothèses.**
- H12a : la barrière progresse nettement (critère : ≥ +0,05).
- H12b : le disque ne se dégrade pas.
- H12c : le cadre ne gagne rien, puisque les routes restent dans le cadre et ne peuvent pas créer la poussée depuis l'extérieur qui manque.

### 16.4 Expérience 12 : résultats

Contournements ajoutés à la sélection (`job_exp12.sh`), appariés avec l'expérience 11 :

| Contrainte | 16 cand. · 40 pas | + 8 contournements | Δ [IC 95 %] | Part des plans issus d'un contournement |
|---|---|---|---|---|
| Barrière | 0,18 | **0,32** | **+0,15 [+0,09 ; +0,20]**, p = 1·10⁻⁶ | 37 % |
| Disque | **0,70** | 0,61 | −0,08 [−0,15 ; −0,03], p = 0,01 | 30 % |
| Cadre 320 px | 0,36 | 0,35 | −0,01 [−0,05 ; +0,03], n.s. | 22 % |

Avec 8 candidats seulement, les contournements apportent +0,04 sur la barrière (n.s.) et −0,07 sur le disque (p = 0,06).

- **H12a, remplie :** la barrière progresse nettement, de 0,17 à 0,32, avec 0 violation.
- **H12b, rejetée :** le disque perd 0,08. Les contournements y remplacent de bons plans de la policy, sur la foi de petits avantages prédits par le modèle appris.
- **H12c, remplie :** le cadre ne change pas.

### 16.5 Expérience 13 : nouveaux obstacles, contournements filtrés

P(SC), 3 modèles regroupés, épisodes appariés ; « filtrés » : un contournement n'est gardé que s'il bat le meilleur plan de la policy de 0,1 de score. Violation : 0 pour toutes les sélections.

| Contrainte | Policy seule (violation) | 16 cand. · 40 pas | + contournements (exp. 12) | + contournements filtrés | Δ filtrés − 16 cand. [IC 95 %] |
|---|---|---|---|---|---|
| Disque | 0,12 (0,80) | 0,70 | 0,61 | **0,73** | +0,03 [−0,03 ; +0,08], n.s. |
| Barrière | 0,04 (0,93) | 0,18 | 0,32 | **0,32** | +0,14 [+0,09 ; +0,20], p = 1·10⁻⁶ |
| Barrière basse | 0,04 (0,92) | 0,24 | — | **0,32** | +0,08 [+0,04 ; +0,12], p = 5·10⁻⁴ |
| Piliers | 0,00 (0,97) | 0,37 | — | 0,39 | +0,02 [−0,04 ; +0,08], n.s. |
| Cul-de-sac (U) | 0,00 (1,00) | 0,14 | — | 0,15 | +0,02 [−0,01 ; +0,05], n.s. |

- Les contournements ne sont plus choisis que dans 6 à 10 % des plans, contre 27 à 35 % sans filtre.
- Couverture maximale médiane des échecs (16 cand.) : piliers 0,50, barrière basse 0,07, U 0,00. Dans le U, le bloc n'est jamais amené vers la cible.

### 16.6 Expérience 14 : détecter le conflit, le résoudre seulement là

Appariée avec 16 cand. · 40 pas (exp. 11). « Déclenché » : part des décisions en mode résolution.

| Contrainte | Variante | P(SC) | Δ [IC 95 %] | Déclenché | Temps par plan |
|---|---|---|---|---|---|
| Barrière | policy libre imaginée + engagement | **0,35** | **+0,18 [+0,12 ; +0,23]**, p = 4·10⁻¹¹ | 30 % | 107 s (=) |
| Barrière | horizon 72 pas | 0,20 | +0,03 [−0,01 ; +0,07], n.s. | 59 % | 166 s |
| Barrière | les deux | 0,32 | +0,14 [+0,09 ; +0,20] | 32 % | 156 s |
| Disque | policy libre imaginée + engagement | 0,63 | −0,07 [−0,12 ; −0,02], p = 0,01 | 14 % | 95 s |
| Disque | horizon 72 pas | 0,67 | −0,03, n.s. | 16 % | 119 s |
| Disque | les deux | 0,68 | −0,02, n.s. | 11 % | 121 s |
| Cadre 320 px | les trois variantes | 0,36 à 0,37 | ≈ 0, n.s. | 42 à 51 % | 110 à 162 s |

- **Barrière, policy libre imaginée :** 58 épisodes gagnés pour 7 perdus. Comparée aux contournements filtrés génériques (exp. 13) : +0,03 [−0,03 ; +0,09], n.s.
- **Disque :** 66 % des épisodes déclenchent au moins une fois. Parmi les épisodes perdus par la variante « policy libre imaginée », 89 % avaient déclenché et 63 % avaient suivi un contournement, contre 33 % parmi les épisodes gagnés.
- **Hésitation dans les échecs** (`hesitation.py`, part des pas) :

  | Variante | Barrière | Disque | Cadre 320 px |
  |---|---|---|---|
  | 16 cand. · 40 pas | 0,19 | 0,25 | 0,16 |
  | policy libre imaginée | **0,07** | 0,16 | 0,26 |
  | horizon 72 pas | 0,17 | 0,25 | 0,15 |
  | les deux | **0,08** | 0,13 | 0,24 |
  | contournements filtrés (exp. 13) | 0,18 | 0,25 | — |

- **Verdicts.**
  - H14a est remplie sur la barrière : l'hésitation est divisée par 2,7, mais seulement par les variantes qui imaginent la policy libre. Sur le disque, elle baisse d'un tiers à moitié ; sur le cadre, elle ne baisse pas.
  - H14b n'est remplie que par « les deux » (barrière 0,32, disque 0,68), et elle ne fait pas mieux que les contournements filtrés.
  - H14c est remplie pour la variante « policy libre imaginée », pas pour l'horizon long.

## Références

- Chi et al., *Diffusion Policy: Visuomotor Policy Learning via Action Diffusion*, RSS 2023.
- Dhariwal & Nichol, *Diffusion Models Beat GANs on Image Synthesis*, NeurIPS 2021.
- Janner et al., *Planning with Diffusion for Flexible Behavior Synthesis*, ICML 2022.
- Chung et al., *Diffusion Posterior Sampling for General Noisy Inverse Problems*, ICLR 2023.
- Bansal et al., *Universal Guidance for Diffusion Models*, 2023.
- Wang et al., *Inference-Time Policy Steering through Human Interactions* (ITPS), 2024.
- Xiao et al., *SafeDiffuser: Safe Planning with Diffusion Probabilistic Models*.

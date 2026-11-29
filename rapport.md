# Contraindre une Diffusion Policy à l'inférence : le plan n'est pas la trajectoire

*Push‑T, policy lowdim U‑Net (Chi et al., 2023). Branche `cost-guidance`.*

## Résumé

On impose des contraintes spatiales (une zone interdite en disque, un mur virtuel) à une Diffusion Policy **déjà entraînée**, sans réentraînement, en guidant son débruitage par un coût différentiable.

- **Mur :** la guidance seule suffit. La réussite sans violation passe de 0,31 à 0,49 (+0,19, IC 95 % [+0,08 ; +0,29]) et la violation tombe à 1 %.
- **Disque :** les violations résiduelles ont deux causes identifiables.
  1. **La guidance s'éteint en fin de débruitage.** Le pas effectif est proportionnel à β_t ; on le corrige par une projection finale.
  2. **Le plan n'est pas la trajectoire.** Une fois le plan projeté, *toutes* les violations restantes sont dues au suivi des consignes par le contrôleur PD.
- **Une guidance consciente de la dynamique,** qui évalue le coût sur les positions que l'agent atteindra vraiment, est exacte puisque le contrôleur est linéaire. Elle annule la violation (0,74 → 0,00) et fait passer la réussite sans violation de 0,18 à 0,45, à comparer à une réussite de 0,56 sans contrainte.
- **Ce résultat a été obtenu sur les graines qui ont servi à choisir les configurations.** Il doit être confirmé sur des graines nouvelles et sur 3 graines de modèle (expérience 3, à lancer).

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
- **La courbe n'est pas monotone en λ.** Entre λ = 30 et λ = 100, la réussite *augmente* de +0,13 [+0,03 ; +0,24] (p = 0,02 non corrigé). C'est inattendu, et peu crédible à la vue des nombreuses comparaisons faites a posteriori. L'expérience 4 répète ces deux points avec deux autres seeds d'échantillonnage pour trancher.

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

*Les tests appariés de ces variantes restent à calculer sur le cluster avec `guidance_stats.py`.*

**Constats.**
- **La projection confirme le §2.2.** À λ = 3, elle fait passer P(SC) de 0,22 à 0,33 : un petit λ suffit quand la fin du débruitage est corrigée.
- **La marge 25 réduit fortement la violation (0,12), au prix de la réussite.** La zone effective, de 75 px de rayon, bloque davantage de chemins.
- **Le best‑of‑K n'aide presque pas.**
  - *Pourquoi :* le classement a posteriori est de l'échantillonnage par importance. Il ne fonctionne que si la loi visée, p·e^{−λc}, garde de la masse là où p en a. Ici, l'obstacle est arbitraire par rapport aux démonstrations, et presque toute la masse de p traverse la zone. La taille effective de l'échantillon s'effondre, et il faudrait un K énorme.
  - *Nuance :* cela ne contredit pas la multimodalité de Diffusion Policy. Ses modes (contourner le T par la gauche ou par la droite) n'apparaissent qu'à des **états de bifurcation** précis et ne concernent pas notre disque. Le diagnostic de dispersion (expérience 4) localise ces états.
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
- **Mur :** la guidance PD ne dégrade rien (0 violation, P(SC) = 0,45). En revanche, des chiffres **identiques pour les trois λ** sont suspects. À vérifier avec `guidance_stats.py --check_identical replan/wall_pd_ta8` ; un coût PD positif et un gradient non nul ont été vérifiés pour un plan qui traverse le mur.

**Limites de cette expérience.**
- La configuration retenue a été choisie **sur ces mêmes 97 épisodes** ; elle doit être confirmée (expérience 3).
- Dans cette version, la projection finale agissait sur les **consignes**, d'où `cmd = 0` par construction. Projeter la trajectoire PD (`--proj_target pd`), seule ou avec la guidance PD, est testé dans les expériences 3 et 4.
- Les temps de calcul n'étaient pas encore enregistrés. Ils le sont désormais (`s_per_plan`).

## 7. Expérience 3 (à lancer) : confirmation

**Objectif.** Vérifier que les conclusions ne viennent pas de la sélection, en utilisant **des graines nouvelles** (4300100 à 4300199) et **3 graines de modèle** (`train_0`, `train_1` et `train_2`, avec le seed d'échantillonnage égal à l'indice du modèle).

Les configurations sont fixées à l'avance, d'après les expériences 1 à 2, pour le disque et pour le mur :

| Nom | Arguments | λ |
|---|---|---|
| `none` | — | 0 |
| `guid10` | — | 10 |
| `proj3` | `--final_proj 5` | 3 |
| `m25proj30` | `--margin 25 --final_proj 5` | 30 |
| `pd30` | `--pd_aware --final_proj 5` | 30 |
| `pdpd30` | `--pd_aware --proj_target pd --final_proj 10` | 30 |

Cela fait 36 tâches (2 contraintes × 6 configurations × 3 modèles), soit environ 1 h 30 avec la limite de 4 jobs simultanés.

**Critère de confirmation, fixé à l'avance.** Sur les 3 modèles regroupés (n ≈ 290 épisodes appariés), `pd30` doit dominer `m25proj30` en P(SC), avec un IC 95 % de la différence au-dessus de 0, et avoir une violation inférieure ou égale à 2 %.

## 8. Expérience 4 (à lancer) : ablations

Graines 4300000 à 4300099, modèle `train_0`, T_a = 8. Les runs sont appariés avec la baseline de l'expérience 1.

| Tâche | Question |
|---|---|
| `dps` (λ = 3, 10, 30) | Rétropropager à travers ε_θ change-t-il quelque chose ? Le coût est environ 4,5 fois plus élevé par plan. |
| `backward`, `backward_pd` (λ = 0,3 et 1) | Un pas de taille constante sur Â_0 remplace-t-il la projection finale ? |
| `recurrence4` (λ = 10) | Un échantillonnage stochastique (4 passes par niveau de bruit) aide-t-il, comme dans ITPS ? |
| `pdproj` (λ = 0) | La projection de la trajectoire PD *seule*, sans guidance, suffit-elle ? C'est l'équivalent de « projection seule » pour le PD. |
| `pd_pdproj` (λ = 10, 30, 100) | Guidance PD et projection PD : cohérentes, ou redondantes ? |
| `dispersion` (λ = 0, K = 8) | Où la policy est-elle multimodale ? Le best‑of‑K n'y a-t-il d'effet qu'aux états de bifurcation ? |
| `sample_seed1`, `sample_seed2` (λ = 0, 30, 100) | Variance due à l'échantillonnage. La non-monotonie entre λ = 30 et λ = 100 résiste-t-elle à un autre seed ? |
| `wall_pd_pdproj` (λ = 3, 30) | La projection PD sur le mur. |

## 9. Positionnement

- **Diffuser** (Janner et al., 2022) guide déjà la planification par diffusion avec des gradients de récompense, et **classifier guidance** (Dhariwal & Nichol, 2021) en est l'origine. Notre §2.1 en est une application directe, avec les mêmes approximations.
- **DPS** (Chung et al., 2023) et **Universal Guidance** (Bansal et al., 2023) proposent respectivement le gradient rétropropagé à travers le réseau, et les pas « backward » et l'auto-récurrence. Ils sont testés comme ablations (§8).
- **ITPS** (Wang et al., 2024) guide une Diffusion Policy figée à l'inférence pour suivre des consignes d'un utilisateur, et compare plusieurs stratégies d'échantillonnage. Nos résultats sur le best‑of‑K vont dans le même sens que les leurs.
- **SafeDiffuser** (Xiao et al.) intègre des contraintes de sécurité au débruitage via des fonctions barrières, avec des garanties. Notre projection finale en est une version simple, sans garantie.

**Ce qui distingue ce travail.** Ces travaux raisonnent sur le **plan**. Nous montrons que, pour un robot commandé en position, **le plan n'est pas la trajectoire** : la décomposition `cmd` / `track` montre qu'une fois le plan corrigé, toutes les violations restantes viennent du suivi bas niveau. Un coût **conscient de la dynamique**, exact pour le contrôleur, les élimine.

## 10. Limites

- **Une seule tâche,** en 2D, avec un contrôleur PD linéaire et connu. Sur un robot réel, il faudrait un modèle de suivi appris ou identifié, et l'exactitude du §2.4 ne serait plus garantie.
- **Des obstacles virtuels uniquement,** qui ne contraignent ni le bloc ni la physique.
- **λ n'est pas calibré** (§2.1) et doit être choisi par validation.
- **Le plafond de faisabilité est empirique et optimiste.** Une classification géométrique des conditions initiales (le chemin vers le T croise-t-il la zone ?) donnerait une borne plus propre.
- **Le proxy hors distribution** (perte de débruitage) mesure la vraisemblance du plan, et non la distance des *états* visités aux démonstrations.

## 11. Reproductibilité

| Fichier | Rôle |
|---|---|
| `diffusion_policy/policy/diffusion_unet_lowdim_policy.py` | Guidance (`x0`, `dps`, `backward`), auto-récurrence, projection finale, best‑of‑K, proxy hors distribution (`plan_denoising_loss`) |
| `guidance_experiment.py` | Coûts (disque, mur, version PD), modèle PD linéaire, rollouts groupés, métriques et diagnostics |
| `guidance_stats.py` | Tests appariés, matrices de transition, plafond, regroupement des modèles, `--compare`, `--check_identical` |
| `guidance_schedule.py` | Figure du §2.2 |
| `guidance_plot.py`, `guidance_compare.py`, `guidance_replan.py` | Figures des expériences 1, 1 bis et 2 |
| `job_variants.sh`, `job_replan.sh`, `job_confirm.sh`, `job_ablation.sh` | Jobs SLURM |

**Lancer les expériences 3 et 4** depuis le nœud de login :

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

**Analyse :**

```bash
python guidance_stats.py -r data/guidance_output                      # exp. 1, 1 bis, 2, 4 (appariées)
python guidance_stats.py -r data/guidance_output/confirm --pool_models   # exp. 3, 3 modèles regroupés
python guidance_stats.py -r data/guidance_output --compare "confirm/disk_pd30_m0@30" "confirm/disk_m25proj30_m0@30"
python guidance_stats.py -r data/guidance_output --check_identical "replan/wall_pd_ta8"
```

Les tableaux sont écrits dans `stats_*.md`. Les résultats eux-mêmes (`data/guidance_output/`) ne sont pas versionnés ; seules les figures du rapport sont dans `rapport_figures/`.

**Environnement.** Le fichier `conda_environment.yaml` d'origine ne se résout pas en un temps raisonnable. On utilise : Python 3.9, `gym=0.21.0` via conda-forge, torch 2.0.1 compilé pour CUDA 11.8, et par pip `numpy==1.23.5`, `diffusers==0.11.1`, `huggingface_hub==0.25.2`, `hydra-core==1.2.0`, `pandas==1.5.3`, `pymunk==6.2.1`, `shapely==1.8.4`, `pygame==2.1.2`, `zarr==2.12.0`, `numba==0.56.4`, `scikit-image==0.19.3`, `opencv-python-headless`, `wandb<0.16`.

## Références

- Chi et al., *Diffusion Policy: Visuomotor Policy Learning via Action Diffusion*, RSS 2023.
- Dhariwal & Nichol, *Diffusion Models Beat GANs on Image Synthesis*, NeurIPS 2021.
- Janner et al., *Planning with Diffusion for Flexible Behavior Synthesis*, ICML 2022.
- Chung et al., *Diffusion Posterior Sampling for General Noisy Inverse Problems*, ICLR 2023.
- Bansal et al., *Universal Guidance for Diffusion Models*, 2023.
- Wang et al., *Inference-Time Policy Steering through Human Interactions* (ITPS), 2024.
- Xiao et al., *SafeDiffuser: Safe Planning with Diffusion Probabilistic Models*.

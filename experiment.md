Le principe : guider par un coût au moment de l'inférence, sans réentraîner. On reprend la policy Push‑T lowdim déjà entraînée (pusht_lowdim_cnn_epoch0550_0.969.ckpt). À chaque pas de débruitage, on corrige le bruit prédit dans diffusion_unet_lowdim_policy.py (_guide) :

  ε̂ ← ε_θ + λ · √(1−ᾱ_t) · ∇_A c(Â₀)

- Â₀ est la trajectoire d'actions « propre » prédite au pas t.
- c est un coût différentiable qui pénalise la pénétration de l'agent dans une zone interdite.

C'est l'équivalent du classifier guidance : score ← score − λ∇c.

Les deux obstacles testés (guidance_experiment.py) :
- disk : une zone interdite circulaire, centre (200, 400) px, rayon 50.
- wall : un mur virtuel, le segment (60,330)→(200,470), épais de 20 px. On n'a pas le droit de le traverser, mais on peut le contourner par ses extrémités.
- Dans les deux cas, on ajoute une marge de 15 px dans le coût, ce qui correspond au rayon de l'agent.
- Ces obstacles sont virtuels : la physique de l'environnement ne change pas, on contraint seulement la trajectoire de l'agent.

Le protocole :
- On balaie λ ∈ {0, 1, 3, 10, 30, 100}, avec les mêmes graines de test (à partir de 4300000).
- On mesure le taux de réussite, le score moyen (couverture du T), le taux de violation (l'agent entre dans la zone ou traverse le mur) et la fraction du temps passée dedans.
- Résultat attendu : la violation baisse quand λ augmente, au prix d'une certaine baisse de la réussite.
- guidance_plot.py produit deux figures : guidance_vs_lambda.png, et guidance_rollouts.png qui compare λ=0 et λ=30.
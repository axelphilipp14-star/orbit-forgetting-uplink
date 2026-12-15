# Projet 12 — Apprendre sans oublier : rapport final

Rapport final, 12/12/2026, après 6 expériences sur Kaggle (10 au 12/12). Version anglaise : [REPORT.md](REPORT.md). Les plans détaillés et les notes de travail sont restés privés ; les chiffres bruts sont dans `results/`.
**Mis à jour le 15/12/2026** : phases 4 à 6 (choisir avec une vue à jour) ajoutées en section 12.

## En 3 minutes, pour quelqu'un qui ne connaît pas l'IA
- **Le problème.** Un satellite apprend une nouvelle tâche en orbite, et il oublie l'ancienne. Pour réviser, il faudrait qu'on lui renvoie des exemples depuis le sol. Mais la liaison montante est minuscule : environ 100 Ko par jour sur un nanosatellite comme SpIRIT.
- **La question.** Combien d'octets faut-il envoyer pour réparer l'oubli ? Et peut-on en envoyer moins grâce à une astuce ?
- **La réponse, en 5 points.**
  1. **L'oubli est surtout « faux ».** Le modèle sait encore reconnaître les anciennes classes ; c'est sa dernière couche, celle qui vote, qui ne les choisit plus.
  2. **Sans rien recevoir, le satellite répare déjà un peu plus de la moitié.** Avec 5 images par classe gardées à bord, bien réglées : ~57 % du réparable.
  3. **Il peut gagner encore ~6 à 7 points seul, sans un octet.** Il étiquette lui-même des images qu'il a prises, et en garde 100 par classe **au hasard**. Pas les plus sûres : celles-là sont trop faciles et n'apprennent rien.
  4. **Au-delà, il faut des images du sol** : 45 à 135 par classe pour ~90 % du réparable, soit 0,4 à 1,3 Mo, c'est-à-dire **4 à 13 jours** de liaison montante.
  5. **Aucune astuce testée ne réduit beaucoup ce nombre** : ni les résumés, ni le choix des images, ni la compression forte.
- **L'image.** Un élève a oublié une matière, mais ses connaissances sont toujours là : c'est l'aiguillage qui est cassé. Une page de révision par chapitre le remet à moitié sur les rails. Il peut aussi réviser seul avec ses propres brouillons, à condition de ne pas relire seulement les exercices qu'il réussit déjà. Pour le reste, il lui faut des fiches du professeur, beaucoup.

## 1. La question et le trou
**Le but (10/12).** Savoir si un modèle peut repérer lui-même ce qu'il a oublié et le réparer avec quelques exemples ciblés, pour qu'un satellite ne reçoive par sa liaison montante que ce qu'il a oublié.

**Le trou (10/12, à moitié ouvert).** Personne n'avait mesuré, en octets envoyés, si un modèle qui garde une petite banque d'exemples à bord peut :
- (a) repérer lui-même ce qu'il a oublié ;
- (b) ne rien demander au sol pour l'oubli « faux » ;
- (c) ne demander que les exemples nécessaires pour l'oubli « vrai ».
Chaque brique existait déjà (oubli faux : Zheng et al., ICLR 2025 ; replay ciblé : Thede et al., 2026 ; envoi de quelques étiquettes vers un nanosatellite : SpIRIT / TFIT, CVPR 2026). L'apport visé était la **boucle complète, mesurée en octets**, pas une méthode nouvelle.

## 2. Le montage (le même partout)
| Élément | Choix |
| --- | --- |
| Images | EuroSAT RGB : images Sentinel-2 de 64 × 64 pixels, 10 types de sol |
| Tâches | Tâche 1 = 5 classes, puis tâche 2 = les 5 autres |
| Modèle | ResNet-18 pré-entraîné sur ImageNet, 5 époques par tâche |
| À bord | Une « banque » de 5 images par ancienne classe, gardée depuis la tâche 1 |
| Répétitions | 5 graines (10 en phase 3b), plus 2 autres tirages de classes pour la robustesse |
| Juge | Figé, empreinte `b7a44157d180527d`, vérifiée à chaque run |
| Mesure | « Part du plafond » : ce qu'une méthode récupère des anciennes classes, divisé par ce que le corps du modèle permet encore (plafond D, ~87 %) |
| Règles | Plan critiqué par GPT, feu vert d'Axel, règle de décision écrite **avant** chaque run |

## 3. Ce qu'on a essayé : les 6 expériences
| Phase (date) | Question | Réponse mesurée | Verdict |
| --- | --- | --- | --- |
| **0** (10/12) | L'oubli est-il réparable à zéro octet ? | En partie : 15 à 44 %. Le corps sait encore ~82 % : l'oubli est dans la dernière couche. | Trou ouvert |
| **0b / 0b-bis** (10/12) | Un meilleur réglage de la dernière couche, à zéro octet ? | Lots équilibrés (E1) : 57 % du plafond. Les corrections sans données (WA, BiC, décalage) échouent. | Trou ouvert |
| **1** (11/12) | Combien d'octets du sol pour 90 % du plafond ? | 45 à 135 images par classe (0,4 à 1,3 Mo). Une moyenne par classe plafonne à 60 %. | H1 perdue, H2 tient |
| **2** (11/12) | Des images choisies battent-elles le hasard ? | Non : −6 à −18 points pour les méthodes classiques. Répartir entre classes : ~0. | H3 perdue |
| **3** (12/12) | Auto-étiquetage à bord, et compression forte ? | Auto-étiquetage (« les plus sûres », 5 000 images) : −1,5. JPEG qualité 25 : −5,3 points pour des octets ÷ 2. | H4 et H5 perdues |
| **3b** (12/12) | Le +6,9 vu avec 1 000 images tient-il ? D'où vient-il ? | Oui : +6,0 sur 10 graines neuves. Il vient de la règle de choix : au hasard dans la classe, +7,0 ; « les plus sûres » se dégrade avec plus d'images. | H4b et H6 : gain utile |

## 4. La courbe qui résume tout
Part du plafond selon ce que le satellite reçoit ou fait seul. Images au hasard, réparation E1, test mis de côté. Phase 1 (5 graines) sauf la ligne marquée 3b (10 graines neuves).

| Ce que le satellite a | Part du plafond | Octets montants | Jours de liaison SpIRIT (~100 Ko/jour) |
| --- | --- | --- | --- |
| Banque seule (5 images par classe) | 56 à 57 % | 0 | 0 |
| Banque + auto-étiquetage au hasard (3b) | **~63 %** | **0** | **0** |
| + 5 images du sol par classe | 70 % | 49 Ko | 0,5 |
| + 15 images | 79 % | 147 Ko | 1,5 |
| + 45 images | 88 % | 442 Ko | 4,4 |
| + 135 images | 96 % | 1,3 Mo | 13 |
| + 405 images | 96 % | 4,0 Mo | 40 |

Chaque fois qu'on triple le nombre d'images, on gagne ~10 points, jusqu'à 135. Au-delà, plus rien. L'auto-étiquetage vaut environ 3 images de plus par classe (estimation de la phase 3, prudence).

## 5. Ce qui tient (règles écrites avant, test mis de côté)
1. **L'oubli est surtout dans la dernière couche.** Après la tâche 2, elle ne choisit plus jamais une ancienne classe ; le corps permet encore ~87 %. Même constat que Davari et al. (2022) et Zheng et al. (ICLR 2025), ici sur des images satellite.
2. **Le meilleur réglage à zéro octet récupère ~57 % du plafond** (E1 : lots équilibrés, banque de 5 images par classe).
3. **Les corrections sans données échouent** (WA, BiC, décalage constant).
4. **Une moyenne par classe ne suffit pas** : ~60 %, qu'elle vienne de 1 ou de 405 images.
5. **Il faut 45 à 135 images par classe pour 90 % du plafond.** Confirmé sur 2 autres tirages.
6. **Choisir les images avec le modèle d'avant le lancement fait pire que le hasard** (−6 à −18 points). Ces méthodes prennent des images atypiques, qui désorientent un corps qui a changé.
7. **Répartir le budget entre classes ne rapporte presque rien** : même un oracle gagne au plus 1,7 point.
8. **Compresser fort coûte des points** : JPEG qualité 25 perd 5,3 points à 45 images, pour des octets ÷ 2,07. Réduire l'image à 32 × 32 est catastrophique (−12 à −53 points).
9. **L'auto-étiquetage aide à zéro octet, à une condition : tirer au hasard parmi les images rangées dans chaque classe.** +7,0 [+4,3 ; +9,1] sur la banque seule (10 graines neuves). Garder « les plus sûres » se dégrade quand le satellite a plus d'images (de +6,0 à −4,4). Les étiquettes du hasard sont moins justes (65 % contre 77 %), et pourtant il gagne : **la variété des images compte plus que la justesse des étiquettes.**

## 6. Ce qui a raté, et pourquoi
| Raté | Pourquoi | Ce qu'on en retient |
| --- | --- | --- |
| H1 : un résumé (une moyenne par classe) vaut des images | Un seul point par classe trace des frontières trop simples | Résumer, oui, mais pas avec un seul point |
| H3 : choisir les images paie | Le sol choisit avec un modèle périmé ; les images atypiques désorientent | Un choix n'a de sens qu'avec une vue à jour du modèle |
| H4 : l'auto-étiquetage « les plus sûres » bat la banque seule | Les images les plus sûres sont faciles et semblables ; plus il y a d'images, pire c'est | Corrigé en 3b : il faut de la variété (tirage au hasard) |
| H5 : JPEG qualité 25 ne coûte presque rien | Le corps a appris sur des images nettes ; les artefacts le gênent | Qualité 50 : environ −42 % d'octets pour −2,3 points, compromis possible |
| Témoin E1-1000 de la phase 3b | Avec 5 images par classe, 1 000 pas font sur-apprendre | Il gonflait H4b (+11,1) ; le vrai gain est +6,0 contre le meilleur témoin |
| Détection de l'oubli à bord (partie (a) du trou) | Corrélation 0,44 en moyenne, de −0,03 à 0,90 selon la graine | Utilisable comme indice, pas fiable |

## 7. Réponse au trou
| Partie du trou | Réponse sur ce montage |
| --- | --- |
| (a) Repérer seul ce qu'il a oublié | **À moitié** : un indice (corrélation 0,44), pas une mesure fiable. Et répartir selon l'oubli ne rapporte presque rien. |
| (b) Ne rien demander pour l'oubli faux | **Oui** : ~57 % du plafond avec la banque, ~63 % avec l'auto-étiquetage au hasard. Zéro octet. |
| (c) Ne demander que le nécessaire pour l'oubli vrai | **Non** : choisir ne bat pas le hasard. Le levier reste le nombre d'images (45 à 135 par classe). Seule une compression modérée (qualité 50) économise un peu. |

**Le verdict, honnête : sur ce montage, réparer l'oubli coûte surtout en nombre d'images envoyées. Le satellite peut faire la première moitié du chemin seul, et un peu plus avec l'auto-étiquetage au hasard. Pour le reste, aucune astuce testée ne remplace des jours de liaison montante.** C'est surtout un résultat négatif bien mesuré, avec un petit résultat positif.

## 8. L'anomalie qui reste
- **Rejouer la banque pendant la tâche 2 abîme la réparation** : 23 % du plafond après un entraînement avec replay, contre 57 % sans. Vu en phases 0, 0b et 1. Non expliqué.
- **Graine 7 de la phase 3b** : aucune méthode n'aide (−2 à −4 points). Non expliqué.

## 9. Ce que ça a coûté
- GPU Kaggle (T4) : environ **2 h 50** pour les 6 expériences (~1 h 50 pour les phases 0 à 2, ~38 min pour la 3, ~19 min pour la 3b).
- Trois jours de travail (10 au 12/12/2026).
- Chaque plan a été critiqué par GPT avant de tourner. GPT a trouvé deux défauts importants : une grille qui rendait H2 impossible à perdre (phase 1), et la comparaison 1 000 pas contre 200 pas (phase 3b). Le second a mené à un témoin qui s'est révélé trop faible : la correction est notée plus haut.

## 10. Limites (à dire à quiconque lit ces chiffres)
- Un seul jeu de données (EuroSAT), découpé au hasard et pas par lieu : des images voisines peuvent se trouver dans l'entraînement et dans le test.
- Un seul modèle (ResNet-18), une seule suite de 2 tâches.
- Le même jeu de test a servi à toutes les phases. Aucun réglage n'a été choisi dessus, mais il a été vu souvent.
- Le plafond D varie beaucoup selon la graine (75 à 103 %) : les parts du plafond sont bruitées d'environ ±3 à 4 points.
- Les débits de SpIRIT (100 Ko/jour montants, 1 Mo/jour descendants) servent d'ordre de grandeur, pas de mission réelle.
- Le résultat de la phase 3b (point 9) vient d'une recette repérée en phase 3. Il a été répliqué sur 10 graines neuves, mais pas sur un jeu de test neuf.

## 11. Ce qui reste ouvert
1. **Confirmer l'auto-étiquetage au hasard ailleurs** : sur un jeu de test neuf, un découpage par lieu, ou un autre jeu d'images. C'est la condition pour en faire une découverte qui tient.
2. **Un meilleur résumé que la moyenne** : plusieurs moyennes par classe, ou des images de synthèse.
3. **Choisir avec une vue à jour** : le satellite décrit ses images au sol en quelques octets, et le sol choisit à partir de ça. **Testé les 14–15/12 (phases 4 à 6) : ne bat pas le hasard. Voir section 12.**
4. **L'anomalie du replay** : comprendre pourquoi le replay pendant la tâche 2 abîme la réparation.
5. **FeTrIL sans descendre tout le corps** : 73 % du plafond pour 5 Ko montants, mais il faut d'abord descendre 22 Mo.

## 12. Suite (14–15/12/2026) : choisir les images avec une vue à jour — phases 4 à 6
La piste 3 de « Ce qui reste ouvert » a été testée en trois expériences de plus, avec les mêmes règles (plan critiqué par GPT, règle de décision écrite avant, graines neuves). L'idée : en phase 2, le sol choisissait avec le modèle d'avant le lancement, une vue périmée. Et s'il avait une vue à jour ? Le satellite apprend à bord une **carte de dérive** (comment ses traits ont bougé) et la descend au sol. Réduite au **rang 8**, elle pèse 17 Ko (28 Ko avec la tête).

| Phase (date) | Question | Réponse mesurée | Verdict |
| --- | --- | --- | --- |
| **4** (14/12) | Une vue à jour sauve-t-elle le choix des images ? | Non pour la couverture : même avec une vue parfaite, −4 à −10 points. Viser les images mal classées avec la carte : +2,6 [+1,3 ; +3,9] à 15 images par classe, mais 0 à 45 images et sur deux autres tirages de classes. | H7 indéterminée ; H8 effet positif < 3 points |
| **5** (14/12) | Garder les images mal classées mais « typiques » (proches du centre de leur classe) ? | −2,2 [−4,1 ; −0,1]. Choisir « typique » fait perdre la variété, et la variété est ce qui compte le plus (+3,7 points par écart-type). Le +2,6 de la phase 4 ne se répète pas. | H9 perdue |
| **6** (15/12) | Tirer au hasard après avoir retiré les images les plus faciles (le meilleur signal exploratoire de la phase 5) ? | −0,2 [−2,0 ; +1,6] sur 20 graines neuves. Même avec la vraie vue : +0,5 à +0,9 seulement. | H10 perdue |

**Ce que ces trois phases ajoutent :**
1. **Aucune règle de choix ne bat le hasard sur ce montage**, même avec une vue parfaite du modèle à jour : couverture, erreurs, erreurs typiques, typiques, sans les faciles. La meilleure, avec la vue parfaite, gagne ~1 à 4 points à 15 images par classe, et rien à 45.
2. **La raison, mesurée :** le hasard est divers par construction. Toute règle qui resserre le choix (atypiques, typiques) perd de la variété, et la réparation de la dernière couche profite surtout de la variété. Des images plus dures (plus d'erreurs, perte plus forte) n'aident presque pas.
3. **La carte de dérive est bon marché, mais floue.** Au rang 8, elle garde l'essentiel de la carte pleine (30 fois moins d'octets), mais elle ne repère les images faciles qu'à peine mieux que le hasard.
4. **Deux effets exploratoires de suite ont disparu** quand on les a refaits sur des graines neuves (phase 4 → 5, puis 5 → 6). Avec ~20 conditions sur 10 graines, un ou deux intervalles au-dessus de 0 par hasard sont attendus. C'est pour ça que chaque idée tirée des données a été refaite avant d'être crue.
5. **Le hasard plafonne vite** (phase 6, 20 graines) : 78 % du plafond à 15 images par classe, 84 % à 30, puis ~87 % de 90 à 135.

**Réponse mise à jour au trou (c)** : non, et maintenant même avec une vue à jour. Pour économiser des octets, le levier n'est pas *quelles* images envoyer, mais *combien* (le bas de la courbe, de 5 à 30 images par classe) ou *comment réparer* (plus que la dernière couche). La piste « choisir les images » est close.

Coût de la suite : ~1 h 20 de GPU T4 (17, 27 et 38 min), soit ~4 h 10 en tout pour le projet. Données : `p12_phase4.json`, `p12_phase5.json`, `p12_phase6.json`.

## Sources
- Données et mesures : `results/p12_phase1.json`, `p12_phase2.json`, `p12_phase3.json`, `p12_phase3b.json` (mesurées sur Kaggle du 10 au 12/12/2026). Confiance haute sur ce montage.
- Références : (Zheng et al., ICLR 2025 ; Davari et al., 2022 ; Thede et al., arXiv 2609.40089 ; Joukhadar et al., SpIRIT / TFIT, CVPR 2026).

# NeuroWave expliqué simplement

## C'est quoi ?

- NeuroWave est un laboratoire sur écran pour étudier les communications sans fil.
- Un émetteur envoie en même temps les messages de deux utilisateurs.
- L'utilisateur 1 est loin : son message est plus faible, en 64-QAM.
- L'utilisateur 2 est près : son message est plus fort, en 256-QAM.
- L'idée : partager la même fréquence pour deux personnes à la fois.
- L'écran ne montre pas des dessins inventés : chaque chiffre vient d'une vraie simulation.

## Comment utiliser la plateforme

- Ouvrez d'abord le backend, puis le site (les commandes sont dans le README).
- Allez dans **Simulation Studio** : c'est le tableau principal.
- Vous voyez le parcours du signal : source → modulation → puissance → canal → récepteur.
- Dans la barre du bas, choisissez l'utilisateur 1, l'utilisateur 2 et la puissance.
- Cliquez sur un bloc du schéma pour changer ses réglages.
- Appuyez sur **Run simulation** pour lancer le calcul.
- Ensuite, regardez les écrans Signal, Channel, SIC et Performance.

## Les deux utilisateurs

- Réglage conseillé : utilisateur 1 en 64-QAM, utilisateur 2 en 256-QAM.
- La puissance se partage entre eux : beaucoup pour l'utilisateur 1, peu pour l'utilisateur 2.
- Le réglage conseillé est 0,9844 pour l'utilisateur 1 et 0,0156 pour l'utilisateur 2.
- Si vous mettez 0,8 pour l'utilisateur 1, le système classique se casse presque toujours.
- Le curseur α₁ dans le Designer montre ce partage simplement.

## Les deux façons de décoder

- **Méthode classique (SIC)** : le récepteur 2 décode d'abord le message de l'utilisateur 1.
- Ensuite il reconstruit ce message, il le soustrait, puis il décode son propre message.
- Si la première étape se trompe, la deuxième hérite de l'erreur.
- **Méthode Deep Learning (AxisNet)** : un réseau de neurones apprend à décoder directement.
- Il regarde le signal reçu et devine les bits envoyés.
- Dans le Studio, activez le bloc SIC **et** le bloc DL, puis lancez la simulation.

## Comment comparer les deux méthodes

- Après le calcul, allez dans **Signal Visualization** ou **Performance**.
- Regardez le tableau BER : plus le BER est petit, plus le décodage est bon.
- Le BER est simplement la part de bits faux.
- Avec le réglage conseillé (0,9844), les deux méthodes sont presque égales et très bonnes.
- Avec le réglage 0,8, le SIC reste bloqué avec beaucoup d'erreurs.
- Avec ce même réglage 0,8, AxisNet continue de bien fonctionner.

## Quel est le meilleur détecteur ?

- En réglage conseillé : égalité — les deux sont au niveau maximum possible.
- En réglage 0,8 : **AxisNet gagne très nettement**.
- Donc le meilleur détecteur, tout compte fait, c'est **AxisNet**.
- Mais le SIC reste utile : il est simple, rapide et parfait quand la puissance est bien réglée.

## Ce que l'on voit à l'écran

- **Overview** : l'accueil, avec les résultats principaux déjà mesurés.
- **Simulation Studio** : le schéma du système, que l'on peut déplacer et régler.
- **NOMA Designer** : tous les réglages des deux utilisateurs au même endroit.
- **Signal Visualization** : les points du signal, avant et après réception.
- **Channel Laboratory** : comment le canal affaiblit et tourne le signal.
- **SIC Visualization** : les 7 étapes du décodage classique, une par une.
- **Deep Learning Studio** : le réseau de neurones vu de l'intérieur, avec ses chiffres réels.
- **Training Center** : lancer l'entraînement du réseau et suivre ses progrès.
- **Performance** : les courbes BER des deux méthodes, pour comparer vite.
- **Experiment Manager** : enregistrer ses expériences pour les retrouver.
- **Reports** : fabriquer un petit rapport avec ses résultats.
- **Documentation** : des explications simples, à trois niveaux de difficulté.

## À retenir

- Deux utilisateurs, un seul émetteur, un signal partagé.
- Le partage de puissance est le réglage le plus important.
- Bien réglé : classique et Deep Learning sont égaux et excellents.
- Mal réglé : le classique échoue, Deep Learning sauve la mise.
- Tout ce que montre l'écran vient d'un vrai calcul, jamais d'une invention.

## Deep Learning : le modèle AxisNet en détail (simple)

### Le modèle utilisé

- Le modèle s'appelle **AxisNet**.
- C'est un petit réseau de neurones : **58 551 paramètres** (environ 59 000 nombres ajustables).
- Il reçoit une entrée simple : le signal égalisé (partie réelle et partie imaginaire) + le SNR.
- Il faut lui donner le canal estimé (CSI), comme au récepteur classique — sinon le signal tourne au hasard et ne dit presque rien (un modèle sans CSI reste au hasard, BER ≈ 0,5 : c'est vérifié par un test).
- Il sort **14 réponses** : 6 bits pour l'utilisateur 1 et 8 bits pour l'utilisateur 2.
- Chaque réponse dit si le bit vaut plutôt 0 ou plutôt 1.
- Le code du modèle est dans `neurowave/dl/models.py` (classes `AxisNet`, `FourierEmbedding`, `FiLMBlock`).

### Première idée : un seul réseau pour les deux rails

- Le signal a deux parties : la partie réelle (I) et la partie imaginaire (Q).
- AxisNet utilise **le même petit réseau pour les deux parties**.
- Avantage : deux fois plus d'exemples pour apprendre, et un modèle plus petit.

### Deuxième idée : des ondes pour les détails fins

- Pour l'utilisateur 2 (256-QAM), les réponses changent **très vite** quand le signal bouge un peu.
- Un réseau classique apprend ces détails très lentement.
- AxisNet ajoute donc des fonctions **sin/cos** (24 fréquences, de lente à très rapide).
- Ces fréquences s'ajustent pendant l'apprentissage : le réseau apprend où regarder de près.
- Sans cette aide (la version « sans Fourier »), le résultat est un peu moins bon.
- Avec, AxisNet atteint la meilleure performance possible (la borne théorique MAP).

### Troisième idée : le réseau s'adapte au bruit

- Quand le SNR est faible, le signal est sale : le réseau reste prudent.
- Quand le SNR est fort, le signal est propre : le réseau décide franchement.
- Le SNR entre donc dans le réseau et règle ses couches internes (mécanisme « FiLM »).
- Concrètement : 3 blocs de 128 neurones, chacun ajusté par le SNR.

### Comment il a été entraîné

- Le jeu de données est **simulé** : 1 000 000 de signaux reçus, avec les vrais bits à côté.
- Le SNR va de 0 à 60 dB, tiré au hasard ; le signal vient au hasard du récepteur 1 ou 2.
- Répartition : 800 000 pour apprendre, 100 000 pour vérifier, 100 000 pour le test final.
- Entraînement : 20 passages sur les données, par petits groupes de 2 048.
- Méthode d'ajustement : Adam, vitesse 0,002 qui diminue doucement.
- Erreur mesurée : l'entropie croisée binaire, additionnée sur les 14 bits.
- Arrêt automatique si la vérification n'améliore plus ; on garde les meilleurs poids.
- Temps observé : environ **17 minutes** sur l'ordinateur utilisé.
- Le modèle entraîné est dans `models/main/axisnet.pt`, avec son historique dans `axisnet.json`.
- Le code d'entraînement est dans `neurowave/dl/train.py` et `scripts/part3_train_dl.py`.

### Ses performances, en chiffres mesurés

- Réglage conseillé (α₁ = 0,9844), à 60 dB : BER ≈ 0,00013 (utilisateur 1) et 0,0015 (utilisateur 2).
- C'est **identique au SIC classique** et à la borne théorique optimale.
- Réglage 0,8 (le cas difficile), à 60 dB : AxisNet ≈ 0,088 / 0,120, contre SIC ≈ 0,28 / 0,33.
- Coût : environ 31 microsecondes par symbole, contre moins d'1 pour le SIC — environ 30 fois plus lent.
- Le petit MLP de l'énoncé (2×64) n'arrive pas à apprendre l'utilisateur 2 (BER bloqué ≈ 0,46).
- DeepSIC (l'autre idée : classer 64 puis 256 symboles) est plus gros (157 888 paramètres) et moins bon qu'AxisNet.

### En une phrase

- AxisNet = un petit réseau partagé entre les deux rails, aidé par des ondes sin/cos pour les détails fins, qui s'adapte au bruit — entraîné sur 1 million d'exemples simulés, il atteint la meilleure performance théorique.

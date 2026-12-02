# 📚 Analyse de sentiments des avis Amazon (Books) avec Apache Spark
 
Projet Big Data : prédire si un avis de livre Amazon est **positif** ou **négatif** à partir de son texte, avec **PySpark** (Spark MLlib) sur un cluster Spark **Standalone** (1 Master + 2 Workers) installé sous Windows.
 
> 🎓 Projet réalisé par **Malak Saidani** 
 
---
 
## 📑 Sommaire
 
1. [Objectif du projet](#-objectif-du-projet)
2. [Résumé en un coup d'œil](#-résumé-en-un-coup-dœil)
3. [Les données](#-les-données)
4. [Structure du projet](#-structure-du-projet)
5. [Installation (Windows)](#-installation-windows)
6. [Configuration du cluster Spark](#-configuration-du-cluster-spark)
7. [Préparer les données (JSONL → Parquet)](#-préparer-les-données-jsonl--parquet)
8. [Lancer le projet](#-lancer-le-projet)
9. [Comment fonctionne le pipeline NLP](#-comment-fonctionne-le-pipeline-nlp)
10. [Résultats](#-résultats)
11. [Limites et améliorations possibles](#-limites-et-améliorations-possibles)
12. [Spark vs Hadoop MapReduce](#-spark-vs-hadoop-mapreduce)
13. [Ressources](#-ressources)
---
 
## 🎯 Objectif du projet
 
Quand on lit un avis comme *« this book is amazing »*, on comprend tout de suite qu'il est positif. Ici, on apprend à un modèle à faire la même chose, **automatiquement**, sur plus de **3 millions d'avis**.
 
Le projet montre comment :
 
- installer et configurer Apache Spark sous Windows ;
- traiter un gros volume de textes **en parallèle** (Master + Workers) ;
- construire un **pipeline NLP** complet : nettoyage, découpage en mots, TF-IDF, classification ;
- évaluer le modèle et **sauvegarder** le modèle et les résultats.
---
 
## ⚡ Résumé en un coup d'œil
 
| Élément | Choix |
|---|---|
| Langage | Python (PySpark) |
| Moteur de calcul | Apache Spark 4.3.0 (Standalone) |
| Cluster | 1 Master + 2 Workers (sur le même PC) |
| Données | Amazon Reviews 2023 — catégorie **Books** |
| Format de travail | Parquet |
| Modèle | Régression logistique (Logistic Regression) |
| Représentation du texte | Bigrammes + TF-IDF (HashingTF, 10 000 caractéristiques) |
| Classes | Négatif (0) / Positif (1) |
| Temps d'entraînement | ≈ 434 secondes (≈ 9,5 min pour toute l'exécution) |
| Résultat principal | AUC = 0,8361 · Accuracy = 0,8183 · F1 global = 0,8525 |
 
---
 
## 📊 Les données
 
- **Source** : [Amazon Reviews 2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023) (McAuley Lab, Hugging Face)
- **Catégorie** : Books (livres)
- **Fichier** : `Books.jsonl` (≈ 29,5 millions d'avis au total, environ 20 Go) ; nous utilisons un **extrait de 2 Go** (`Books_2go.jsonl`) créé avec le script `extraire_2go.py`
- **Période** : mai 1996 à septembre 2023
- **Langue** : anglais
### Colonnes d'un avis
 
| Colonne | Description | Type |
|---|---|---|
| `rating` | Note du produit (de 1,0 à 5,0) | Float |
| `title` | Titre de l'avis | String |
| `text` | **Texte de l'avis** (utilisé pour le NLP) | String |
| `images` | Images publiées par l'utilisateur | List |
| `asin` | Identifiant du produit | String |
| `parent_asin` | Identifiant parent (lien vers les métadonnées) | String |
| `user_id` | Identifiant de l'auteur | String |
| `timestamp` | Date de l'avis (temps Unix) | Integer |
| `helpful_vote` | Votes « utile » reçus | Integer |
| `verified_purchase` | Achat vérifié | Boolean |
 
> Pour ce projet, on utilise seulement deux colonnes : **`rating`** (pour créer l'étiquette) et **`text`** (pour apprendre).
 
### Création des étiquettes (labels)
 
La note de l'avis est transformée en sentiment :
 
| Note (`rating`) | Sentiment | Label | Utilisé pour l'entraînement ? |
|---|---|---|---|
| 1 ou 2 | Négatif | 0 | ✅ Oui |
| 4 ou 5 | Positif | 1 | ✅ Oui |
| 3 | Neutre | 2 | ❌ Non (ignoré) |
 
### Répartition obtenue
 
| Sentiment | Nombre d'avis |
|---|---|
| Négatifs | 228 641 |
| Neutres | 251 832 |
| Positifs | 2 609 193 |
 
On voit qu'il y a **beaucoup plus d'avis positifs que négatifs** (les négatifs ne représentent qu'environ 7,4 % de tous les avis). C'est un point important pour la suite.
 
---
 
## 📁 Structure du projet
 
Tout est enregistré dans le dossier `C:\projet_spark` :
 
```text
projet_spark/
├── extraire_2go.py             # Extrait 2 Go de Books.jsonl
├── convertir_parquet.py        # Convertit l'extrait en Parquet
├── nlp_sentiment.py            # Script principal : pipeline NLP + évaluation
├── data/
│   ├── Books_2go.jsonl         # Extrait de 2 Go (généré, non publié)
│   └── avis_parquet/           # Avis convertis en Parquet (généré)
├── modele_sentiment/           # Modèle entraîné, rechargeable plus tard (généré)
└── resultats_sentiment/
    ├── predictions/            # Texte, vrai label, prédiction, probabilité (généré)
    └── metrics/                # Fichier CSV avec toutes les métriques (généré)
```
 
> ⚠️ Les dossiers `data/`, `modele_sentiment/` et `resultats_sentiment/` sont **trop volumineux** pour GitHub. Ils sont créés automatiquement quand on lance le projet. 
 
---
 
## 🛠️ Installation (Windows)
 
### Étape 1 — Installer Java (JDK)
 
Spark fonctionne sur la JVM : Java est obligatoire.
 
1. Télécharger le JDK (version 21) : https://www.oracle.com/java/technologies/downloads/
2. Lancer l'installeur (dossier par défaut : `C:\Program Files\Java\jdk-21`).
3. Vérifier dans une invite de commandes :
```bat
java -version
javac -version
```
 
### Étape 2 — Installer Python
 
1. Installer Python 3 (python.org ou Microsoft Store).
2. Avec python.org : **cocher « Add Python to PATH »**.
3. Ouvrir un **nouveau** terminal et vérifier :
```bat
python --version
pip --version
```
 
### Étape 3 — Télécharger Apache Spark
 
1. Télécharger **Spark 4.3.0**, package **« Pre-built for Apache Hadoop 3 »** (fichier `.tgz`) : https://spark.apache.org/downloads.html
2. Extraire l'archive.
3. Déplacer le dossier dans `C:\spark`, pour obtenir : `C:\spark\spark-4.3.0-bin-hadoop3`
### Étape 4 — Installer winutils et hadoop.dll
 
Sous Windows, Spark a besoin de ces deux fichiers pour accéder au système de fichiers.
 
- `winutils.exe` : petit programme qui exécute des commandes Hadoop, gère les permissions et les dossiers temporaires.
- `hadoop.dll` : bibliothèque qui assure certaines opérations natives sous Windows.
> Spark reste notre moteur de calcul. Ces fichiers servent seulement à le rendre compatible avec Windows.
 
1. Ouvrir le dépôt GitHub [steveloughran/winutils](https://github.com/steveloughran/winutils) et choisir un dossier **Hadoop 3** (ex. `hadoop-3.0.0`).
2. Télécharger `winutils.exe` et `hadoop.dll`.
3. Créer le dossier `C:\hadoop\bin` et y copier les deux fichiers.
### Étape 5 — Créer les variables d'environnement
 
Aller dans : *Paramètres système → Variables d'environnement → Nouvelle* (variables système).
 
| Variable | Valeur |
|---|---|
| `HADOOP_HOME` | `C:\hadoop` |
| `JAVA_HOME` | `C:\Program Files\Java\jdk-21` |
| `SPARK_HOME` | `C:\spark\spark-4.3.0-bin-hadoop3` |
| `PYSPARK_PYTHON` | `python` |
 
### Étape 6 — Modifier la variable `Path`
 
*Variables système → Path → Modifier → Nouveau*, puis ajouter ces trois lignes :
 
```text
C:\Program Files\Java\jdk-21\bin
C:\hadoop\bin
C:\spark\spark-4.3.0-bin-hadoop3\bin
```
 
Valider avec **OK** partout, puis **fermer et rouvrir** l'invite de commandes (obligatoire).
 
### Étape 7 — Vérifier l'installation
 
Dans une nouvelle invite de commandes :
 
```bat
spark-shell
```
 
Résultat attendu : le logo Spark **« version 4.3.0 »**, puis l'invite `scala>`.
 
Tant que `spark-shell` est ouvert, l'interface web **Spark UI** est disponible sur http://localhost:4040.
 
---
 
## ⚙️ Configuration du cluster Spark
 
### Comment ça marche ?
 
| Élément | Rôle |
|---|---|
| **Driver** | Le programme principal : il exécute `nlp_sentiment.py`, prépare le pipeline, planifie les tâches et récupère les résultats |
| **Cluster Manager (Master)** | Gère les ressources du cluster, coordonne les Workers et attribue les ressources aux applications |
| **Workers** | Hébergent les *Executors* |
| **Executors** | Exécutent les tâches (nettoyage, TF-IDF, apprentissage) sur une partie des avis |
 
Dans ce projet : **1 Master + 2 Workers** sur le même PC (mode Standalone).
 
### Fichier 1 : `spark-env.cmd`
 
À créer dans `C:\spark\spark-4.3.0-bin-hadoop3\conf\` :
 
```bat
set SPARK_MASTER_HOST=localhost
set SPARK_MASTER_PORT=7077
set SPARK_WORKER_CORES=2
set SPARK_WORKER_MEMORY=4g
```
 
- `SPARK_MASTER_HOST` et `SPARK_MASTER_PORT` : adresse du Master (`localhost` = même PC).
- `SPARK_WORKER_CORES` : nombre de cœurs donnés par chaque Worker.
- `SPARK_WORKER_MEMORY` : mémoire donnée par chaque Worker.
### Fichier 2 : `spark-defaults.conf`
 
Dans le même dossier, copier le modèle puis le modifier :
 
```bat
cd C:\spark\spark-4.3.0-bin-hadoop3\conf
copy spark-defaults.conf.template spark-defaults.conf
notepad spark-defaults.conf
```
 
Contenu :
 
```text
spark.master                    spark://localhost:7077
spark.driver.memory             2g
spark.executor.memory           3g
spark.executor.cores            2
spark.cores.max                 4
spark.sql.shuffle.partitions    16
```
 
| Paramètre | Explication |
|---|---|
| `spark.master` | Master utilisé par défaut (plus besoin de `--master`) |
| `spark.driver.memory` | Mémoire du Driver |
| `spark.executor.memory` / `spark.executor.cores` | Ressources de chaque Executor |
| `spark.cores.max` | Total de cœurs utilisés par l'application (2 Workers × 2 cœurs) |
| `spark.sql.shuffle.partitions` | Nombre de partitions après un `groupBy` ou un `join` (repère courant : 2 à 4 fois le nombre de cœurs) |
 
> 💡 Ces valeurs sont adaptées à un PC avec assez de RAM. Si votre machine est plus petite, **diminuez la mémoire et le nombre de cœurs**.
> 🔄 Ces fichiers sont lus au démarrage du Master et des Workers : **redémarrez-les** après toute modification.
 
---
 
## 📦 Préparer les données (JSONL → extrait de 2 Go → Parquet)
 
Le fichier `Books.jsonl` complet est très lourd (≈ 20 Go). On en extrait d'abord **2 Go**, puis on transforme cet extrait en **Parquet**. Pourquoi Parquet ?
 
- **Moins d'espace** : Parquet compresse les données.
- **Lecture plus rapide** par Spark.
- Spark peut lire **seulement les colonnes utiles** au lieu de tout le fichier.
- C'est un format très adapté au Big Data.
### 1. Télécharger les données
 
Télécharger `Books.jsonl` : https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/blob/main/raw/review_categories/Books.jsonl
 
Le placer dans `C:\projet_spark\data\Books.jsonl`.
 
### 2. Extraire 2 Go avec `extraire_2go.py`
 
Ce script lit `Books.jsonl` ligne par ligne (un avis par ligne) et s'arrête quand il atteint 2 Go. Il n'écrit que des lignes complètes, donc aucun avis n'est coupé en deux. Il ne charge pas tout le fichier en mémoire.
 
```python
# Extrait les premiers avis de Books.jsonl jusqu'à atteindre environ 2 Go
 
TAILLE_MAX = 2 * 1024 ** 3          # 2 Go en octets
FICHIER_ENTREE = "data/Books.jsonl"
FICHIER_SORTIE = "data/Books_2go.jsonl"
 
octets_ecrits = 0
nb_avis = 0
 
with open(FICHIER_ENTREE, "rb") as f_in, open(FICHIER_SORTIE, "wb") as f_out:
    for ligne in f_in:                                  # une ligne = un avis
        if octets_ecrits + len(ligne) > TAILLE_MAX:     # limite de 2 Go atteinte
            break
        f_out.write(ligne)
        octets_ecrits += len(ligne)
        nb_avis += 1
        if nb_avis % 500000 == 0:
            print(nb_avis, "avis extraits...")
 
print("Terminé !")
print("Avis extraits :", nb_avis)
print("Taille du fichier :", round(octets_ecrits / 1024 ** 3, 2), "Go")
```
 
Lancer l'extraction (prévoir **2 Go d'espace disque libre** en plus) :
 
```bat
cd C:\projet_spark
python extraire_2go.py
```
 
> 💡 Cet extrait contient les **premiers avis** du fichier, pas un tirage au hasard. C'est simple et rapide, mais les avis ne couvrent peut-être pas toutes les périodes.
 
### 3. Créer `convertir_parquet.py`
 
```python
# Importer SparkSession pour utiliser Apache Spark
from pyspark.sql import SparkSession
 
# Créer une session Spark
spark = SparkSession.builder.appName("ConvertirParquet").getOrCreate()
 
# Lire l'extrait de 2 Go contenant les avis sur les livres
df = spark.read.json("data/Books_2go.jsonl")
 
# Afficher la structure des données (colonnes et types)
df.printSchema()
 
# Convertir en Parquet (overwrite : remplacer les anciennes données)
df.write.mode("overwrite").parquet("data/avis_parquet")
 
# Compter et afficher le nombre d'avis convertis
print("Avis convertis :", spark.read.parquet("data/avis_parquet").count())
 
# Arrêter la session
spark.stop()
```
 
### 4. Lancer la conversion
 
```bat
cd C:\projet_spark
spark-submit --master local[*] --driver-memory 4g convertir_parquet.py
```
 
Le dossier `data\avis_parquet` remplace désormais `Books_2go.jsonl` pour tous les calculs.
 
### 5. (Optionnel) Explorer les données avec PySpark
 
```bat
cd C:\projet_spark
pyspark --master local[*] --driver-memory 4g
```
 
```python
# Structure, quelques avis et nombre de lignes
df = spark.read.parquet("data/avis_parquet")
df.printSchema()
df.show(20, truncate=True)
print(df.count())
print(len(df.columns))
 
# Répartition des notes
df.groupBy("rating").count().orderBy("rating").show()
 
# Repérer les problèmes : textes vides ou manquants, longueur des avis
from pyspark.sql.functions import col, length, trim
df.filter(col("text").isNull() | (length(trim(col("text"))) == 0)).count()
df.select(length("text").alias("longueur")).describe().show()
```
 
---
 
## 🚀 Lancer le projet
 
Il faut ouvrir **3 invites de commandes** pour démarrer le cluster, puis une 4ᵉ pour lancer le script.
 
**Invite 1 — Démarrer le Master**
 
```bat
spark-class org.apache.spark.deploy.master.Master
```
 
**Invite 2 — Démarrer le Worker 1**
 
```bat
spark-class org.apache.spark.deploy.worker.Worker spark://localhost:7077
```
 
**Invite 3 — Démarrer le Worker 2**
 
```bat
spark-class org.apache.spark.deploy.worker.Worker spark://localhost:7077
```
 
**Invite 4 — Lancer l'analyse de sentiments**
 
```bat
cd C:\projet_spark
spark-submit nlp_sentiment.py
```
 
> Comme `spark.master` est déjà défini dans `spark-defaults.conf`, il n'est pas nécessaire d'ajouter `--master`. Sinon, utilisez :
> `spark-submit --master spark://localhost:7077 nlp_sentiment.py`
 
### Suivre l'exécution (interfaces web)
 
| Interface | Adresse | Ce qu'on y voit |
|---|---|---|
| Master | http://localhost:8081 | Liste des Workers (ALIVE) et des applications en cours |
| Workers | http://localhost:8082 et http://localhost:8083 | Cœurs, mémoire et Executors utilisés |
| Application | http://localhost:4040 | Jobs, stages et tâches (pendant l'exécution) |
 
> Les ports peuvent changer : regardez l'adresse affichée dans l'invite du Master au démarrage.
 
### Arrêter le cluster
 
Faire **Ctrl + C** dans les invites du Master et des Workers.
 
---
 
## 🧠 Comment fonctionne le pipeline NLP
 
Le script `nlp_sentiment.py` suit ces étapes dans l'ordre :
 
```text
Charger → Étiqueter → Nettoyer → Tokeniser + Stop words → Bigrammes + TF-IDF → Classer et évaluer
```
 
### 1. Chargement des données
 
Création de la session Spark (`SparkSession`), lecture du dossier Parquet `data/avis_parquet` et comptage des avis.
 
### 2. Création des labels
 
Note 1–2 → négatif (0) · note 4–5 → positif (1) · note 3 → neutre (2, ignoré ensuite).
 
### 3. Nettoyage des textes
 
1. **Filtrage** : on garde seulement les avis positifs et négatifs, et on supprime les textes vides (`null`).
2. **Balises HTML** : suppression des balises présentes dans les textes.
3. **Caractères spéciaux** : suppression de la ponctuation, en gardant les lettres, les chiffres et les espaces.
4. **Normalisation** : mise en minuscules, suppression des espaces inutiles et des textes devenus vides.
### 4. Séparation entraînement / test
 
Les données sont séparées en **80 % pour l'entraînement** et **20 % pour le test** (`randomSplit` avec `seed=42` pour avoir toujours le même résultat).
 
### 5. Équilibrage des classes
 
Il y a beaucoup plus d'avis positifs que négatifs. Sans correction, le modèle aurait tendance à « tout prédire positif ».
 
Solution : on calcule des **poids de classes** inversement proportionnels à leur nombre d'avis.
 
```text
poids_classe = total_entraînement / (2 × nombre_d_avis_de_la_classe)
```
 
Les avis **négatifs reçoivent un poids plus élevé**, donc le modèle y fait plus attention pendant l'apprentissage. Les poids sont stockés dans la colonne `classWeight`.
 
### 6. Tokenization — `RegexTokenizer`
 
Découpe chaque texte en mots (séparateur `\W+`, en minuscules).
 
```text
"this book is amazing"  →  ["this", "book", "is", "amazing"]
```
 
### 7. Suppression des mots vides — `StopWordsRemover`
 
Supprime les mots très fréquents et peu utiles (*the*, *is*, *and*…) avec la liste anglaise de Spark.
 
On **conserve volontairement** certains mots importants pour le sentiment, surtout les négations :
 
```text
no, not, nor, never, very, too, more, most, less
```
 
### 8. Bigrammes — `NGram` (n = 2)
 
On crée des groupes de **deux mots consécutifs**, car le sens dépend du contexte. Par exemple, *not good* n'a pas le même sens que *good*.
 
```text
[book, very, interesting]  →  [book very, very interesting]
```
 
### 9. TF-IDF — `HashingTF` + `IDF`
 
- **HashingTF** : transforme les bigrammes en vecteurs de nombres (10 000 caractéristiques).
- **IDF** : donne plus de poids aux termes importants et moins aux termes trop communs. Produit la colonne finale `features`.
### 10. Classification — `LogisticRegression`
 
| Paramètre | Valeur |
|---|---|
| Colonne cible | `label` |
| Colonne d'entrée | `features` |
| Poids des classes | `classWeight` |
| Itérations max | 20 |
| Régularisation | 0.01 |
 
### 11. Pipeline
 
Un `Pipeline` assemble toutes les étapes (tokenizer → stop words → bigrammes → HashingTF → IDF → régression logistique). Il enchaîne automatiquement les transformations et l'entraînement.
 
### 12. Évaluation et sauvegarde
 
- Prédiction sur les données de test (classe prédite + probabilités).
- Calcul de l'**AUC**, de l'**Accuracy** et du **F1-score**.
- **Matrice de confusion** (TN, FP, FN, TP) et métriques **par classe** (précision, rappel, F1).
- Sauvegarde du modèle, des prédictions et des métriques.
---
 
## 📈 Résultats
 
Évaluation sur **566 589 avis de test** (45 534 négatifs et 521 055 positifs).
 
### Évaluation globale
 
| Métrique | Valeur | Signification |
|---|---|---|
| **AUC** | 0,8361 | Capacité du modèle à distinguer les deux classes |
| **Accuracy** | 0,8183 | Part des prédictions correctes |
| **F1-score global** | 0,8525 | Équilibre entre précision et rappel |
| Temps d'entraînement | 434,38 s | Durée de l'apprentissage |
| Durée totale de l'application | ≈ 9,5 min | Visible dans Spark UI |
 
### Matrice de confusion
 
|  | Prédit négatif | Prédit positif |
|---|---|---|
| **Réel négatif** | TN : 32 172 | FP : 13 362 |
| **Réel positif** | FN : 89 575 | TP : 431 480 |
 
- **TN / TP** : avis bien classés (négatifs / positifs).
- **FP** : avis négatifs prédits positifs.
- **FN** : avis positifs prédits négatifs.
Au total, **32 172 avis négatifs et 431 480 avis positifs sont bien classés**, soit environ **82 %** des avis.
 
### Performance par classe
 
| Classe | Précision | Rappel | F1-score |
|---|---|---|---|
| Négatif | 0,2643 | 0,7065 | 0,3846 |
| Positif | 0,9700 | 0,8281 | 0,8934 |
 
### Comment lire ces résultats ?
 
- ✅ Les **avis positifs** sont très bien reconnus (F1 = 0,89).
- ⚠️ Les **avis négatifs** sont plus difficiles (F1 = 0,38) : le modèle en retrouve beaucoup (rappel de 0,71), mais il se trompe souvent quand il annonce « négatif » (précision de 0,26).
- La raison principale est le **déséquilibre des données** : seulement environ 7,4 % d'avis négatifs.
### Fichiers générés
 
| Dossier | Contenu |
|---|---|
| `modele_sentiment/` | Modèle entraîné, rechargeable plus tard |
| `resultats_sentiment/predictions/` | Texte, vrai label, prédiction et probabilité de chaque avis de test |
| `resultats_sentiment/metrics/` | Fichier CSV avec AUC, Accuracy, F1, précision, rappel et temps d'entraînement |
 
### Recharger le modèle sauvegardé
 
```python
from pyspark.ml import PipelineModel
 
model = PipelineModel.load("modele_sentiment")
```
 
---
 
## ⚠️ Limites et améliorations possibles
 
### Limites
 
- **Peu d'avis négatifs** : seulement environ 7,4 % des avis, donc le modèle a plus de mal à les reconnaître.
- **Un modèle simple** : la régression logistique avec bigrammes ne comprend pas toujours le sens complet des phrases.
- **La note n'est pas le texte** : une note ne correspond pas toujours à ce que dit l'avis (par exemple, une note de 4 avec un texte critique), ce qui crée des erreurs.
- Les avis **neutres** (note 3) sont ignorés.
### Pistes d'amélioration
 
- Tester d'autres techniques d'équilibrage (sous-échantillonnage des avis positifs).
- Essayer d'autres modèles (Naive Bayes, Random Forest…) ou d'autres représentations du texte (Word2Vec, modèles de type BERT).
- Ajuster les paramètres (`numFeatures`, `regParam`, `maxIter`) avec une validation croisée.
- Ajouter la classe « neutre » pour faire une classification à 3 classes.
---
 
## ⚖️ Spark vs Hadoop MapReduce
 
| Critère | Apache Spark | Hadoop MapReduce |
|---|---|---|
| Traitement | En mémoire (RAM) | Sur disque : lecture et écriture à chaque étape |
| Vitesse | Très rapide, jusqu'à 100× en mémoire | Plus lent à cause des accès disque |
| Machine learning | Adapté aux calculs répétés (MLlib, cache) | Peu adapté : relit le disque à chaque itération |
| Développement | API Python, Scala, Java et SQL | Programmes MapReduce en Java, plus verbeux |
| Temps réel | Oui (Structured Streaming) | Non : traitement par lots uniquement |
| Stockage | Pas de stockage propre (HDFS, Parquet…) | HDFS intégré |
 
---
 
 
## 🔗 Ressources
 
- Java JDK : https://www.oracle.com/java/technologies/downloads/
- Apache Spark (page officielle) : https://spark.apache.org/
- Téléchargement Spark 4.3.0 : https://www.apache.org/dyn/closer.lua/spark/spark-4.3.0/spark-4.3.0-bin-hadoop3.tgz
- winutils (GitHub) : https://github.com/steveloughran/winutils
- Dataset Amazon Reviews 2023 : https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023
- Fichier `Books.jsonl` : https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/blob/main/raw/review_categories/Books.jsonl
- Tutoriel vidéo d'installation : https://www.youtube.com/watch?v=OmcSTQVkrvo
---
 
## 👩‍💻 Auteure
 
**Malak Saidani** 
GitHub : [MalakSaidani26](https://github.com/MalakSaidani26) · LinkedIn : [malak-saidani](https://linkedin.com/in/malak-saidani-019b68334)
 

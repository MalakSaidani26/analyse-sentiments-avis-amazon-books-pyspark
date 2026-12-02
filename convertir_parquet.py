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

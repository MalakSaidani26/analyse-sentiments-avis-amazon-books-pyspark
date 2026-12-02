
from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, when, lower, regexp_replace, trim
)
from pyspark.sql.types import StructType, StructField, StringType, DoubleType

from pyspark.ml import Pipeline
from pyspark.ml.feature import (
    RegexTokenizer,
    StopWordsRemover,
    NGram,
    HashingTF,
    IDF
)
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import (
    BinaryClassificationEvaluator,
    MulticlassClassificationEvaluator
)

import time


# =====================================================
# 1. CREATION DE LA SESSION SPARK
# =====================================================

spark = SparkSession.builder \
    .appName("Amazon_Books_Sentiment_Analysis") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")


try:

    # =====================================================
    # 2. CHARGEMENT DES DONNEES PARQUET
    # =====================================================

    df = spark.read.parquet("data/avis_parquet")

    print("\n===== DATASET INITIAL =====")
    print("Nombre total d'avis :", df.count())


    # =====================================================
    # 3. CREATION DES LABELS DE SENTIMENT
    # =====================================================

    df_sentiment = df.withColumn(
        "label",
        when(col("rating").isin(1.0, 2.0), 0.0)
        .when(col("rating").isin(4.0, 5.0), 1.0)
        .otherwise(2.0)
    )

    print("\n===== REPARTITION DES SENTIMENTS =====")

    df_sentiment.groupBy("label") \
        .count() \
        .orderBy("label") \
        .show()

    # 0 = Negatif
    # 1 = Positif
    # 2 = Neutre


    # =====================================================
    # 4. PREPARATION ET NETTOYAGE DES TEXTES
    # =====================================================

    # On conserve uniquement les avis positifs et negatifs
    df_binary = df_sentiment.filter(
        col("label").isin(0.0, 1.0)
    ).filter(
        col("text").isNotNull()
    ).select("text", "label")

    # Suppression des balises HTML
    df_binary = df_binary.withColumn(
        "text",
        regexp_replace(col("text"), r"(?s)<[^>]*>", " ")
    )

    # Suppression de la ponctuation et des caracteres speciaux
    # Conservation des lettres, chiffres et espaces
    df_binary = df_binary.withColumn(
        "text",
        regexp_replace(col("text"), r"[^\p{L}\p{N}\s]", " ")
    )

    # Passage en minuscules et suppression des espaces inutiles
    df_binary = df_binary.withColumn(
        "text",
        trim(lower(col("text")))
    )

    # Suppression des textes devenus vides
    df_binary = df_binary.filter(
        col("text") != ""
    )

    # Echantillon de 10 % pour les tests locaux
    #df_binary = df_binary.sample(
       # withReplacement=False,
        #fraction=0.10,
        #seed=42
   # )

    print("\n===== DONNEES POUR LE MODELE =====")
    print("Nombre total d'avis :", df_binary.count())

    df_binary.groupBy("label") \
        .count() \
        .orderBy("label") \
        .show()


    # =====================================================
    # 5. DIVISION : ENTRAINEMENT ET TEST
    # =====================================================

    train_df, test_df = df_binary.randomSplit(
        [0.8, 0.2],
        seed=42
    )

    print("\n===== DIVISION DES DONNEES =====")
    print("Avis pour l'entrainement :", train_df.count())
    print("Avis pour le test :", test_df.count())

    print("\nRepartition dans train :")

    train_df.groupBy("label") \
        .count() \
        .orderBy("label") \
        .show()

    print("\nRepartition dans test :")

    test_df.groupBy("label") \
        .count() \
        .orderBy("label") \
        .show()


    # =====================================================
    # 6. EQUILIBRAGE DES CLASSES
    # =====================================================

    negative_count = train_df.filter(
        col("label") == 0.0
    ).count()

    positive_count = train_df.filter(
        col("label") == 1.0
    ).count()

    if negative_count == 0 or positive_count == 0:
        raise ValueError(
            "Une classe est absente des donnees d'entrainement."
        )

    total_train = negative_count + positive_count

    # Calcul des poids des classes
    weight_negative = total_train / (2.0 * negative_count)
    weight_positive = total_train / (2.0 * positive_count)

    print("\n===== POIDS DES CLASSES =====")
    print("Nombre d'avis negatifs :", negative_count)
    print("Nombre d'avis positifs :", positive_count)
    print("Poids negatif :", round(weight_negative, 4))
    print("Poids positif :", round(weight_positive, 4))

    train_weighted = train_df.withColumn(
        "classWeight",
        when(
            col("label") == 0.0,
            weight_negative
        ).otherwise(weight_positive)
    )

    print("\n===== VERIFICATION DES POIDS =====")

    train_weighted.groupBy("label", "classWeight") \
        .count() \
        .orderBy("label") \
        .show()


    # =====================================================
    # 7. REGEXTOKENIZER
    # =====================================================

    tokenizer = RegexTokenizer(
        inputCol="text",
        outputCol="words",
        pattern=r"\W+",
        toLowercase=True
    )


    # =====================================================
    # 8. STOP WORDS REMOVER
    # =====================================================

    remover = StopWordsRemover(
        inputCol="words",
        outputCol="filtered_words"
    )

    default_stop_words = remover.getStopWords()

    # Conservation des negations et mots importants
    important_words = [
        "no", "not", "nor", "never",
        "very", "too", "more", "most", "less"
    ]

    custom_stop_words = [
        word for word in default_stop_words
        if word not in important_words
    ]

    remover.setStopWords(custom_stop_words)


    # =====================================================
    # 9. NGRAM : BIGRAMMES
    # =====================================================

    ngram = NGram(
        n=2,
        inputCol="filtered_words",
        outputCol="bigrams"
    )


    # =====================================================
    # 10. HASHINGTF
    # =====================================================

    hashingTF = HashingTF(
        inputCol="bigrams",
        outputCol="rawFeatures",
        numFeatures=10000
    )


    # =====================================================
    # 11. IDF : TF-IDF
    # =====================================================

    idf = IDF(
        inputCol="rawFeatures",
        outputCol="features"
    )


    # =====================================================
    # 12. LOGISTIC REGRESSION
    # =====================================================

    lr = LogisticRegression(
        featuresCol="features",
        labelCol="label",
        weightCol="classWeight",
        maxIter=20,
        regParam=0.01
    )


    # =====================================================
    # 13. CREATION DU PIPELINE
    # =====================================================

    pipeline = Pipeline(stages=[
        tokenizer,
        remover,
        ngram,
        hashingTF,
        idf,
        lr
    ])


    # =====================================================
    # 14. ENTRAINEMENT DU MODELE
    # =====================================================

    print("\n===== ENTRAINEMENT DU MODELE =====")

    start_time = time.time()

    model = pipeline.fit(train_weighted)

    training_time = time.time() - start_time

    print("Entrainement termine avec succes !")
    print("Temps d'entrainement :",
          round(training_time, 2), "secondes")


    # =====================================================
    # 15. PREDICTION SUR LES DONNEES DE TEST
    # =====================================================

    print("\n===== PREDICTIONS =====")

    predictions = model.transform(test_df).cache()

    predictions.select(
        "text",
        "label",
        "prediction",
        "probability"
    ).show(10, truncate=60)


    # =====================================================
    # 16. EVALUATION DU MODELE
    # =====================================================

    print("\n===== EVALUATION GLOBALE =====")

    # AUC : capacite du modele a distinguer les deux classes
    auc_evaluator = BinaryClassificationEvaluator(
        labelCol="label",
        rawPredictionCol="rawPrediction",
        metricName="areaUnderROC"
    )

    auc = auc_evaluator.evaluate(predictions)

    # Accuracy
    accuracy_evaluator = MulticlassClassificationEvaluator(
        labelCol="label",
        predictionCol="prediction",
        metricName="accuracy"
    )

    accuracy = accuracy_evaluator.evaluate(predictions)

    # F1-score global
    f1_evaluator = MulticlassClassificationEvaluator(
        labelCol="label",
        predictionCol="prediction",
        metricName="f1"
    )

    f1_global = f1_evaluator.evaluate(predictions)

    print("AUC :", round(auc, 4))
    print("Accuracy :", round(accuracy, 4))
    print("F1-score global :", round(f1_global, 4))


    # =====================================================
    # 17. MATRICE DE CONFUSION
    # =====================================================

    print("\n===== MATRICE DE CONFUSION =====")

    TN = predictions.filter(
        (col("label") == 0.0) &
        (col("prediction") == 0.0)
    ).count()

    FP = predictions.filter(
        (col("label") == 0.0) &
        (col("prediction") == 1.0)
    ).count()

    FN = predictions.filter(
        (col("label") == 1.0) &
        (col("prediction") == 0.0)
    ).count()

    TP = predictions.filter(
        (col("label") == 1.0) &
        (col("prediction") == 1.0)
    ).count()

    print("Vrais negatifs (TN) :", TN)
    print("Faux positifs (FP) :", FP)
    print("Faux negatifs (FN) :", FN)
    print("Vrais positifs (TP) :", TP)

    print("\nRepartition des predictions :")

    predictions.groupBy(
        "label",
        "prediction"
    ).count().orderBy(
        "label",
        "prediction"
    ).show()


    # =====================================================
    # 18. PRECISION, RECALL ET F1 PAR CLASSE
    # =====================================================

    def safe_divide(a, b):
        return a / b if b != 0 else 0.0

    print("\n===== EVALUATION PAR CLASSE =====")

    # Classe negative : label 0
    precision_neg = safe_divide(TN, TN + FN)
    recall_neg = safe_divide(TN, TN + FP)

    f1_neg = safe_divide(
        2 * precision_neg * recall_neg,
        precision_neg + recall_neg
    )

    print("\nSENTIMENT NEGATIF")
    print("Precision :", round(precision_neg, 4))
    print("Recall :", round(recall_neg, 4))
    print("F1-score :", round(f1_neg, 4))

    # Classe positive : label 1
    precision_pos = safe_divide(TP, TP + FP)
    recall_pos = safe_divide(TP, TP + FN)

    f1_pos = safe_divide(
        2 * precision_pos * recall_pos,
        precision_pos + recall_pos
    )

    print("\nSENTIMENT POSITIF")
    print("Precision :", round(precision_pos, 4))
    print("Recall :", round(recall_pos, 4))
    print("F1-score :", round(f1_pos, 4))


    # =====================================================
    # 19. SAUVEGARDE DU MODELE
    # =====================================================

    model.write().overwrite().save("modele_sentiment")

    print("\nModele sauvegarde dans modele_sentiment")


    # =====================================================
    # 20. SAUVEGARDE DES PREDICTIONS
    # =====================================================

    predictions.select(
        "text",
        "label",
        "prediction",
        "probability"
    ).write.mode("overwrite").parquet(
        "resultats_sentiment/predictions"
    )

    print("Predictions sauvegardees.")


    # =====================================================
    # 21. SAUVEGARDE DES METRIQUES
    # =====================================================

    metrics_schema = StructType([
        StructField("metric", StringType(), False),
        StructField("value", DoubleType(), False)
    ])

    metrics_data = [
        ("AUC", float(auc)),
        ("Accuracy", float(accuracy)),
        ("F1_global", float(f1_global)),
        ("Precision_negative", float(precision_neg)),
        ("Recall_negative", float(recall_neg)),
        ("F1_negative", float(f1_neg)),
        ("Precision_positive", float(precision_pos)),
        ("Recall_positive", float(recall_pos)),
        ("F1_positive", float(f1_pos)),
        ("Training_time_seconds", float(training_time))
    ]

    metrics_df = spark.createDataFrame(
        metrics_data,
        schema=metrics_schema
    )

    metrics_df.coalesce(1).write \
        .mode("overwrite") \
        .option("header", True) \
        .csv("resultats_sentiment/metrics")

    print("Metriques sauvegardees.")

    predictions.unpersist()

    print("\n===== PROJET TERMINE AVEC SUCCES =====")


finally:

    spark.stop()
    print("\nSession Spark fermee.")

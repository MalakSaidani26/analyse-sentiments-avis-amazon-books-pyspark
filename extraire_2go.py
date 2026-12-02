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

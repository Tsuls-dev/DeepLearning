import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras import layers,models
from tensorflow.keras import optimizers
from sklearn.metrics import confusion_matrix,classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np


# CHARGEMENT DES DONNEES
# Nombre de mots a considerer comme features
max_features = 10000
# Couper les textes apres ce nombre de mos
max_len = 500

(X_train,y_train),(X_test,y_test) = imdb.load_data(num_words=max_features)

# Charger le dataset de IMDB
(train_data,train_labels),(test_data,test_labels) = imdb.load_data()

# Charger le dictionnaire qui mappe les indices aux mots
word_index = imdb.get_word_index()

# Inverser le dictionnaire pour obtenir le mapping de l'indice au mot
reverse_word_index = {value:key for (key,value) in word_index.items()}

# Fonction pour convertir une critique de film  de la forme d'indices  a la forme des mots
def decode_review(text):
    return ''.join([reverse_word_index.get(i - 3,'?') for i in text ])

# Afficher une critique de film decodee
decode_review = decode_review(train_data[0])

print("Critique du film decodee")
print(decode_review)

# Afficher le label correspondant (0 pour negatif , 1 pour positif)
print("Label corrrespondant : ", train_labels[0])


# Padding des textes
# Cette etape ajuste toutes les sequences de textes a une longueur fixe definie par 'max_length'
# Le padding ajoute des zeros au debut des sequences plus courtes pour atteindre 'max_len'

# Appliquer le padding sur les donnes de test
X_train = pad_sequences(X_train,maxlen=max_len)

# Appliquer le padding sur les donnees de test
X_test=pad_sequences(X_test,maxlen=max_len)


# Exemple de sequences de texte
sequences = [
    [1,2,3],
    [4,5,6,7,78],
    [8,9]
]


# Longueur maximale des sequences apres padding
max_len = 5
# Application pour sequences
padded_sequences = pad_sequences(sequences,maxlen = max_len)
print(padded_sequences)

# MODEL DU DEEPLEARNING
# Construire le model MLP
model = models.Sequential()
# Ajouter une couche d"Embedding pour convertir les indices de mots en vecteurs d'une dimension
model.add(layers.Embedding(max_features,128,input_length = max_len))
# Aplatir la sortie de la couche d'Embedding en un vecteur 1D
model.add(layers.Flatten())
# Ajouter une couche Dense avec 128 neurones et une activation ReLU pour l'apprentissage
model.add(layers.Dense(128,activation='relu'))
# Ajouter une couche de sortie Dense avec une activation sigmoid pour produire une sortie binaire (0 ou 1)
model.add(layers.Dense(1,activation='sigmoid'))
model.summary()
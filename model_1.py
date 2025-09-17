import numpy as np

import matplotlib.pyplot as plt
try:
    from tensorflow.keras.datasets import mnist
    from tensorflow.keras import models,layers
    from tensorflow.keras.utils import to_categorical
except ImportError as e:
    print("Erreur :",e.msg)
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
# Charger les donnes MNIST
(X_train,y_train),(X_test,y_test) = mnist.load_data()

# Afficher 10 images du dataset
# Cree une nouvelle figure de taille 10x1 pouces
plt.figure(figsize=(10,1))

# Boucle sur les 10 premieres images de X_train
# for i in range(10):
#     # Ajoute un sous-plot dans une grille de 1 ligne par 10 colonnes
#     plt.subplot(1,10,i+1)
#     # Affiche l'image i de X_train en niveaux de gris
#     plt.imshow(X_train[i],cmap='gray')
#     # Desactive les axes pour une visualisation plus propre
#     plt.axis('off')
# # Affiche la figure contenant les 10 images
# plt.show()

# Normalisation des donnees
# Les valeurs de pixels dans les images de MNIST vont de 0 a 255
# - 0 represente le noir coplet
# - 255 represente le blanc complet
# Nous divisons ces valeurs par 255 pour les ramener dans la plage [0,1]
# Cela ameliore la stabilite numerique et accelere la convergence du modele
X_train = X_train / 255.0
X_test = X_test / 255.0


# Les etiquettes sont converties en vecteurs binaires
y_train = to_categorical(y_train)
y_test = to_categorical(y_test)

# Construction du  modele de reseau de neurones
model = models.Sequential()
# 1) Aplatissement des images 28x28 en un vecteur de 784 elements
model.add(layers.Flatten(input_shape=(28,28)))
# 2) Le modele de reseau de neurones denses necessite un vecteur
# => donc nous devons aplatir les image 2D en un vecteur 1D

# Premiere couche dense : couche cache
model.add(layers.Dense(128,activation='relu'))
model.add(layers.Dense(64,activation='relu'))
# Couche de sortie : on utilise softmax car plusieurs categoriques
model.add(layers.Dense(10,activation='softmax'))
print(model.summary())

# Compilation du modele
# Nous utilisons 'adam' comme optimiseur car
# 'categorical_crossentropy' est utilise comme fonction de perte

model.compile(optimizer='adam',
              loss='categorical_crossentropy',
               metrics=['accuracy'])
# Entrainement du modele
# Nous entrainons le modele sur les donnees d'entrainement (X_train,y_train)
history  = model.fit(X_train,y_train,epochs=20,batch_size=32,validation_split=0.2)


# Evaluation du modele
# Nous evaluons les performances du modele sur les donnees
test_loss,test_acc = model.evaluate(X_test,y_test)
print(f"\n Test accuracy : {test_acc}")

# Visualisation des performances de l'entrainement
plt.plot(history.history['accuracy'],label='Training Accuracy')
plt.plot(history.history['val_accuracy'],label='Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.show()

# Prediction sur une nouvelle base de donnees
predictions = model.predict(X_test[:10])
plt.figure(figsize=(10,1))
# Boucle sur les 10 premieres images de X_train
for i in range(10):
    # Ajoute un sous-plot dans une grille de 1 ligne par 10 colonnes
    plt.subplot(1,10,i+1)
    # Affiche l'image i de X_train en niveaux de gris
    plt.imshow(X_test[i],cmap='gray')
    plt.title(np.argmax(predictions[i]))
    # Desactive les axes pour une visualisation plus propre
    plt.axis('off')

# Sauvegarde le model
model.save("mon_model.h5")
# Affiche la figure contenant les 10 images
plt.show()
import numpy as np
import  matplotlib.pyplot as plt
# INITIALISATION DES VALEURS ALEATOIRES DES CARACTERISTIQUES
# On met seed(0):pour rendre les resultats  reproductibles
np.random.seed(0)
n_samples = 100

# GENERATIONS DES CARACTERISTIQUES DES MAISONS
# Superficie en pieds carres (entre 1000 et 3500)

superficie = np.random.uniform(1000,3500,n_samples)

# Nombre des chambres entre (1,5)
chambres = np.random.randint(1,6,n_samples)
# Age de la maison entre(0,50)
age  = np.random.uniform(0,50,n_samples)

# Combinaison des caracteristiques en une maison
X = np.column_stack((superficie,age,superficie))

#Generations des prix  des maisons en fonction des caracteristiques
# Formule : y = 100 * superficie + 5000 * chambres - 2000 * age + bruit

# 1) Ajout de bruit pour simuler des donnes reelles
bruit = np.random.normal(0,10000,n_samples)
y = 100 * superficie + 5000 * chambres - 2000 * age + bruit
y = y.reshape(-1,1)

# Fonction d'activation
def relu(x):
    return np.maximum(0,x)

# Fonction derive : relu'(x) = {1 si x > 0 , 0 si x<= 0

def derivee_relu(x):
    return np.where(x > 0,1,0)

# Parametres du reseau de neurones
# Nombre de caracteristiques = 3
input_neurones = X.shape[1]
hidden_neurones = 2
output_neurones =1
# Taux d'apprentissage
lr = 0.01

# Initialisation aleatoire des poids et biais

# Poids et biais du couches caches ou hidden
wh = np.random.uniform(size=(input_neurones,hidden_neurones))
bh = np.random.uniform(size=(1,hidden_neurones ))

# Poids et biais du couches sorties
wo = np.random.uniform(size=(hidden_neurones,output_neurones))
bo = np.random.uniform(size=(1,output_neurones ))

# Fonction de propagation avant
def forward(X,wh,bh,wo,bo):
    # Calcul des activations de la couche cache
    zh = np.dot(X,wh) + bh
    ah = relu(zh)

    # Calcul des activations de la couche de sortie
    zo = np.dot(ah,wo) + bo
    output = zo
    return ah,output

# Fonction de retropagation de l'erreur
def backward (X,y,ah,output,wh,bh,wo,bo):

    # Calcul de l'erreur de sortie
    err_output = y - output
    # Pas besoin de derivee pour la couche de sortie
    delta_output = err_output

    # Calcul de l'erreur de la couche cachee
    err_hidden = delta_output.dot(wo.T)
    delta_hidden = err_hidden * derivee_relu(ah)

    # Mise a jour des poids et biais
    # Update des poids de la couche sortie
    wo +=ah.T.dot(delta_output) * lr
    bo  += np.sum(delta_output,axis=0,keepdims=True) * lr

    # Update des poids de la couche cachee
    wh += X.T.dot(delta_hidden) * lr
    bh += np.sum(delta_hidden, axis=0, keepdims=True) * lr

    return wh,bh,wo,bo


# Entrainement du reseau de neurones
epochs = 10000
for epoch in range(epochs):
    # Propagation avant
    ah,output = forward(X,wh,bh,wo,bo)

    # Retropropagation de l'erreur et mise a jour des poids et biais
    wh,bh,wo,bo= backward(X,y,ah,output, wh, bh, wo, bo)

    # Affichage de la perte tous les 1000 epoques

    if (epoch + 1) % 1000 == 0:
        loss = np.mean((y-output) ** 2)
        print(f'Epoch {epoch + 1},Loss: {loss }')
print("Prix predit : ",output[:5])
print("Prix reel : ",y[:5])

# Tracer les donnees reelles et predites
plt.figure(figsize=(10,6))
plt.scatter(range(n_samples),y,c='green',label='Prix reelles')
plt.scatter(range(n_samples),output,c='red',label='Prix predites')
plt.title("Prix des maisons : Reel vs Predit")
plt.xlabel("Index des echantillons")
plt.ylabel('Prix')
plt.legend()
plt.show()
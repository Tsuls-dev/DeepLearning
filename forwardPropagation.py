import numpy as np
import  pandas as pd

np.random.seed(42)
num_samples = 10
age = np.random.randint(18,90,size = num_samples)
income = np.random.randint(20000,100000,size=num_samples)
loan_amount = np.random.randint(5000,100000,size=num_samples)
num_accounts = np.random.randint(1,10,size=num_samples)
# Creation des caracteristiques d'entre
X= np.column_stack((age,income,loan_amount,num_accounts)).T

# Fonction RELU
# Relu(x) = max(0,x)
def relu(x):
    return np.maximum(0,x)
# Fonction d'activation de sigmoid
# a = 1 / 1+ e(-x)
def sigmoid(x):
    return 1/(1+np.exp(-x))

# Nombre de neurone
hidden_size = 5
input_size = X.shape[0]
output_size =1
# On doit mettre les valeurs ont aleatoire
np.random.seed(42)
W1 = np.random.rand(hidden_size,input_size)
b1 = np.random.rand(hidden_size,1)
W2 = np.random.rand(output_size,hidden_size)
b2 = np.random.rand(output_size,1)

# FORWARD PASS
z1 = np.dot(W1,X) + b1
a1 = relu(z1)

z2 = np.dot(W2,a1) + b2
a2 = sigmoid(z2)
print(a2)

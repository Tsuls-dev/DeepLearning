import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import mnist
from tensorflow.keras import models,layers
# Charger les donnees MNIST
(X_train,y_train),(X_test,y_test) = mnist.load_data()
print(X_train.shape)
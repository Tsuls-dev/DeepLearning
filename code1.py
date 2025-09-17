from re import template

import numpy as np
import matplotlib.pyplot as plt
# from plotly.validators.layout import colorscale
from sklearn.datasets import make_blobs
from sklearn.metrics import accuracy_score
import plotly.graph_objs as go




X,y = make_blobs(n_samples=100,n_features=2,centers=2,random_state=0)
y = y.reshape(y.shape[0],1)

print("Dimension de X : ",X.shape)
print("Dimension de y : ",y.shape)



# Initialisation
def initialisation(X):
    W = np.random.randn(X.shape[1],1)
    b = np.random.randn(1)
    return (W,b)

W,b = initialisation(X)
print(W.shape)

# Model
def model(X,W,b):
    Z = X.dot(W) + b
    A = 1/(1 + np.exp(-Z))
    return A
A = model(X,W,b)
print(A.shape)

# Log los
# Ici m = len(y)
def log_loss(A,y):
    return 1 / len(y) * np.sum(-y *np.log(A) - (1-y) * np.log(1 -A))
print(log_loss(A,y))

# Gradients
def gradients(A,X,y):
    dW = 1 / len(y) * np.dot(X.T, A-y)
    db= 1 / len(y) * np.sum(A-y)
    return (dW,db)
dW,db = gradients(A,X,y)
print(dW.shape)

def update(dW,db,W,b,learning_rate):
    W = W - learning_rate * dW
    b = b - learning_rate * db
    return  (W,b)

def artificial_neuron(X,y,learning_rate = 0.1,n_iter = 100):
    W,b = initialisation(X)
    loss = []
    for i in range(n_iter):
        A = model(X,W,b)
        loss.append(log_loss(A,y))
        dW,db = gradients(A,X,y)
        W,b = update(dW,db,W,b,learning_rate)
    y_pred = predict(X, W, b)
    print(accuracy_score(y, y_pred))
    plt.plot(loss)
    plt.show()
    return  W,b

# Prediction
def predict(X,W,b):
    A = model(X,W,b)
    print(A)
    return A>=0.5


# W,b = artificial_neuron(X,y,learning_rate=0.1)
print(W,b)
new_plant = np.array([0,5])

# Pour tracer l'arbre de decision
x0 = np.linspace(-1,4,100)
x1 = (-W[0] * x0 - b) / W[1]

plt.scatter(X[:,0],X[:,1],c=y,cmap='summer')
plt.scatter(new_plant[0],new_plant[1],c='r')
plt.plot(x0,x1,c = 'orange',lw = 3)
plt.show()
print(predict(new_plant,W,b))

# en 3D

fig = go.Figure(data = [go.Scatter3d(
    x = X[:,0].flatten(),
    y = X[:,1].flatten(),
    z = y.flatten(),
    mode='markers',
    marker = dict(
        size=5,
        color = y.flatten(),
        colorscale = 'YlGn',
        opacity = 0.8,
        reversescale = True
    )
)])

fig.update_layout(template='plotly_dark',margin = dict(l=0,r=0,b=0,t=0))
fig.layout.scene.camera.projection.type = 'orthographic'
fig.show()

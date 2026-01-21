import math 
import numpy as np
import copy
import matplotlib.pyplot as plt
import h5py
import scipy

from PIL import Image
from scipy import ndimage
from lr_utils import load_dataset


def basic_sigmoid(x):

    s = 1 / (1 + np.exp(-x))
    return s  

def sigmoid_derivative(x):
    
    s = basic_sigmoid(x)
    ds = s * (1 - s)
    return ds 

def image2vector(image):

    v = image.reshape(image.shape[0] * image.shape[1] * image.shape[2], 1)
    return v

def normalize_rows(x):

    x_norm = np.linalg.norm(x, ord=2, axis=1, keepdims=True)
    x = x / x_norm
    return x

def softmax(x):
    
    x_exp = np.exp(x)
    x_sum  = np.sum(x_exp, axis=1, keepdims=True)
    s = x_exp /x_sum
    return s 

def L1(yhat, y):
    
    loss = np.sum(np.abs(yhat - y))
    return loss

def L2(yhat, y):
    
    loss = np.sum(np.dot(np.abs(y-yhat), np.abs(y-yhat)))
    return loss

# Loading the data (cat/non-cat)
train_set_x_orig, train_set_y, test_set_x_orig, test_set_y, classes = load_dataset()

index = 10
plt.imshow(train_set_x_orig[index])
print ("y = " + str(train_set_y[:, index]) + ", it's a '" + classes[np.squeeze(train_set_y[:, index])].decode("utf-8") +  "' picture.")
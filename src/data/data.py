import os
import numpy as np
from multiprocessing import Pool, cpu_count
import ctypes
import pickle as pk
import matplotlib.pyplot as plt
import time
import torch
import emcee
from emcee import State
import corner
import shutil
from datetime import datetime

# Función para leer las observaciones desde la pickle file
# Inputs: filename -> el nombre del archivo donde estan las observaciones
# Outputs: SPA_FREQ -> numpy array que contiene las frecuencias en unidades de 1/m, shape: (2048,)
#          ANTENNA_1 -> número de la primera antena que forma la baseline, shape: (47146,)
#          ANTENNA_2 -> número de la segunda antena que forma la baseline, shape: (47146,)
#          U -> coordenada U de la baseline en el espacio de Fourier en metros, shape: (47146,)
#          V -> coordenada V de la baseline en el espacio de Fourier en metros, shape: (47146,)
#          W -> coordenada W de la baseline en el espacio de Fourier en metros, shape: (47146,)
#          VISIB -> Las visibilidades observadas para cada baseline y frecuencia, shape: (47146, 2048)
#          WGT -> Los pesos de cada observación wgt = 1/sigma^2, shape: (47146, 2048)

def _load_data(DATASET, gpu):
    if gpu:
        loader = torch.tensor
        dtype = torch.float32
        int_dtype = torch.int64
        vis_dtype = torch.complex64
        PI = torch.pi
    else:
        loader = np.array
        dtype = np.float32
        int_dtype = np.int64
        vis_dtype = np.complex64
        PI = np.pi

    dataset = {}
    dataset["sp_freq"] = loader((2*PI*DATASET["FREQUENCIES"] / 2.99792458e8), dtype = dtype)
    dataset["ant1"] = loader(DATASET["DATA"]["AN1"], dtype = int_dtype)
    dataset["ant2"] = loader(DATASET["DATA"]["AN2"], dtype = int_dtype)
    dataset["U"] = loader(DATASET["DATA"]["U"], dtype = dtype)
    dataset["V"] = loader(DATASET["DATA"]["V"], dtype = dtype)
    dataset["W"] = loader(DATASET["DATA"]["W"], dtype = dtype)
    dataset["vis"] = loader(DATASET["DATA"]["VIS"], dtype = vis_dtype)
    dataset["wgt"] = loader(DATASET["DATA"]["WGT"], dtype = dtype)

    return dataset

def _normalize_data(dataset, norm_func, gpu):
    if norm_func == "median":
        if gpu:
            norm_func = lambda arr: torch.median(arr, dim = 1).values
        else:
            norm_func = lambda arr: np.median(arr, axis = 1)
    elif norm_func == "mean":
        if gpu:
            norm_func = lambda arr: torch.mean(arr, dim = 1)
        else:
            norm_func = lambda arr: np.mean(arr, axis = 1)
    else:
        raise ValueError("Please select a normalization function between median or mean")

    abs_value = torch.abs if gpu else np.abs
    angle = torch.angle if gpu else np.angle
    exp = torch.exp if gpu else np.exp

    vis = dataset["vis"]

    vis_med = norm_func(abs_value(vis))
    dataset["vis"] /= vis_med[:,None]
    phase_med = norm_func(angle(vis))
    dataset["vis"] /= exp(1j*phase_med)[:,None]
    dataset["wgt"] *= vis_med[:,None]**2

    return dataset


def read_obs(filename, gpu = True, normalize = True, norm_func = "median", verbose = False):

    INFILE = open(filename, 'rb')
    DATASET = pk.load(INFILE)
    INFILE.close()

    dataset = _load_data(DATASET, gpu)
    del(DATASET)

    if normalize:
        dataset = _normalize_data(dataset, norm_func, gpu)

    if verbose:
        print(f"SPATIAL FREQUENCY SHAPE: {dataset['sp_freq'].shape}")
        print(f"ANTENNA 1 SHAPE: {dataset['ant1'].shape}")
        print(f"ANTENNA 2 SHAPE: {dataset['ant2'].shape}")
        print(f"U SHAPE: {dataset['U'].shape}")
        print(f"V SHAPE: {dataset['V'].shape}")
        print(f"W SHAPE: {dataset['W'].shape}")
        print(f"VISIB SHAPE: {dataset['vis'].shape}")
        print(f"WGT SHAPE: {dataset['wgt'].shape}")


    return dataset

def chunk_data(dataset, nchunks, gpu = True):
    for key, value in dataset.items():
        if key == "sp_freq":
            continue

        if gpu:
            dataset[key] = list(torch.tensor_split(value, nchunks, dim = 0))
        else:
            dataset[key] = np.array_split(value, nchunks, axis = 0)

    return dataset

def data2gpu(dataset, splitted = True):
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print("Using device: " + str(device))

    for key, value in dataset.items():
        if splitted and key != "sp_freq":
            dataset[key] = [chunk.to(device) for chunk in value]
        else:
            dataset[key] = value.to(device)

    return dataset

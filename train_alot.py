#!/usr/bin/env python3
#coding:utf

import numpy as np
from concurrent.futures import ProcessPoolExecutor

import activation
import loss as floss
from nn import NN

from readData import DataLoaderCSV



np.set_printoptions(suppress=True)


TARGET = "price"
# FEATURES = ["area", "energy", "rooms", "bedrooms", "bathrooms", "year", "distance"]
FEATURES = ["area", "year", "distance"]


pathdata_2021 = "data/amsterdam_houses_all_distance.csv"


n = 10
EPOCHS = 200
# LEARNING_RATE = 0.005


def train(x_train, y_train, x_test, y_test, LOSS_FUNCTION, LOSS_FUNCTION_PRIME,
          LEARNING_RATE, HUBER_K=303.0):
    BATCH_SIZE = 1

    INPUT_NODES   = len(FEATURES)
    HIDDEN_LAYERS = 0
    HIDDEN_NODES  = 0
    OUTPUT_NODES  = 1

    ACTIVATION_HID = activation.f
    ACTIVATION_OUT = activation.f
    ACTIVATION_HID_PRIME = activation.f_prime
    ACTIVATION_OUT_PRIME = activation.f_prime


    nn = NN(LEARNING_RATE, EPOCHS, BATCH_SIZE,
            INPUT_NODES, HIDDEN_LAYERS, HIDDEN_NODES, OUTPUT_NODES,
            ACTIVATION_HID, ACTIVATION_HID_PRIME,
            ACTIVATION_OUT, ACTIVATION_OUT_PRIME,
            loss_f=LOSS_FUNCTION, loss_f_prime=LOSS_FUNCTION_PRIME,
            do_print=False, huber_k=HUBER_K)



    # train

    nn.run(x_train, y_train, do_print=False)

    avg_loss, avg_error, avg_erper = nn.test(x_test, y_test, readData, do_print=False)

    return avg_loss, avg_error, avg_erper


def do_loss(loss_name, LOSS_FUNCTION, LOSS_FUNCTION_PRIME, LEARNING_RATE, HUBER_K=303.0):
    l = np.zeros((n, 3))

    for i in range(n):
        (x_train, y_train), (x_test, y_test) = readData.load_data(target=TARGET, features=FEATURES,
                                                                  rand=np.random.randint(1, 100), do_print=False,
                                                                  ratio=0.8)

        avg_loss, avg_error, avg_erper = train(x_train, y_train, x_test, y_test,
                                               LOSS_FUNCTION, LOSS_FUNCTION_PRIME,
                                               LEARNING_RATE, HUBER_K=HUBER_K)

        l[i][0] = avg_loss
        l[i][1] = avg_error
        l[i][2] = avg_erper


    print(f"Finished loss {loss_name}")

    return l




print(f"Settings: {n}x{EPOCHS}")
print()


readData = DataLoaderCSV(pathdata_2021)



with ProcessPoolExecutor(max_workers=12) as executor:

    futures = [
        # executor.submit(do_loss, "mae"   , floss.mae  , floss.mae_prime, 0.005),         \
        # executor.submit(do_loss, "mae"   , floss.mae  , floss.mae_prime, 0.001),         \
        # executor.submit(do_loss, "mae"   , floss.mae  , floss.mae_prime, 0.0005),         \
        # executor.submit(do_loss, "mae"   , floss.mae  , floss.mae_prime, 0.00001),         \
        # executor.submit(do_loss, "mae"   , floss.mae  , floss.mae_prime, 0.0005),        \
        # executor.submit(do_loss, "huber0", floss.huber, floss.huber_prime, 0.005, HUBER_K=0.1), \
        # executor.submit(do_loss, "huber1", floss.huber, floss.huber_prime, 0.005, HUBER_K=0.5), \
        # executor.submit(do_loss, "huber2", floss.huber, floss.huber_prime, 0.005, HUBER_K=1), \
        # executor.submit(do_loss, "huber3", floss.huber, floss.huber_prime, 0.005, HUBER_K=1.345), \
        executor.submit(do_loss, "huber0", floss.huber, floss.huber_prime, 0.001, HUBER_K=0.1), \
        executor.submit(do_loss, "huber1", floss.huber, floss.huber_prime, 0.001, HUBER_K=0.2), \
        executor.submit(do_loss, "huber2", floss.huber, floss.huber_prime, 0.001, HUBER_K=0.3), \
        executor.submit(do_loss, "huber3", floss.huber, floss.huber_prime, 0.001, HUBER_K=0.4), \
        executor.submit(do_loss, "huber3", floss.huber, floss.huber_prime, 0.001, HUBER_K=0.5), \
        # executor.submit(do_loss, "huber0", floss.huber, floss.huber_prime, 0.0005, HUBER_K=0.1), \
        # executor.submit(do_loss, "huber1", floss.huber, floss.huber_prime, 0.0005, HUBER_K=0.5), \
        # executor.submit(do_loss, "huber2", floss.huber, floss.huber_prime, 0.0005, HUBER_K=1), \
        # executor.submit(do_loss, "huber3", floss.huber, floss.huber_prime, 0.0005, HUBER_K=1.345), \
    ]

    results = []

    for future in futures:
        results.append(future.result())



print()
print()

print("Mean Loss | MAE | MAPE")

print()

for res in results:
    print(res)
    print()

print()


for res in results:
    print("----------")
    print("Mean:", np.mean(res, axis=0))
    print("Std :", np.std(res, axis=0, ddof=1))
    print("Min :", np.min(res, axis=0))
    print("Max :", np.max(res, axis=0))

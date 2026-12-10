#!/usr/bin/env python3

from ssl import PROTOCOL_TLS_CLIENT

import numpy as np
import pandas as pd



def find_outliers(x0):
    Q1 = np.percentile(x0, 25)
    Q2 = np.percentile(x0, 50)
    Q3 = np.percentile(x0, 75)
    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    outliers = x0[(x0 < lower) | (x0 > upper)]

    return outliers, (Q1, Q2, Q3, IQR, lower, upper)



class DataLoaderCSV:
    def __init__(self, path):
        self.path = path


    def normalize_x(self, x):
        # mean = x.mean(axis=0)
        # std = x.std(axis=0)

        # x = (x - mean) / std

        self.x_min = x.min(axis=0)
        self.x_max = x.max(axis=0)

        x = (x - self.x_min) / (self.x_max - self.x_min)

        return x


    def denormalize_x(self, x):
        x = x.reshape(
            -1, len(self.features)
        )

        return x * (self.x_max - self.x_min) + self.x_min


    def normalize_y(self, y):
        mn = y.min(axis=0)
        mx = y.max(axis=0)

        self.y_min = mn
        self.y_max = mx

        y = (y - mn) / (mx - mn)

        return y


    def denormalize_y(self, y):
        return y * (self.y_max - self.y_min) + self.y_min


    def load_data_raw(self,
                      target="price",
                      features=["area", "energy", "rooms", "bedrooms", "bathrooms", "year", "distance"],
                      rand=52,
                      ):
        data = pd.read_csv(self.path)

        data = data.sample(frac=1, random_state=rand).reset_index(drop=True)
        data = data.dropna(subset=features + [target])

        try:
            x = data[features].to_numpy(dtype=float)
            y = data[target].to_numpy(dtype=float)
        except:
            x = data[features].to_numpy()
            y = data[target].to_numpy()

        return x, y


    def load_data(self, ratio=0.95,
                  target="price",
                  features=["area", "energy", "rooms", "bedrooms", "bathrooms", "year", "distance"],
                  rand=52,
                  do_print=True,
                  ):
        if do_print:
            print("Loading the data in...")
            print(f"Seed {rand}")

        self.features = features

        x, y = self.load_data_raw(features=features, rand=rand)

        x = self.normalize_x(x)
        x = x.reshape(
            len(x), len(features), 1
        )

        y = self.normalize_y(y)
        y = y.reshape(
            len(y), 1
        )

        train_ln = int(len(x) * ratio)
        x_train = x[:train_ln]
        y_train = y[:train_ln]

        x_test = x[train_ln:]
        y_test = y[train_ln:]


        if do_print:
            print("Data ready")

            print("Data_ln:", len(x))
            print("Train_ln:", train_ln)
            print("Test_ln:", len(x) - train_ln)

            print("X std:", round(x.std(), 3))
            print("X min max:", x.min(), x.max())

            print("Y std:", round(y.std(), 1))
            print("Y min max:", y.min(), y.max())

            print("X nan + inf:", np.isnan(x).sum(), np.isinf(x).sum())
            print("Y nan + inf:", np.isnan(y).sum(), np.isinf(y).sum())

            print()


        return (x_train, y_train), (x_test, y_test)



if "__main__" in __name__:
    pathdata_2021 = "data/amsterdam_houses_all_distance.csv"

    readData = DataLoaderCSV(pathdata_2021)
    (x_train, y_train), (x_test, y_test) = readData.load_data()

    np.set_printoptions(suppress=True, precision=2)

    print("X     :", *["area", "energy", "rooms", "bedrooms", "bathrooms", "year", "distance"])
    print("X mins:", readData.x_min)
    print("X maxs:", readData.x_max)
    print("Y mins: ", readData.y_min / 1000, "k €", sep="")
    print("Y maxs: ", readData.y_max / 1000, "k €", sep="")



    print("\n-----\n")

    data = DataLoaderCSV(pathdata_2021)
    x, y = data.load_data_raw(features=["area", "year", "distance"])

    for feature, x0 in [("price", y / 1000), ("area", x[:, 0]), ("year", x[:, 1]), ("distance", x[:, 2])]:
        out, (Q1, Q2, Q3, IQR, lower, upper) = find_outliers(x0)

        print("---", feature)

        print("min:", round(np.min(x0), 2))
        print("max:", round(np.max(x0), 2))
        print("sd:" , round(np.std(x0), 2))

        print("Q1:"   , round(Q1   , 2))
        print("Q2:"   , round(Q2   , 2))
        print("Q3:"   , round(Q3   , 2))
        print("IQR:"  , round(IQR  , 2))
        print("lower:", round(lower, 2))
        print("upper:", round(upper, 2))

        print("outliers #  :", len(out))
        print("outliers 10h:", out[:10])

        print()


    # print(x.min(axis = 0))

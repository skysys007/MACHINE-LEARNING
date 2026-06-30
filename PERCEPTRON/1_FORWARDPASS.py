import numpy as np
import pandas as pd
import utils

parameters = utils.initialize_parameters(2)
print(parameters)

def forward_propagation(X, parameters):
    W = parameters["W"]
    b = parameters["b"]

    Z = np.dot(W, X) + b
    Y_hat = Z

    return Y_hat


def compute_cost(Y_hat, Y):
    m = Y.shape[1]
    cost = np.sum((Y_hat - Y) ** 2) / (2 * m)
    return cost


def nn_model(X, Y, num_iterations=1000, print_cost=False):
    n_x = X.shape[0]
    parameters = utils.initialize_parameters(n_x)

    for i in range(num_iterations):
        Y_hat = forward_propagation(X, parameters)
        cost = compute_cost(Y_hat, Y)

        parameters = utils.train_nn(
            parameters,
            Y_hat,
            X,
            Y,
            learning_rate=0.001
        )

        if print_cost and i % 100 == 0:
            print("Cost after iteration %i: %f" % (i, cost))

    return parameters


df = pd.read_csv("data/toy_dataset.csv")

X = np.array(df[["x1", "x2"]]).T
Y = np.array(df["y"]).reshape(1, -1)

parameters = nn_model(X, Y, num_iterations=5000, print_cost=True)


def predict(X, parameters):
    W = parameters["W"]
    b = parameters["b"]

    Z = np.dot(W, X) + b
    return Z


y_hat = predict(X, parameters)
df["y_hat"] = y_hat[0]

for i in range(10):
    print(
        f"(x1,x2) = ({df.loc[i,'x1']:.2f}, {df.loc[i,'x2']:.2f}): "
        f"Actual value: {df.loc[i,'y']:.2f}. "
        f"Predicted value: {df.loc[i,'y_hat']:.2f}"
    )
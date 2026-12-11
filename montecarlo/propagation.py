import numpy as np

rng = np.random.default_rng(42)


def propagate(rng, inputs, func, n_samples):
    for key, value in inputs.items():

            if value[0] == "normal":
                X = rng.normal(loc=value[1], scale=value[2], size=n_samples)
                X.append(X)


        print(key, value)
    return



# X_samples = rng.normal(loc=, scale, size=n_samples)

# Y = rng.poisson()

# empirical_distribution = [0, 2]
# empirical_input = rng.choice(empirical_distribution, size=n_samples, replace=True) 
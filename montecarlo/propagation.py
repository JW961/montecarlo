from collections.abc import Callable
import numpy as np
from numpy.typing import NDArray
import matplotlib.pyplot as plt

def propagate(
    inputs: dict, 
    func: Callable, 
    n_samples: int, 
    rng: np.random.Generator | None = None
) -> NDArray[np.float64]:
    """Monte Carlo simulation based on normal, poisson, constant or empirical inputs and function describing the physical system. 

    picks out values from input dictionary, creates corresponding distribution with size=n_samples, 
    the relevant distributions are then fed into the function describing the physical system, 
    these values are stored in an array and returned for further analysis.

    Args: 
        inputs: dictionary containing variable name, distribution name and relevant values such as mean, std, lam, constant or list
        func: function describing the physical system that the user wants to investigate (i.e. Ekin=0.5mv**2)
        n_samples: number of samples used in simulation
        rng: random number generator, if None: rng = np.random.default_rng(42)

    Returns: 
        NDArray[np.float64]: NDArray[monte carlo simulation values]

    Examples:
        >>> n_samples = 10_000
        >>> 
        >>> inputs = {
        >>> 'm': ("normal", 80, 1),
        >>> 'v': ("constant", 4),
        >>> }
        >>> 
        >>> def Ekin(m, v):
        >>>     return 0.5*m*v**2
        >>>
        >>> propagate(inputs, Ekin, n_samples)
        array([642.43773664, 631.68012715, 646.00360957, ..., 640.68199017,
        648.99795359, 638.53720082], shape=(10000,))

    """
    if rng == None:
        rng = np.random.default_rng(42)
    
    samples = []

    for key, value in inputs.items():
        distribution, *params = value
        
        if distribution == "normal":
            X = rng.normal(loc=value[1], scale=value[2], size=n_samples)
            samples.append(X)

        if distribution == "poisson":
            Y = rng.poisson(lam=params, size=n_samples)
            samples.append(Y)

        if distribution == "constant": 
            C = params[0]
            samples.append(C)

        if distribution == "empirical":
            E = rng.choice(params, size=n_samples, replace=True)
            samples.append(E)

    result = func(*samples)
    
    return result

def plot_propagate(
    results: list[np.ndarray], 
    bins: int = 50,
    xlabel: str = "Result"
) -> None:
    
    fig, ax = plt.subplots(1,2, figsize = (8,4), sharey = True)

    for i, array in enumerate(results):
        ax[i].hist(array)
    


from collections.abc import Callable
import numpy as np
from numpy.typing import NDArray
import matplotlib.pyplot as plt

def propagate(
    inputs: dict, 
    func: Callable, 
    n_samples: int, 
    seed: int | None = None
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
    if seed == None:
        rng = np.random.default_rng(42)
    
    if seed is not None:
        rng = np.random.default_rng(seed)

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
            E = rng.choice(params[0], size=n_samples, replace=True)
            samples.append(E)

        if distribution == "uniform":
            U = rng.uniform(params[0], params[1], size=n_samples)
            samples.append(U)

    result = func(*samples)
    
    return result

def plot_propagate(
    results: list[np.ndarray],
    title: str = 'Monte Carlo simulation', 
    xlabel: str = "Result",
    bins: int = 50,
) -> None:
    """Plots histogram of Monte Carlos propagation, list of MC propagation results as inputs.
        
    
    Args: 
        results: list of results array from Monte Carlos propagation
        title: plot title string 
        xlabel: x-label string 
        bins: number of bins in histogram default is 50

    Examples:
        >>> plot histogram of Monte Carlo simulation
        >>> plot_propagate([mc_result1, mc_result2], 'mc results', 'Range [m]')

    """
    n = len(results)
    cols = int(np.ceil(np.sqrt(n)))
    rows = int(np.ceil(n / cols))

    fig, ax = plt.subplots(rows, cols, figsize = (4*cols,3.5*rows), sharey = True, squeeze=False)
    ax = ax.flatten()

    for i, array in enumerate(results):
        
        mc_mean = np.mean(array)
        mc_sigma = np.std(array)

        ax[i].hist(array, bins)
        ax[i].axvline(mc_mean, ls = '--', color = 'red',  label = f'mean {mc_mean:.3}')
        ax[i].axvline(mc_mean+2*mc_sigma, ls = '--', color ='orange', label = r'+/- 2$\sigma$');
        ax[i].axvline(mc_mean-2*mc_sigma, ls = '--', color ='orange')
        ax[i].set_xlabel(xlabel)
        ax[i].legend();
        
        
    title = fig.suptitle(f'{title}')
    fig.tight_layout()
    return 


from collections.abc import Callable
import numpy as np
from numpy.typing import NDArray
import matplotlib.pyplot as plt
from typing import Any

class RandomInput:
    def sample(self, rng: np.random.Generator) -> Any:
        ...

class Normal(RandomInput):
    def __init__(self, mean: float, std: float) -> None:
        self.mean = mean
        self.std = std

    def sample(self, rng: np.random.Generator) -> float:
        return rng.normal(self.mean, self.std)
    
class Uniform(RandomInput):
    def __init__(self, low: float, high: float) -> None:
        self.low = low
        self.high = high

    def sample(self, rng: np.random.Generator) -> float:
        return rng.uniform(self.low, self.high)

class Poisson(RandomInput):
    def __init__(self, lam: float) -> None:
        self.lam = lam

    def sample(self, rng: np.random.Generator) -> int:
        return rng.poisson(self.lam) 

class Constant(RandomInput):
    def __init__(self, constant: float) -> None: 
        self.constant = constant
    
    def sample(self, rng: np.random.Generator) -> float:
        return self.constant

class Empirical(RandomInput):
    def __init__(self, values: list[float]) -> None:
        self.values = values
    
    def sample(self, rng: np.random.Generator) -> float:
        return rng.choice(self.values)
    
class Model(RandomInput):
    def __init__(self, model: Callable[[np.random.Generator], Any]) -> None:
        self.model = model
    
    def sample(self, rng: np.random.Generator) -> Any:
        return self.model(rng)

def propagate(
    inputs: list[RandomInput], 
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
        >>> def Ekin(m, v):
        ...     return 0.5 * m * v**2
        ...
        >>> inputs = [Normal(80, 1), Constant(4)]
        >>> results = propagate(inputs, Ekin, n_samples=10_000, seed=42)
        >>> print(results)
        [642.43773664 631.68012715 646.00360957 ... 640.68199017
         648.99795359 638.53720082]
    """
    if seed == None:
        rng = np.random.default_rng(42)
    else:
        rng = np.random.default_rng(seed)

    results = []

    for n in range(n_samples):

        samples = []

        for variable in inputs:
            samples.append(variable.sample(rng))

        results.append(func(*samples))
    
    return np.array(results, dtype=np.float64)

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
        ax[i].axvline(mc_mean+2*mc_sigma, ls = '--', color ='orange', label=rf'$\pm 2\sigma$ ($\sigma = {mc_sigma:.2f}$)');
        ax[i].axvline(mc_mean-2*mc_sigma, ls = '--', color ='orange')
        ax[i].set_xlabel(xlabel)
        ax[i].legend();
        
        
    title = fig.suptitle(f'{title}')
    fig.tight_layout()
    return 


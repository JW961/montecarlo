# A Python Package for Ease-of-use Uncertainty Propagation

## Why this exists
- Error propagation is an essential part of experimental and simulated physics.
- This package allows the user to leverage the powerful mechanisms from the Monte Carlo method to propagate errors on any given physical system. 

## Installation
1. Clone the repository and navigate to newly added folder

```bash
git clone https://github.com/JW961/montecarlo
cd montecarlo 
```

2. Activate environment where you want repo installed

```bash
conda activate <environment-name>
```

3. Install Monte Carlo using pip

```bash
pip install -e .
```

4. Package can now be imported in python

```python
import montecarlo as mc
```

## Main API
User can utilize the following inputs: Normal, Uniform, Poisson, Constant, Empirical and Model.

The propagate function recieves a list of inputs, it determines what type of distributions it is given and from those types it generates n_samples number of samples from that distribution. These samples are temporarily stored and afterwards they are fed into a function describing the physical system as defined by the user. These results are returned in an array consisting of floats for further analysis by the user. 


## Example

```python

import montecarlo as mc
import numpy as np
import matplotlib.pyplot as plt

# Define the physical model

def Ekin(m, v):

    return 0.5 * m * v**2

# Define input variables

inputs = [
    mc.Normal(80, 1),  # Mass [kg]
    mc.Constant(4)     # Velocity [m/s]
]

# Run Monte Carlo simulation
results = mc.propagate(inputs, Ekin, n_samples=10_000, seed=42)

# Calculate mean and standard deviation
print(f"Mean: {np.mean(results):.2f} J")
print(f"Standard deviation: {np.std(results):.2f} J")

# Plot the resulting distribution
mc.plot_propagate([results], title="Kinetic energy", xlabel="Energy [J]")

plt.show()
```
import numpy as np
from scipy.stats import binom, norm

hypotheses = np.linspace(0, 1, 101)
gaussian_prior = np.ones(len(hypotheses))
uniform_prior = np.ones(len(hypotheses)) / len(hypotheses)

print(uniform_prior)

for i in range(len(gaussian_prior)):
    gaussian_prior[i] = norm.pdf(hypotheses[i], loc=0.5, scale = 0.1)

# this returns a distribution over values of p given some observations and a prior
def base_model(prior, observations):
    
    probabilities = prior.copy()

    return probabilities

# this returns a distribution over two models, plus each models updated distribution of p
def model_selection(old, new, observations):
    
    
    return old, new, probabilities

# this returns a distribution over models of p by averaging the two models aforementioned
def model_averaging(old, new, probabilities):

    return probabilities


# this function evaluates heuristics from dudey and todd
# takes in a sequence and determines the best values for the heuristic parameters
# also outputs wher those heuristics with the best possible parameters stopped
def todd_heuristics(sequence):
    i, j, k, best_i, best_j, best_k = 0

    return i, j, k, best_i, best_j, best_k

def linear_threshold_model():
    x = 0
    return x


# Compare these four from the Baumann paper:
# - Independent threshold model (ITM): A separately fitted threshold for each position.
# - Linear threshold model (LTM): Thresholds change linearly as the sequence progresses.
# - Biased optimal model (BOM): Optimal thresholds with systematic deviations.
# - Cutoff model (CoM): Sample a fixed number of options and use them to establish an acceptance threshold.
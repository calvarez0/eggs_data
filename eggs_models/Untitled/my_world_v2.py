import numpy as np
from scipy.stats import norm, binom

# 101 evenly spaced elements between 0 and 1 inclusive
hypotheses = np.linspace(0, 1, 101)

# this makes an array of the same size as hypotheses wth values of 1
uniform_prior = np.ones(len(hypotheses)) 
# this divides all those ones by length of hyp, giving them all a uniform prior summing to 1
uniform_prior /= len(hypotheses)  

prior_scale = 0.1

# gaussian prior
gaussian_prior = norm.pdf(hypotheses, loc=0.5, scale=prior_scale)
# we have to normalize because this^ gives us raw probability density and not probabilities
gaussian_prior /= gaussian_prior.sum()

# low prior
low_p = 0.2
low_prior = norm.pdf(hypotheses, loc=low_p, scale=prior_scale)
low_prior /= low_prior.sum()

# high prior
high_p = 0.8
high_prior = norm.pdf(hypotheses, loc=low_p, scale=prior_scale)
high_prior /= high_prior.sum()


observations = np.array([4, 1, 4, 2, 1])
observation = 4

likelihood = binom.pmf(observation, n=9, p=hypotheses, loc=1)
posterior = likelihood * gaussian_prior
posterior /= posterior.sum()

print(posterior)
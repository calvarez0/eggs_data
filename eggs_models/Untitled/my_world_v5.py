import numpy as np
from scipy.stats import norm, binom

hypotheses = np.linspace(0, 1, 101)

# priors
uniform_prior = np.ones(len(hypotheses)) / len(hypotheses)
gaussian_prior = norm.pdf(hypotheses, loc=0.5, scale=0.1)
low_prior = norm.pdf(hypotheses, loc=0.2, scale=0.1)
high_prior = norm.pdf(hypotheses, loc=0.8, scale=0.1)

observation = 4

# we observe 4, but we are looking for 3 in the binomial distribution since we're doing X = 1 + binom()
likelihood = binom.pmf(observation-1, n=9, p=hypotheses)


# posteriors
uniform_posterior = likelihood * uniform_prior
uniform_posterior /= uniform_posterior.sum()

gaussian_posterior = likelihood * gaussian_prior
gaussian_posterior /= gaussian_posterior.sum()

low_posterior = likelihood * low_prior
low_posterior /= low_posterior.sum()

high_posterior = likelihood * high_prior
high_posterior /= high_posterior.sum()


# MAP
uniform_map = hypotheses[uniform_posterior.argmax()]
gaussian_map = hypotheses[gaussian_posterior.argmax()]
low_map = hypotheses[low_posterior.argmax()]
high_map = hypotheses[high_posterior.argmax()]
# print(uniform_map, gaussian_map, low_map, high_map)


# Posterior Mean
uniform_mean = 0
gaussian_mean = 0
low_mean = 0
high_mean = 0
for x in range(len(hypotheses)):
    uniform_mean += uniform_posterior[x] * hypotheses[x]
for x in range(len(hypotheses)):
    gaussian_mean += gaussian_posterior[x] * hypotheses[x]
for x in range(len(hypotheses)):
    low_mean += low_posterior[x] * hypotheses[x]
for x in range(len(hypotheses)):
    high_mean += high_posterior[x] * hypotheses[x]

# print(uniform_mean, gaussian_mean, low_mean, high_mean)

# Marginalized
uniform_marginalized = 0
gaussian_marginalized = 0
low_marginalized = 0
high_marginalized = 0

rewards = np.arange(1, 11)
uniform_reward_distribution = np.zeros(10)
gaussian_reward_distribution = np.zeros(10)
low_reward_distribution = np.zeros(10)
high_reward_distribution = np.zeros(10)

# outer loop = "for every reward value"
for x in rewards:
    for y in range(len(hypotheses)):  # for every hypothesis
        # to each reward, add its prob wrt that p val X the prob of that p val wrt our posterior
        # do this for each posterior type (or prior type I suppose)
        uniform_reward_distribution[x-1] += binom.pmf(x-1, n=9, p=hypotheses[y]) * uniform_posterior[y]
        gaussian_reward_distribution[x-1] += binom.pmf(x-1, n=9, p=hypotheses[y]) * gaussian_posterior[y]
        low_reward_distribution[x-1] += binom.pmf(x-1, n=9, p=hypotheses[y]) * low_posterior[y]
        high_reward_distribution[x-1] += binom.pmf(x-1, n=9, p=hypotheses[y]) * high_posterior[y]

# print(high_reward_distribution)

# Computing thresholds

# this function takes in a posterior and how many draws left and calculates the threshold
# optional parameter is the method type, defaults to marginalization, can do sum or mean also
# horizon = 1 means there is one egg to draw after this one, meaning this is your last choice to accept/reject since the last one is a forced accept
def compute_threshold(posterior, horizon, method="marginalization"):
    rewards = np.arange(1, 11)
    reward_distribution = np.zeros(10)
    hypotheses = np.linspace(0, 1, 101)

    for x in rewards:
        for y in range(len(hypotheses)):  # for every hypothesis
            reward_distribution[x-1] += binom.pmf(x-1, n=9, p=hypotheses[y]) * posterior[y]

    # ev is literally just dot product between rewards and reward distribution vectors
    # ev is also threshold for horizon = 1
    threshold = np.dot(rewards, reward_distribution)

    # backwards induction/Bellman part!
    for _ in range(horizon - 1):
        threshold = np.dot(np.maximum(rewards, threshold), reward_distribution)

    return threshold

# ai future-belief-aware thresholds
def compute_threshold_future(posterior, horizon):

    rewards = np.arange(1, 11)
    reward_distribution = np.zeros(10)

    # compute posterior predictive distribution
    for x in rewards:
        for y in range(len(hypotheses)):
            reward_distribution[x-1] += (
                binom.pmf(x-1, n=9, p=hypotheses[y])
                * posterior[y]
            )

    # base case: last egg is a forced accept
    if horizon == 1:
        return np.dot(rewards, reward_distribution)

    threshold = 0

    for x in rewards:

        probability = reward_distribution[x-1]

        if probability == 0:
            continue

        # imagine observing this reward
        future_posterior = compute_posteriors(posterior, [x])

        # compute continuation value under the new beliefs
        continuation = compute_threshold_future(
            future_posterior, horizon - 1
        )

        # choose between accepting and rejecting
        value = max(x, continuation)

        # weight by probability of observing this reward
        threshold += probability * value

    return threshold


def compute_posteriors(prior, observations):
    
    posterior = prior.copy()

    # you have to do this because the prior is defined using densities not "masses"
    posterior /= posterior.sum()

    for x in observations:
        likelihood = binom.pmf(x-1, n=9, p=hypotheses)
        posterior = likelihood * posterior
        posterior /= posterior.sum()

    return posterior

observations = [4, 1, 4, 2, 1]

uniform_posterior = compute_posteriors(uniform_prior, observations)
gaussian_posterior = compute_posteriors(gaussian_prior, observations)
low_posterior = compute_posteriors(low_prior, observations)
high_posterior = compute_posteriors(high_prior, observations)


# compare two hypotheses
# takees in two distributions (of p) plus an array of observations
def model_selection(posterior, base, observations):

    # have to copy otherwise it changes the original variable
    same = posterior.copy()
    new = base.copy()

    # normalize priors (make them between 0 and 1, and have them all sum to 1)
    same /= same.sum()
    new /= new.sum()

    # Bernoulli style
    model_probs = np.array([0.5, 0.5])
    model_hypotheses = np.array(["same", "new"])

    for x in observations:

        # likelihood is recalculated for each observation
        likelihood = binom.pmf(x-1, n=9, p=hypotheses)

        # evidence for each model
        # "marginal likelihood"
        # this is like our original model's likelihood but each hypothesis has a distribution which needs to be marginalized
        same_evidence = np.dot(likelihood, same)
        new_evidence = np.dot(likelihood, new)

        # update higher-level beliefs of the two hypotheses
        model_probs *= [same_evidence, new_evidence]
        model_probs /= model_probs.sum()

        # here we are simply computing the lower-level updating
        same = compute_posteriors(same, [x])
        new = compute_posteriors(new, [x])

    # returns the updated h1 and h2 distributions plus the probabilities of each of them
    return same, new, model_probs

print(compute_threshold(uniform_posterior, 1), compute_threshold(gaussian_posterior, 1), compute_threshold(low_posterior, 1), compute_threshold(high_posterior, 1))
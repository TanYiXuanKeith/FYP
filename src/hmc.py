import numpy as np
import jax.numpy as jnp
from leapfrog import leapfrog

def hmc(theta, epsilon, L, M, pdf):
    """
    Hamiltonian Monte Carlo (HMC).

    Parameters
    ----------
    theta : array
        Initial position.
    epsilon : float
        Leapfrog step size.
    L : int
        Number of leapfrog steps per iteration.
    M : int
        Number of HMC iterations.
    pdf : callable
        Target probability density function.

    Returns
    -------
    samples : jnp.ndarray
        Generated samples, including initial position.
    acceptance_rate : float
        Proportion of accepted proposals.
    """

    theta = jnp.asarray(theta, dtype=float)

    samples = [theta]
    accepted = 0

    for m in range(M):

        # Step 1: Sample momentum
        r = jnp.asarray(np.random.normal(size=theta.shape))

        # Step 2: Initialise proposed state
        theta_proposed = theta.copy()
        r_proposed = r.copy()

        # Step 3: Perform L leapfrog steps
        for i in range(L):
            theta_proposed, r_proposed = leapfrog(
                theta_proposed, r_proposed, epsilon, pdf
            )

        # Step 4: Calculate Hamiltonian energies
        H_initial = (
            -jnp.log(pdf(theta))
            + 0.5 * jnp.sum(r**2)
        )

        H_proposed = (
            -jnp.log(pdf(theta_proposed))
            + 0.5 * jnp.sum(r_proposed**2)
        )

        # Calculate log acceptance probability, use log on alpha to avoid calculations with too large/small exponentials
        log_alpha = jnp.minimum(
            0.0, H_initial - H_proposed
        )

        # Step 5: Accept or reject proposal
        if np.log(np.random.uniform()) < float(log_alpha):
            theta = theta_proposed
            accepted += 1

        # Store current position
        samples.append(theta)

    acceptance_rate = accepted / M

    return jnp.stack(samples), acceptance_rate
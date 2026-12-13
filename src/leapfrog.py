import jax
import jax.numpy as jnp

def leapfrog(theta, r, epsilon, pdf):
    """
    Perform one leapfrog integration step.

    Parameters
    ----------
    theta : array
        Current position.
    r : array
        Current momentum.
    epsilon : float
        Step size.
    pdf : callable
        Target probability density function.

    Returns
    -------
    theta_new : array
        Updated position.
    r_new : array
        Updated momentum.
    """

    # Log-density function
    def log_pdf(theta):
        return jnp.log(pdf(theta))

    # Automatically differentiate log-density
    grad_log_pdf = jax.grad(log_pdf)

    # Step 1: Half-step momentum update
    r_half = r + (epsilon / 2) * grad_log_pdf(theta)

    # Step 2: Full-step position update
    theta_new = theta + epsilon * r_half

    # Step 3: Half-step momentum update
    r_new = r_half + (epsilon / 2) * grad_log_pdf(theta_new)

    return theta_new, r_new
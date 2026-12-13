import numpy as np
import jax.numpy as jnp
from leapfrog import leapfrog


def build_tree(theta, r, log_u, v, j, epsilon, pdf,
               delta_max=1000):
    """
    Recursive BuildTree from B3, Algorithm 3.

    Returns
    -------
    theta_minus, r_minus : leftmost state
    theta_plus, r_plus   : rightmost state
    theta_candidate      : selected candidate position
    n                    : number of eligible states
    s                    : stopping indicator
    n_steps              : number of leapfrog steps performed
    """

    # Base case: j = 0
    if j == 0:

        # Take one leapfrog step in direction v
        theta_new, r_new = leapfrog(
            theta, r, v * epsilon, pdf
        )

        # Log joint density
        joint = float(
            jnp.log(pdf(theta_new))
            - 0.5 * jnp.sum(r_new**2)
        )

        # Check slice eligibility
        n = int(log_u <= joint)

        # Check excessive energy error
        s = int(joint > log_u - delta_max)

        # One leapfrog step was performed
        n_steps = 1

        return (
            theta_new, r_new,
            theta_new, r_new,
            theta_new, n, s, n_steps
        )

    # Recursive case: construct first subtree
    (
        theta_minus, r_minus,
        theta_plus, r_plus,
        theta_candidate, n, s, n_steps
    ) = build_tree(
        theta, r, log_u, v, j - 1,
        epsilon, pdf, delta_max
    )

    if s == 1:

        # Construct second subtree
        if v == -1:
            (
                theta_minus, r_minus,
                _, _,
                theta_candidate2, n2, s2, n_steps2
            ) = build_tree(
                theta_minus, r_minus, log_u,
                v, j - 1, epsilon, pdf, delta_max
            )

        else:
            (
                _, _,
                theta_plus, r_plus,
                theta_candidate2, n2, s2, n_steps2
            ) = build_tree(
                theta_plus, r_plus, log_u,
                v, j - 1, epsilon, pdf, delta_max
            )

        # Count leapfrog steps from both subtrees
        n_steps += n_steps2

        # Candidate selection
        if n + n2 > 0:
            if np.random.uniform() < n2 / (n + n2):
                theta_candidate = theta_candidate2

        # Check U-turn criterion
        displacement = theta_plus - theta_minus

        s = int(
            s2 == 1
            and float(jnp.dot(displacement, r_minus)) >= 0
            and float(jnp.dot(displacement, r_plus)) >= 0
        )

        # Combine eligible state counts
        n = n + n2

    return (
        theta_minus, r_minus,
        theta_plus, r_plus,
        theta_candidate, n, s, n_steps
    )


def nuts(theta, epsilon, M, pdf):
    """
    Efficient No-U-Turn Sampler from B3, Algorithm 3.

    Parameters
    ----------
    theta : array
        Initial position.
    epsilon : float
        Leapfrog step size.
    M : int
        Number of NUTS iterations.
    pdf : callable
        Target probability density function.

    Returns
    -------
    samples : jnp.ndarray
        Generated positions, including initial position.
    leapfrog_counts : np.ndarray
        Number of leapfrog steps performed in each iteration.
    """

    if epsilon <= 0:
        raise ValueError("epsilon must be positive.")

    if not isinstance(M, (int, np.integer)) or M < 1:
        raise ValueError("M must be a positive integer.")

    theta = jnp.atleast_1d(
        jnp.asarray(theta, dtype=float)
    )

    samples = [theta]
    leapfrog_counts = []

    for m in range(M):

        # Initialise leapfrog counter
        total_steps = 0

        # Step 1: Resample momentum
        r0 = jnp.asarray(
            np.random.normal(size=theta.shape)
        )

        # Step 2: Resample slice variable in log space
        joint0 = float(
            jnp.log(pdf(theta))
            - 0.5 * jnp.sum(r0**2)
        )

        log_u = joint0 + np.log(np.random.uniform())

        # Step 3: Initialise trajectory
        theta_minus = theta.copy()
        theta_plus = theta.copy()

        r_minus = r0.copy()
        r_plus = r0.copy()

        theta_candidate = theta.copy()

        j = 0
        n = 1
        s = 1

        # Step 4: Expand trajectory recursively
        while s == 1:

            # Choose forward or backward direction
            v = np.random.choice([-1, 1])

            if v == -1:
                (
                    theta_minus, r_minus,
                    _, _,
                    theta_new, n_new, s_new, n_steps
                ) = build_tree(
                    theta_minus, r_minus,
                    log_u, v, j, epsilon, pdf
                )

            else:
                (
                    _, _,
                    theta_plus, r_plus,
                    theta_new, n_new, s_new, n_steps
                ) = build_tree(
                    theta_plus, r_plus,
                    log_u, v, j, epsilon, pdf
                )

            # Count leapfrog steps
            total_steps += n_steps

            # Step 5: Select candidate
            if s_new == 1:
                probability = min(1.0, n_new / n )

                if np.random.uniform() < probability:
                    theta_candidate = theta_new

            # Update eligible state count
            n = n + n_new

            # Step 6: Check global U-turn criterion
            displacement = theta_plus - theta_minus

            s = int(
                s_new == 1
                and float(jnp.dot(displacement, r_minus)) >= 0
                and float(jnp.dot(displacement, r_plus)) >= 0
            )

            # Increase tree depth
            j += 1

        # Store selected position
        theta = theta_candidate
        samples.append(theta)

        # Store number of leapfrog steps in this iteration
        leapfrog_counts.append(total_steps)

    return jnp.stack(samples), np.array(leapfrog_counts)
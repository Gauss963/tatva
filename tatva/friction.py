"""Friction constitutive updates for explicit Tatva simulations."""

from __future__ import annotations

import jax
import jax.numpy as jnp


def _asinh_exp(log_value: jax.Array) -> jax.Array:
    """Evaluate ``asinh(exp(log_value))`` without overflowing."""
    positive_log = jnp.maximum(log_value, 0.0)
    negative_log = jnp.minimum(log_value, 0.0)
    positive_branch = positive_log + jnp.log1p(
        jnp.sqrt(1.0 + jnp.exp(-2.0 * positive_log))
    )
    negative_branch = jnp.arcsinh(jnp.exp(negative_log))
    return jnp.where(log_value >= 0.0, positive_branch, negative_branch)


def update_ageing_state(
    state: jax.Array,
    slip_rate: jax.Array,
    dt: float | jax.Array,
    characteristic_slip: float | jax.Array,
) -> jax.Array:
    """Advance the Dieterich ageing law exactly over one constant-rate step.

    The state variable follows ``state_dot = 1 - |V| state / D``.  Using the
    exact constant-rate update instead of forward Euler keeps the state
    positive for time steps that span a large fraction of ``D / |V|``.
    """
    velocity = jnp.abs(slip_rate)
    step_slip = velocity * dt / characteristic_slip
    decay = jnp.exp(-step_slip)
    safe_step_slip = jnp.maximum(step_slip, jnp.finfo(state.dtype).eps)
    age_increment = dt * (-jnp.expm1(-safe_step_slip)) / safe_step_slip
    sliding_state = state * decay + age_increment
    return jnp.where(velocity > 0.0, sliding_state, state + dt)


def velocity_weakening_strengthening_coefficient(
    slip_rate: jax.Array,
    state: jax.Array,
    *,
    reference_friction: float | jax.Array,
    direct_effect: float | jax.Array,
    state_effect: float | jax.Array,
    reference_velocity: float | jax.Array,
    reference_state: float | jax.Array,
) -> jax.Array:
    """Evaluate the finite-at-rest VWS rate-and-state friction coefficient.

    This is the velocity-weakening/strengthening form used by Rezakhani et al.::

        f = f0 + a log(1 + |V| / V*) + b log(1 + state / state*)
    """
    velocity = jnp.abs(slip_rate)
    positive_state = jnp.maximum(state, 0.0)
    return (
        reference_friction
        + direct_effect * jnp.log1p(velocity / reference_velocity)
        + state_effect * jnp.log1p(positive_state / reference_state)
    )


def regularized_rate_state_strength(
    slip_rate: jax.Array,
    normal_stress: jax.Array,
    state: jax.Array,
    *,
    reference_friction: float | jax.Array,
    direct_effect: float | jax.Array,
    state_effect: float | jax.Array,
    reference_velocity: float | jax.Array,
    characteristic_slip: float | jax.Array,
) -> jax.Array:
    """Evaluate the SCEC TPV101 regularized rate-and-state strength.

    ``normal_stress`` is positive in compression. All dimensional arguments
    must use one consistent unit system.
    """
    velocity = jnp.abs(slip_rate)
    positive_state = jnp.maximum(state, jnp.finfo(state.dtype).tiny)
    log_argument = (
        jnp.log(jnp.maximum(velocity, jnp.finfo(velocity.dtype).tiny))
        - jnp.log(2.0 * reference_velocity)
        + (
            reference_friction
            + state_effect
            * jnp.log(reference_velocity * positive_state / characteristic_slip)
        )
        / direct_effect
    )
    strength = direct_effect * normal_stress * _asinh_exp(log_argument)
    return jnp.where(velocity > 0.0, strength, 0.0)


def regularized_rate_state_initial_state(
    slip_rate: jax.Array,
    shear_stress: jax.Array,
    normal_stress: jax.Array,
    *,
    reference_friction: float | jax.Array,
    direct_effect: jax.Array,
    state_effect: float | jax.Array,
    reference_velocity: float | jax.Array,
    characteristic_slip: float | jax.Array,
) -> jax.Array:
    """Return the TPV101 state that exactly supports a prescribed traction.

    This is the analytic inverse of :func:`regularized_rate_state_strength`.
    """
    stress_ratio = jnp.abs(shear_stress) / (direct_effect * normal_stress)
    log_two_sinh = stress_ratio + jnp.log1p(-jnp.exp(-2.0 * stress_ratio))
    log_state = (
        jnp.log(characteristic_slip / reference_velocity)
        + (
            direct_effect * log_two_sinh
            - reference_friction
            - direct_effect * jnp.log(jnp.abs(slip_rate) / reference_velocity)
        )
        / state_effect
    )
    return jnp.exp(log_state)


def steady_state_age(
    slip_rate: jax.Array,
    characteristic_slip: float | jax.Array,
) -> jax.Array:
    """Return the steady-state age ``D / |V|`` for non-zero slip rate."""
    velocity = jnp.abs(slip_rate)
    return characteristic_slip / velocity

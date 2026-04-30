import math

def fully_adaptive_comp(epsilons, deltas, delta_prime):
    """
    Fully-adaptive inter-layer composition bound.
    """
    # print(K)
    # sum_{i=1}^K ε_i^2
    if delta_prime > 0:
        s2 = sum(float(epsilons[i]) ** 2 for i in range(len(epsilons)))

        # y* = -sqrt(2 log(1/delta')) + sqrt(2 log(1/delta') + alpha)
        log_inv = math.log(1.0 / delta_prime)

        # Term 1:
        term1 = (
            math.sqrt(2.0 * s2 * log_inv)
            + 0.5 * s2
        )
        gamma = 2 * s2
        inside_log = (1.0 / delta_prime) * math.sqrt((s2 + gamma) / gamma)
        # inside_log should be > 1 typically; still safe as long as > 0.
        if inside_log <= 0.0:
            raise ValueError("Invalid inside_log <= 0 (check gamma and delta_prime).")

        term2 = math.sqrt(2.0 * math.log(inside_log) * (gamma + s2)) + 0.5 * s2
        term3 = float(sum(epsilons))
        eps = min(term1, term2, term3)
        delta = delta_prime + float(sum(deltas))
    else:
        eps = float(sum(epsilons))
        delta = float(sum(deltas))
    return eps, delta

def kairouz_parallel_comp(epsilons, deltas, tilde_delta):
    """
    Kairouz-Oh-Viswanath (ICML'15) advanced composition upper bound for composing
    a *batch* of mechanisms, as in the bound shown in your screenshot (Eq. (7)).
    """
    if len(epsilons) != len(deltas):
        raise ValueError("epsilons and deltas must have the same length.")
    # if not (0.0 < tilde_delta < 1.0):
    #     raise ValueError("tilde_delta must be in (0, 1).")
    if len(epsilons) == 0:
        return 0.0, 0.0

    # Validate inputs
    for i, (e_i, d_i) in enumerate(zip(epsilons, deltas)):
        if e_i < 0:
            raise ValueError(f"epsilons[{i}] must be >= 0.")
        if not (0.0 <= d_i < 1.0):
            raise ValueError(f"deltas[{i}] must be in [0, 1).")

    if tilde_delta > 0:
        sum_eps = float(sum(epsilons))
        sum_eps2 = float(sum(e * e for e in epsilons))

        # term: sum_i ((e^{eps_i} - 1) * eps_i / (e^{eps_i} + 1))
        # = sum_i eps_i * tanh(eps_i/2) (more stable)
        sum_frac = float(sum(e * math.tanh(e / 2.0) for e in epsilons))

        # sqrt( sum_i 2 eps_i^2 * log( ... ) ) = sqrt( 2 * sum_eps2 * log( ... ) )
        if sum_eps2 == 0.0:
            # All eps_i = 0 => composed epsilon is 0 regardless
            eps_tilde = 0.0
        else:
            log_term1 = math.log(math.e + math.sqrt(sum_eps2) / tilde_delta)  # log(e + sqrt(sum eps^2)/tilde_delta)
            log_term2 = math.log(1.0 / tilde_delta)                           # log(1/tilde_delta)

            cand1 = sum_eps
            cand2 = sum_frac + math.sqrt(2.0 * sum_eps2 * log_term1)
            cand3 = sum_frac + math.sqrt(2.0 * sum_eps2 * log_term2)

            eps_tilde = min(cand1, cand2, cand3)

    else:
        eps_tilde = float(sum(epsilons))
    log_prod = 0.0
    for d in deltas:
        # log(1 - d) is safe since d < 1
        log_prod += math.log1p(-d)
    prod = math.exp(log_prod)
    delta_total = 1.0 - (1.0 - tilde_delta) * prod

    # Numeric guard (due to float rounding)
    delta_total = min(max(delta_total, 0.0), 1.0)
    return eps_tilde, delta_total

if __name__ == "__main__":
    esp_per_m = 0.00001
    delta_per_m = 0
    delta_prime = 1e-7
    epsilons = [esp_per_m] * 5
    deltas = [delta_per_m] * 5
    esp, delta = kairouz_parallel_comp(epsilons, deltas, delta_prime)
    print(esp, delta)
    esp, delta = fully_adaptive_comp(epsilons, deltas, delta_prime)
    print(esp, delta)
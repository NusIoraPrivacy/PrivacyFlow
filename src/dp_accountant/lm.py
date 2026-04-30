import math

def adaptive_esp_homo(eps, delta, k):
    """Compute the adaptive epsilon using advanced composition.

    Args:
        eps : epsilon for each token.
        delta (float): Target delta value.
        k: number of tokens in the output.

    Returns:
        float: The composed epsilon value.
    """
    sum_eps = eps * k
    sum_eps_v2 = (eps/(1-math.exp(-eps))-1-math.log(eps/(1-math.exp(-eps))))*k
    sum_eps_sq = eps ** 2 * k
    sum_eps_v2 = sum_eps_v2 + math.sqrt(0.5 * sum_eps_sq * math.log(1 / delta))
    eps_g = min(sum_eps, sum_eps_v2)
    return eps_g

if __name__ == "__main__":
    eps = 1
    delta = 1e-5
    k = 50
    eps_total = adaptive_esp_homo(eps, delta, k)
    print(eps_total)
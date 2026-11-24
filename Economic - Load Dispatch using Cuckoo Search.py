import numpy as np
import math
a = np.array([0.008, 0.009, 0.007])
b = np.array([7.0,   6.3,   6.8])
c = np.array([200.0, 180.0, 140.0])
P_min = np.array([10.0, 10.0, 10.0])
P_max = np.array([85.0, 80.0, 70.0])
P_demand = 150.0
B_matrix = np.array([
    [0.0218, 0.0093, 0.0028],
    [0.0093, 0.0228, 0.0017],
    [0.0028, 0.0017, 0.0179]
]) * 1e-2
def objective_function(P):
    fuel_cost = np.sum(a * (P ** 2) + b * P + c)
    P_loss = np.dot(P, np.dot(B_matrix, P))
    power_mismatch = abs(np.sum(P) - (P_demand + P_loss))
    penalty_factor = 1000.0
    total_cost = fuel_cost + penalty_factor * (power_mismatch ** 2)
    return total_cost, fuel_cost, P_loss
def enforce_bounds(P, P_min, P_max):
    return np.clip(P, P_min, P_max)
def levy_flight(nests, best_nest, alpha=0.01, beta=1.5):
    n_nests, dim = nests.shape
    num = math.gamma(1 + beta) * math.sin(math.pi * beta / 2)
    den = math.gamma((1 + beta) / 2) * beta * (2 ** ((beta - 1) / 2))
    sigma_u = (num / den) ** (1 / beta)
    new_nests = np.zeros_like(nests)
    for i in range(n_nests):
        u = np.random.normal(0, sigma_u, dim)
        v = np.random.normal(0, 1, dim)
        step = u / (np.abs(v) ** (1 / beta))
        step_size = alpha * step * (nests[i] - best_nest)
        candidate = nests[i] + step_size * np.random.randn(dim)
        new_nests[i] = enforce_bounds(candidate, P_min, P_max)
    return new_nests
def randomize_nests(nests, pa=0.25):
    n_nests, dim = nests.shape
    discovery_mask = np.random.rand(n_nests, dim) < pa
    perm1 = nests[np.random.permutation(n_nests)]
    perm2 = nests[np.random.permutation(n_nests)]
    step_size = np.random.rand() * (perm1 - perm2)
    new_nests = nests + step_size * discovery_mask
    for i in range(n_nests):
        new_nests[i] = enforce_bounds(new_nests[i], P_min, P_max)
    return new_nests
def cuckoo_search_eld(n_nests=40, max_iter=1000, pa=0.25, alpha=0.01, beta=1.5):
    dim = len(P_min)
    nests = P_min + np.random.rand(n_nests, dim) * (P_max - P_min)
    fitness = np.array([objective_function(nest)[0] for nest in nests])
    best_idx = np.argmin(fitness)
    best_nest = nests[best_idx].copy()
    best_fitness = fitness[best_idx]
    for _ in range(max_iter):
        levy_candidates = levy_flight(nests, best_nest, alpha, beta)
        for i in range(n_nests):
            cand_fitness = objective_function(levy_candidates[i])[0]
            j = np.random.randint(0, n_nests)  
            if cand_fitness < fitness[j]:
                nests[j] = levy_candidates[i]
                fitness[j] = cand_fitness
        random_candidates = randomize_nests(nests, pa)
        for i in range(n_nests):
            cand_fitness = objective_function(random_candidates[i])[0]
            if cand_fitness < fitness[i]:
                nests[i] = random_candidates[i]
                fitness[i] = cand_fitness
        current_best_idx = np.argmin(fitness)
        if fitness[current_best_idx] < best_fitness:
            best_fitness = fitness[current_best_idx]
            best_nest = nests[current_best_idx].copy()
    return best_nest
if __name__ == "__main__":
    np.random.seed(42)
    optimal_P = cuckoo_search_eld(n_nests=40, max_iter=1000, pa=0.25)
    total_obj, fuel_cost, P_loss = objective_function(optimal_P)
    print("--- Optimal Economic Load Dispatch Results ---")
    for i, p_val in enumerate(optimal_P):
        print(f"Generator {i+1} Output : {p_val:.4f} MW (Limits: {P_min[i]}-{P_max[i]} MW)")
    print("-" * 46)
    print(f"Total Power Generated : {np.sum(optimal_P):.4f} MW")
    print(f"Power Demand          : {P_demand:.4f} MW")
    print(f"Transmission Losses   : {P_loss:.4f} MW")
    print(f"Power Mismatch        : {abs(np.sum(optimal_P) - (P_demand + P_loss)):.6f} MW")
    print(f"Total Fuel Cost       : ${fuel_cost:.4f} / hr")

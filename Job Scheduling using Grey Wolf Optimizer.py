import numpy as np
job_times = np.array([12, 7, 15, 9, 20, 11, 8, 14, 6, 18])
num_jobs = len(job_times)
num_machines = 3
def decode_schedule(position):
    return np.clip(np.round(position), 0, num_machines - 1).astype(int)
def calculate_makespan(position):
    machine_assignments = decode_schedule(position)
    machine_loads = np.zeros(num_machines)
    for job_idx, machine_id in enumerate(machine_assignments):
        machine_loads[machine_id] += job_times[job_idx]
    makespan = np.max(machine_loads)
    return makespan, machine_loads
def update_wolf_positions(positions, alpha_pos, beta_pos, delta_pos, a, lb, ub):
    n_wolves, dim = positions.shape
    new_positions = np.zeros_like(positions)
    for i in range(n_wolves):
        for j in range(dim):
            r1, r2 = np.random.rand(), np.random.rand()
            A1 = 2 * a * r1 - a
            C1 = 2 * r2
            D_alpha = abs(C1 * alpha_pos[j] - positions[i, j])
            X1 = alpha_pos[j] - A1 * D_alpha
            r1, r2 = np.random.rand(), np.random.rand()
            A2 = 2 * a * r1 - a
            C2 = 2 * r2
            D_beta = abs(C2 * beta_pos[j] - positions[i, j])
            X2 = beta_pos[j] - A2 * D_beta
            r1, r2 = np.random.rand(), np.random.rand()
            A3 = 2 * a * r1 - a
            C3 = 2 * r2
            D_delta = abs(C3 * delta_pos[j] - positions[i, j])
            X3 = delta_pos[j] - A3 * D_delta
            new_positions[i, j] = (X1 + X2 + X3) / 3.0
    return np.clip(new_positions, lb, ub)
def randomize_wolves(positions, lb, ub, mutation_rate=0.15):
    n_wolves, dim = positions.shape
    randomized_positions = positions.copy()
    mutation_mask = np.random.rand(n_wolves, dim) < mutation_rate
    random_values = np.random.uniform(lb, ub, (n_wolves, dim))
    randomized_positions[mutation_mask] = random_values[mutation_mask]
    return np.clip(randomized_positions, lb, ub)
def gwo_job_scheduling(n_wolves=30, max_iter=200, mutation_rate=0.15):
    dim = num_jobs
    lb = 0.0
    ub = float(num_machines - 1)
    positions = np.random.uniform(lb, ub, (n_wolves, dim))
    alpha_pos = np.zeros(dim)
    alpha_score = float("inf")
    beta_pos = np.zeros(dim)
    beta_score = float("inf")
    delta_pos = np.zeros(dim)
    delta_score = float("inf")
    for iteration in range(max_iter):
        for i in range(n_wolves):
            fitness, _ = calculate_makespan(positions[i])
            if fitness < alpha_score:
                delta_score, delta_pos = beta_score, beta_pos.copy()
                beta_score, beta_pos = alpha_score, alpha_pos.copy()
                alpha_score, alpha_pos = fitness, positions[i].copy()
            elif fitness < beta_score:
                delta_score, delta_pos = beta_score, beta_pos.copy()
                beta_score, beta_pos = fitness, positions[i].copy()
            elif fitness < delta_score:
                delta_score, delta_pos = fitness, positions[i].copy()
        a = 2.0 - iteration * (2.0 / max_iter)
        positions = update_wolf_positions(positions, alpha_pos, beta_pos, delta_pos, a, lb, ub)
        current_rate = mutation_rate * (1.0 - iteration / max_iter)
        randomized_candidates = randomize_wolves(positions, lb, ub, current_rate)
        for i in range(n_wolves):
            orig_fit, _ = calculate_makespan(positions[i])
            rand_fit, _ = calculate_makespan(randomized_candidates[i])
            if rand_fit < orig_fit:
                positions[i] = randomized_candidates[i]
    return alpha_pos, alpha_score
if __name__ == "__main__":
    np.random.seed(42)
    best_position, best_makespan = gwo_job_scheduling(n_wolves=30, max_iter=200, mutation_rate=0.15)
    best_assignments = decode_schedule(best_position)
    _, final_loads = calculate_makespan(best_position)
    print("--- Optimal Job Scheduling Results (Randomized GWO) ---")
    print(f"Total Workload     : {np.sum(job_times)} mins")
    print(f"Theoretical Ideal  : {np.sum(job_times) / num_machines:.2f} mins/machine")
    print(f"Achieved Makespan  : {best_makespan:.2f} mins\n")
    for m in range(num_machines):
        assigned_jobs = [f"J{idx+1}({job_times[idx]}m)" for idx, m_id in enumerate(best_assignments) if m_id == m]
        print(f"Machine {m+1} [Load: {final_loads[m]:5.1f}m] -> {', '.join(assigned_jobs)}")

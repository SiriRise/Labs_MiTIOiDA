import random
import time
import matplotlib.pyplot as plt


def linear_search(arr):
    """Одномерный последовательный поиск максимума в массиве."""
    if not arr:
        raise ValueError("Массив не должен быть пустым")

    start = time.perf_counter()
    max_val = arr[0]
    max_idx = 0
    comparisons = 0

    for i in range(1, len(arr)):
        comparisons += 1
        if arr[i] > max_val:
            max_val = arr[i]
            max_idx = i

    elapsed = time.perf_counter() - start
    return max_val, max_idx, comparisons, elapsed


def genetic_algorithm(arr, pop_size=20, generations=30, mutation_rate=0.1, seed=None):
    """Поиск максимума в массиве с помощью генетического алгоритма."""
    if not arr:
        raise ValueError("Массив не должен быть пустым")
    if seed is not None:
        random.seed(seed)

    start = time.perf_counter()
    arr_size = len(arr)
    mutation_step = max(30, arr_size // 20)
    population = [random.randint(0, arr_size - 1) for _ in range(pop_size)]
    evals = 0

    history_best = []
    history_avg = []

    for _ in range(generations):
        population.sort(key=lambda i: arr[i], reverse=True)
        evals += pop_size

        best_val = arr[population[0]]
        avg_val = sum(arr[i] for i in population) / pop_size
        history_best.append(best_val)
        history_avg.append(avg_val)

        new_pop = [population[0]]  # элитизм: сохраняем лучшую особь
        top_half = population[:max(2, pop_size // 2)]

        while len(new_pop) < pop_size:
            p1, p2 = random.sample(top_half, 2)
            child = (p1 + p2) // 2
            if random.random() < mutation_rate:
                child += random.randint(-mutation_step, mutation_step)
                child = max(0, min(arr_size - 1, child))
            new_pop.append(child)

        population = new_pop

    population.sort(key=lambda i: arr[i], reverse=True)
    evals += pop_size
    best_idx = population[0]
    elapsed = time.perf_counter() - start
    return arr[best_idx], best_idx, evals, elapsed, history_best, history_avg


def plot_results(history_best, history_avg, true_max, ga_max):
    generations = list(range(1, len(history_best) + 1))

    plt.figure(figsize=(9, 5))
    plt.plot(generations, history_best, marker="o", markersize=4, color="royalblue", label="Лучшее значение в поколении (ГА)")
    plt.plot(generations, history_avg, linestyle="--", color="orange", label="Среднее значение популяции (ГА)")
    plt.axhline(true_max, color="red", linestyle=":", linewidth=2, label=f"Истинный максимум (одномерный поиск = {true_max})")

    plt.title(f"Сходимость генетического алгоритма (итог ГА: {ga_max})", fontsize=12)
    plt.xlabel("Поколение")
    plt.ylabel("Значение элемента массива")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig("ga_vs_linear.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    random.seed(42)
    arr_size = 500000
    arr = [random.randint(0, 100000) for _ in range(arr_size)]

    lin_val, lin_idx, lin_cmp, lin_time = linear_search(arr)

    ga_val, ga_idx, ga_evals, ga_time, hist_best, hist_avg = genetic_algorithm(
        arr, pop_size=20, generations=30, mutation_rate=0.1, seed=42
    )

    diff = lin_val - ga_val
    accuracy_str = f"{(ga_val / lin_val) * 100:.4f}%" if lin_val != 0 else "не опр."

    print(f"=== РЕЗУЛЬТАТЫ СРАВНЕНИЯ (N = {arr_size}) ===")
    print(f"Одномерный поиск: максимум = {lin_val} (индекс {lin_idx}), проверок = {lin_cmp}, время = {lin_time:.6f} сек")
    print(f"Генетический алг: максимум = {ga_val} (индекс {ga_idx}), оценок = {ga_evals}, время = {ga_time:.6f} сек")
    print(f"Отклонение: {diff} (точность ГА: {accuracy_str})")

    plot_results(hist_best, hist_avg, lin_val, ga_val)

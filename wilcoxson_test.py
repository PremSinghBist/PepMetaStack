from scipy.stats import wilcoxon


def wilcoxson_test(base_metrics, new_metrics):
    '''Performs Wilcoxon signed-rank test between two sets of performance metrics.'''
    stat, p_value = wilcoxon(base_metrics, new_metrics)
    print(f"Wilcoxon test statistic: {stat}, p-value: {p_value}")
    #Save statistic and p-value to a file results/wilcoxon_test_results.txt
    with open("./results/ecoli_random_seed_ablation/wilcoxon_test_results.txt", "w") as f:
        f.write(f"Wilcoxon test statistic: {stat}, p-value: {p_value}\n")
    return stat, p_value

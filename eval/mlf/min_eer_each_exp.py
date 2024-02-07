import mlflow
from tqdm import tqdm

mlflow.set_tracking_uri("https://mlflow.infra.deepsign.de")
experiments = mlflow.search_experiments()

client = mlflow.tracking.MlflowClient("https://mlflow.infra.deepsign.de")

results = {}
for experiment in tqdm(experiments):
    experiment_name = experiment.name
    runs = mlflow.search_runs(experiment.experiment_id, output_format="list")
    best_run_metric = None
    best_run_name = None
    for run in runs:
        metrics = client.get_metric_history(run.info.run_id, "val_eer")
        if len(metrics) == 0:
            continue
        metrics.sort(key=lambda x: x.value)
        candidate = metrics[0]
        if best_run_metric is None and candidate.value > 0.01:
            best_run_metric = candidate
            best_run_name = run.info.run_name
        elif 0.01 < candidate.value < best_run_metric.value:
            best_run_metric = candidate
            best_run_name = run.info.run_name
    results[experiment_name] = (best_run_name, best_run_metric)
for (k, v) in results.items():
    print(f"{k}:", v)

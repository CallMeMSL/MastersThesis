import mlflow
from tqdm import tqdm

mlflow.set_tracking_uri("https://mlflow.infra.deepsign.de")
experiments = mlflow.search_experiments()

client = mlflow.tracking.MlflowClient("https://mlflow.infra.deepsign.de")

results = {}
for experiment in tqdm(experiments):
    experiment_name = experiment.name
    runs = mlflow.search_runs(experiment.experiment_id, output_format="list")
    for run in runs:
        best_run_metric = None
        metrics = client.get_metric_history(run.info.run_id, "val_eer")
        if len(metrics) == 0:
            continue
        metrics.sort(key=lambda x: x.value)
        candidate = metrics[0]
        if best_run_metric is None:
            best_run_metric = candidate
            print("doood")
        elif 0.01 < candidate.value < best_run_metric.value:
            best_run_metric = candidate
            print("doood")
        run_id = run.info.run_id
        if run_id is not None:
            with mlflow.start_run(run_id=run_id) as finished_run:
                mlflow.log_metric("min_val_eer", best_run_metric.value)

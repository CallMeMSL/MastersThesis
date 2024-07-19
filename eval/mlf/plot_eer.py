import matplotlib.pyplot as plt
import mlflow

run_names = ["adam - ChoosingArchitectureTapeHorrible", "radam - CarabaoCollectorConfirmationArch"]
runs_ids = ["aeb444797a9b4db999ca90dd8ce50739", "a6a8d419f42547bd94567d5dff042637"]
mlflow_tracking_uri = "https://mlflow.infra.deepsign.de"
mlflow.set_tracking_uri(mlflow_tracking_uri)
client = mlflow.tracking.MlflowClient(tracking_uri=mlflow_tracking_uri)

values = []

metric = "val_eer"

for id in runs_ids:
    metrics = client.get_metric_history(id, metric)
    vals = [m.value for m in metrics]
    values.append(vals)

for v, n in zip(values, run_names):
    plt.plot(v, label=n)

plt.ylabel(metric)
plt.xlabel("Epoch")
plt.legend()
plt.show()

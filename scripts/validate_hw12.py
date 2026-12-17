"""Verify MLflow persistence across one Pod replacement in the HW10 lab."""

import argparse
import hashlib
import io
import json
import subprocess
import sys
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from mlflow import MlflowClient

CONTEXT = "kind-mlops-hw10"
KUBE = ["kubectl", "--context", CONTEXT, "-n", "hw12"]
REPORT = Path("reports/hw12_validation.json")
CONTENT = b"HW12 MLflow persistence check\n"


def kube(*args):
    return subprocess.check_output([*KUBE, *args], text=True).strip()


def get(*args):
    return json.loads(kube("get", *args, "-o", "json"))


@contextmanager
def forward():
    with subprocess.Popen(
        [*KUBE, "port-forward", "--address", "127.0.0.1", "svc/mlflow", ":5000"],
        stdout=subprocess.PIPE,
        text=True,
    ) as proc:
        try:
            assert proc.stdout is not None
            line = proc.stdout.readline()
            if not line.startswith("Forwarding from 127.0.0.1:"):
                raise RuntimeError(f"Port forwarding failed: {line}")
            yield MlflowClient(tracking_uri="http://" + line.split()[2])
        finally:
            proc.terminate()


def snapshot():
    kube("rollout", "status", "deployment/mlflow", "--timeout=300s")
    (pod,) = get("pods", "-l", "app=mlflow")["items"]
    name = pod["metadata"]["name"]
    config = get("configmap/mlflow")["data"]
    args = kube("exec", name, "--", "cat", "/proc/1/cmdline").split("\0")
    for flag, key in [
        ("--backend-store-uri", "BACKEND_URI"),
        ("--artifacts-destination", "ARTIFACTS_DESTINATION"),
        ("--workers", "WORKERS"),
        ("--allowed-hosts", "ALLOWED_HOSTS"),
    ]:
        assert args[args.index(flag) + 1] == config[key]
    pvc = get("pvc/mlflow-store")
    deployments = {}
    for item in get("deployments", "-A")["items"]:
        meta = item["metadata"]
        ready = item["status"].get("availableReplicas", 0)
        assert ready == item["spec"]["replicas"]
        deployments[f"{meta['namespace']}/{meta['name']}"] = {
            "uid": meta["uid"],
            "generation": meta["generation"],
            "available": ready,
        }
    assert pvc["status"]["phase"] == "Bound"
    return {
        "pod": name,
        "pod_uid": pod["metadata"]["uid"],
        "pvc_uid": pvc["metadata"]["uid"],
        "pv": pvc["spec"]["volumeName"],
        "storage_class": pvc["spec"]["storageClassName"],
        "phase": pvc["status"]["phase"],
        "verified_config": config,
        "deployments": deployments,
    }


def read_run(client, run_id):
    run = client.get_run(run_id)
    with TemporaryDirectory() as directory:
        artifact = client.download_artifacts(run_id, "proof.txt", directory)
        digest = hashlib.sha256(Path(artifact).read_bytes()).hexdigest()
    return {
        "experiment_id": run.info.experiment_id,
        "run_id": run.info.run_id,
        "status": run.info.status,
        "params": run.data.params,
        "metrics": run.data.metrics,
        "sha256": digest,
    }


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable validation")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", help="Finish and verify an already logged HW12 run")
    options = parser.parse_args()
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(errors="backslashreplace")
    before = snapshot()
    with forward() as client:
        if options.resume:
            run_id = options.resume
            experiment = client.get_run(run_id).info.experiment_id
        else:
            experiment = client.create_experiment(f"hw12-{uuid4().hex}")
            run_id = client.create_run(experiment).info.run_id
            print("Created run", run_id, flush=True)
            client.log_param(run_id, "storage", "pvc")
            client.log_metric(run_id, "score", 0.875)
            with TemporaryDirectory() as directory:
                path = Path(directory) / "proof.txt"
                path.write_bytes(CONTENT)
                client.log_artifact(run_id, str(path))
        client.set_terminated(run_id)
        before["run"] = read_run(client, run_id)
        assert before["run"] == {
            "experiment_id": experiment,
            "run_id": run_id,
            "status": "FINISHED",
            "params": {"storage": "pvc"},
            "metrics": {"score": 0.875},
            "sha256": hashlib.sha256(CONTENT).hexdigest(),
        }
    print(json.dumps(before), flush=True)
    kube("delete", "pod", before["pod"], "--wait=true", "--timeout=120s")
    after = snapshot()
    with forward() as client:
        after["run"] = read_run(client, run_id)
    assert before["pod_uid"] != after["pod_uid"]
    for key in before.keys() - {"pod", "pod_uid"}:
        assert before[key] == after[key], key
    result = {
        "context": CONTEXT,
        "validated_at": datetime.now(UTC).isoformat(),
        "artifact": "proof.txt",
        "before": before,
        "after": after,
    }
    REPORT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("Verified", run_id)


if __name__ == "__main__":
    main()

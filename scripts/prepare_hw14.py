"""Prepare namespace-local prerequisites for the HW14 production values."""

import json
import secrets
import subprocess
from pathlib import Path

import yaml

NAMESPACE = "hw14"
KUBE = ["kubectl", "--context", "kind-mlops-hw10"]


def create_if_missing(manifest: dict) -> None:
    metadata = manifest["metadata"]
    metadata["namespace"] = NAMESPACE
    resource = f"{manifest['kind'].lower()}/{metadata['name']}"
    cmd = [*KUBE, "-n", NAMESPACE]
    if subprocess.check_output(
        [*cmd, "get", resource, "--ignore-not-found", "-o", "name"]
    ):
        print(f"Retaining {resource}")
        return
    subprocess.run(
        [*cmd, "create", "-f", "-"], input=json.dumps(manifest), text=True, check=True
    )


def main() -> None:
    # Reuse the HW11 storage specification and its non-overwriting seed Job.
    hw11 = Path("k8s/hw11")
    resources = yaml.safe_load_all((hw11 / "config.yaml").read_text(encoding="utf-8"))
    claim = next(r for r in resources if r["kind"] == "PersistentVolumeClaim")
    job = yaml.safe_load((hw11 / "seed-model.yaml").read_text(encoding="utf-8"))
    image = yaml.safe_load(
        Path("helm/des-api/values.yaml").read_text(encoding="utf-8")
    )["image"]
    job["spec"]["template"]["spec"]["containers"][0]["image"] = (
        f"{image['repository']}:{image['tag']}"
    )
    create_if_missing(
        {
            "apiVersion": "v1",
            "kind": "Secret",
            "metadata": {"name": "density-api-key"},
            "stringData": {"api-key": secrets.token_urlsafe(32)},
        }
    )
    create_if_missing(claim)
    create_if_missing(job)
    subprocess.run(
        [
            *KUBE,
            "-n",
            NAMESPACE,
            "wait",
            "job/seed-model",
            "--for=condition=complete",
            "--timeout=180s",
        ],
        check=True,
    )


if __name__ == "__main__":
    main()

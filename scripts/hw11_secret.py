"""Create a local lab API key without writing it to disk or printing it."""

import json
import secrets
import subprocess


def main() -> None:
    cmd = ["kubectl", "--context", "kind-mlops-hw10", "-n", "hw11"]
    existing = subprocess.check_output(
        [*cmd, "get", "secret", "density-api-key", "--ignore-not-found", "-o", "name"]
    )
    if existing.strip():
        print("Existing Secret retained")
        return
    manifest = {
        "apiVersion": "v1",
        "kind": "Secret",
        "metadata": {"name": "density-api-key", "namespace": "hw11"},
        "type": "Opaque",
        "stringData": {"api-key": secrets.token_urlsafe(32)},
    }
    subprocess.run(
        [*cmd, "create", "-f", "-"], input=json.dumps(manifest), text=True, check=True
    )


if __name__ == "__main__":
    main()

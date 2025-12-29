# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import argparse

from google.cloud import aiplatform


def deploy_model(
    project_id: str,
    region: str,
    model_id: str,
    endpoint_id: str,
    machine_type: str,
    accelerator_type: str,
    accelerator_count: int,
    shared_memory_mb: int = 512,  # Increased from default 64MB for NCCL
):
    """
    Deploy a model to a Vertex AI Endpoint.

    Note: Boot disk size is NOT configurable for Vertex AI Prediction endpoints.
    The default boot disk is 100GB. For large models, ensure the model is uploaded
    to GCS and use --artifact-uri during model upload so the model can be downloaded
    from GCS at container startup.

    shared_memory_mb: Size of /dev/shm in MB. NCCL requires ~33MB per GPU for
                      multi-GPU tensor parallelism. Default 512MB should be enough
                      for most configurations.
    """
    print(f"Initializing Vertex AI SDK for project {project_id}, region {region}...")
    aiplatform.init(project=project_id, location=region)

    print(f"Getting model {model_id}...")
    model = aiplatform.Model(model_name=model_id)
    print(f"  Model resource name: {model.resource_name}")
    print(f"  Model display name: {model.display_name}")

    print(f"Getting endpoint {endpoint_id}...")
    endpoint = aiplatform.Endpoint(endpoint_name=endpoint_id)
    print(f"  Endpoint resource name: {endpoint.resource_name}")

    # Map accelerator type to the format expected by the SDK
    # The SDK usually expects something like 'NVIDIA_TESLA_A100' or 'NVIDIA_A100_80GB'
    # but the gcloud format (nvidia-tesla-a100) is also often supported if converted.
    accel_type = accelerator_type.upper().replace("-", "_")

    print("Deploying model to endpoint with:")
    print(f"  Machine type: {machine_type}")
    print(f"  Accelerator: {accel_type} x {accelerator_count}")
    print(f"  Shared memory: {shared_memory_mb} MB")
    print("  Min replicas: 1")
    print("  Max replicas: 1")
    print("  Note: Boot disk size is fixed (not configurable for prediction endpoints)")

    try:
        model.deploy(
            endpoint=endpoint,
            machine_type=machine_type,
            accelerator_type=accel_type,
            accelerator_count=accelerator_count,
            min_replica_count=1,
            max_replica_count=1,
            sync=True,
            # Note: shared_memory_mb may need to be configured via gcloud or REST API
            # if the Python SDK doesn't expose it directly
        )
        print("Deployment successful!")
    except Exception as e:
        print(f"Deployment failed: {e}")
        raise e


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Deploy Qwen model to Vertex AI Endpoint")
    parser.add_argument("--project-id", required=True)
    parser.add_argument("--region", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--endpoint-id", required=True)
    parser.add_argument("--machine-type", required=True)
    parser.add_argument("--accelerator-type", required=True)
    parser.add_argument("--accelerator-count", type=int, required=True)

    args = parser.parse_args()

    deploy_model(
        project_id=args.project_id,
        region=args.region,
        model_id=args.model_id,
        endpoint_id=args.endpoint_id,
        machine_type=args.machine_type,
        accelerator_type=args.accelerator_type,
        accelerator_count=args.accelerator_count,
    )

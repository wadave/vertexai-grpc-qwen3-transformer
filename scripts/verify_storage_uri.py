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


import os
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from src.config import Config  # noqa: E402


def test_gs_uri_conversion():
    # Simulate Vertex AI environment
    os.environ["AIP_STORAGE_URI"] = "gs://my-bucket/my-model"

    # Reload config (or create new)
    config = Config()
    # Manually re-init model config to pick up env var if needed,
    # but Config() should call from_env() which reads os.environ

    # Check if get_model_path returns /gcs/my-bucket/my-model
    model_path = config.model.get_model_path()

    print(f"AIP_STORAGE_URI: {os.environ['AIP_STORAGE_URI']}")
    print(f"Resolved Model Path: {model_path}")

    expected = "/gcs/my-bucket/my-model"
    if model_path == expected:
        print("✅ SUCCESS: URI correctly converted to GCS Fuse path.")
        return True
    else:
        print(f"❌ FAILURE: Expected {expected}, got {model_path}")
        return False


if __name__ == "__main__":
    success = test_gs_uri_conversion()
    if not success:
        sys.exit(1)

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

"""Shared protobuf definitions for Vertex AI PredictionService."""

from .prediction_service_pb2 import (
    RawPredictRequest,
    RawPredictResponse,
    StreamDirectRawPredictRequest,
    StreamDirectRawPredictResponse,
)
from .prediction_service_pb2_grpc import (
    PredictionServiceServicer,
    PredictionServiceStub,
    add_PredictionServiceServicer_to_server,
)

__all__ = [
    "StreamDirectRawPredictRequest",
    "StreamDirectRawPredictResponse",
    "RawPredictRequest",
    "RawPredictResponse",
    "PredictionServiceStub",
    "PredictionServiceServicer",
    "add_PredictionServiceServicer_to_server",
]

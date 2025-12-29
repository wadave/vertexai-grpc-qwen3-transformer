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
import subprocess
import sys
import threading
import time


def run_server():
    # Set MOCK_INFERENCE=1 and verify server starts
    env = os.environ.copy()
    env["MOCK_INFERENCE"] = "1"
    env["AIP_GRPC_PORT"] = "9001"
    env["AIP_HTTP_PORT"] = "8081"

    print("Starting server in MOCK mode...")
    # Run server module
    # We assume we are in project root
    cmd = [sys.executable, "-m", "src.server.grpc_server"]

    proc = subprocess.Popen(
        cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
    )
    return proc


def run_client():
    # Run chat completions client in non-interactive mode
    print("Starting client...")
    # Wait a bit for server
    time.sleep(3)

    cmd = [
        sys.executable,
        "chat_completions_grpc.py",
        "--local",
        "--host",
        "localhost",
        "--port",
        "9001",
        "--prompt",
        "Hello Qwen",
        "--max-tokens",
        "50",
    ]

    proc = subprocess.run(cmd, capture_output=True, text=True)
    return proc


def main():
    server_proc = run_server()

    try:
        # Read server output in non-blocking way or thread
        def print_output(proc, prefix):
            for line in proc.stdout:
                print(f"[{prefix}] {line.strip()}")

        t = threading.Thread(target=print_output, args=(server_proc, "SERVER"), daemon=True)
        t.start()

        client_res = run_client()
        print("\nCLIENT STDOUT:", client_res.stdout)
        print("\nCLIENT STDERR:", client_res.stderr)

        if "Qwen:" in client_res.stdout or "Response:" in client_res.stdout:
            print("\nSUCCESS: Client received response.")
        else:
            print("\nFAILURE: Client did not receive expected response.")

    finally:
        print("Terminating server...")
        server_proc.terminate()
        server_proc.wait()


if __name__ == "__main__":
    main()

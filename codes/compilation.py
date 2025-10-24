"""Compile the quantized HAR into an HEF for deployment and save a compiled HAR snapshot."""

import os

from hailo_sdk_client import ClientRunner

# Update these location and naming parameters before running.
quantized_model_har_path = "/path/to/yolov8s_efb_quantized_model.har"
model_name = 'yolov8s_best'

assert os.path.isfile(quantized_model_har_path), 'Update quantized_model_har_path with a valid HAR file'

runner = ClientRunner(har=quantized_model_har_path)


hef = runner.compile()

file_name = f"{model_name}.hef"
with open(file_name, "wb") as f:
    f.write(hef)


har_path = f"{model_name}_compiled_model.har"
runner.save_har(har_path)

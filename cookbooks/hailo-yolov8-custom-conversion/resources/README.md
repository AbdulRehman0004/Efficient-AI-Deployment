## NMS Configuration Examples

- `yolov8s_original_nms_config.json` reflects the default decoder layer names exported from an unmodified YOLOv8s model.
- `yolov8s_modified_nms_config.json` shows how to update decoder identifiers after changing the model architecture or renaming layers.
- Confirm the final `reg_layer` and `cls_layer` names against the parsed HAR or ONNX graph before calibration. The generated model script in `scripts/calibrate.py` references this JSON directly.

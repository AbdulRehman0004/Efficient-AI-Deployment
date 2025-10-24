## NMS Configuration Examples
- `yolov8s_original_nms_config.json` reflects the default decoder layer names exported from an unmodified YOLOv8s model. Use it as the baseline when the ONNX graph matches the Ultralytics naming.
- `yolov8s_modified_nms_config.json` shows how to update decoder identifiers after changing the model architecture or renaming layers. Treat it as a template for keeping the configuration in sync with your custom graph.
- When you adapt the model, open the parsed HAR or ONNX graph to confirm the regression and classification layer names and update the JSON accordingly. The calibration script references this file while attaching `nms_postprocess` in the model script.

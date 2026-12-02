# Efficient AI Deployment

Guides and scripts for getting trained models to run on edge accelerators. Each cookbook covers one model and hardware combination, with the scripts and configuration files needed to repeat it.

## Cookbooks

| Cookbook | Target | What it covers |
|---|---|---|
| [Custom YOLOv8 to Hailo-8](cookbooks/hailo-yolov8-custom-conversion) | Hailo-8, Hailo Dataflow Compiler | Converting a custom Ultralytics YOLOv8 model to a `.hef` when the stock Hailo Model Zoo settings do not apply |

## Custom YOLOv8 to Hailo-8

Ultralytics YOLOv8 runs box decoding and NMS after the detection head. The Hailo Model Zoo knows which nodes to expose for its standard models, but once the architecture or layer names change, those defaults stop matching. The cookbook handles the three compiler stages explicitly:

| Stage | Script | Output |
|---|---|---|
| Parse the ONNX model with explicit detection-head end nodes | [`parse.py`](cookbooks/hailo-yolov8-custom-conversion/scripts/parse.py) | `.har` |
| Calibrate on representative images and attach NMS post-processing | [`calibrate.py`](cookbooks/hailo-yolov8-custom-conversion/scripts/calibrate.py) | quantized `.har` |
| Compile for the device | [`compile.py`](cookbooks/hailo-yolov8-custom-conversion/scripts/compile.py) | `.hef` |

Start with the [tutorial](cookbooks/hailo-yolov8-custom-conversion/tutorial.md). It explains the problem, the workflow, which operators the compiler supports and what to check before deployment. Sample NMS configuration files are in [`resources/`](cookbooks/hailo-yolov8-custom-conversion/resources).

The notes were written against Hailo Dataflow Compiler v3.32.0. Operator support changes between releases, so check the Hailo user guide for the version you deploy with.

## Layout

```
cookbooks/
└── hailo-yolov8-custom-conversion/
    ├── tutorial.md    problem, workflow and deployment notes
    ├── scripts/       parse.py, calibrate.py, compile.py
    └── resources/     sample NMS configuration files
```

## License

[MIT](LICENSE)

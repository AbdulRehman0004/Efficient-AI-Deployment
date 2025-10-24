"""Parse a YOLOv8s ONNX export into a Hailo HAR with explicit detection head outputs."""

# from hailo_sdk_client import ClientRunner

# onnx_model_name = 'yolov8s'
# onnx_path = '/home/abdul/project/Github/Integrating_models/Hailo_8_conversion_AR/shared_with_docker/onnx_weights/yolov8s.onnx'


# runner = ClientRunner(hw_arch='hailo8')
# # For Mini PCIe modules or Hailo-8R devices, use hw_arch='hailo8r'
# hn, npz = runner.translate_onnx_model(onnx_path, onnx_model_name, 
#                                       start_node_names=['images'], 
#                                     #   end_node_names=['/model/model.22/Concat_5'],
#                                       end_node_names=['/model/model.22/cv2.0/cv2.0.2/Conv', '/model/model.22/cv3.0/cv3.0.2/Conv', '/model/model.22/cv2.1/cv2.1.2/Conv',
#                                                       '/model/model.22/cv3.1/cv3.1.2/Conv', '/model/model.22/cv2.2/cv2.2.2/Conv', '/model/model.22/cv3.2/cv3.2.2/Conv'],                                         
#                                       net_input_shapes={'images':[1, 3, 640, 640]})



import os
from hailo_sdk_client import ClientRunner

# Configuration
# Update these to match your ONNX export and desired output location.
onnx_model_name = 'yolov8s_efb'
onnx_path = '/path/to/yolov8s_efb.onnx'
output_dir = '/path/to/hailo_conversion_outputs'

assert os.path.isfile(onnx_path), 'Update onnx_path with a valid ONNX file'

print("🚀 Starting YOLO parsing...")
print(f"📂 ONNX model: {onnx_path}")

# Create output directory if it doesn't exist
os.makedirs(output_dir, exist_ok=True)

# Initialize runner
runner = ClientRunner(hw_arch='hailo8')

# Parse ONNX model
print("🔄 Translating ONNX model...")
hn, npz = runner.translate_onnx_model(
    onnx_path, 
    onnx_model_name, 
    start_node_names=['images'], 
    end_node_names=[
        '/model.22/cv2.0/cv2.0.2/Conv', 
        '/model.22/cv3.0/cv3.0.2/Conv', 
        '/model.22/cv2.1/cv2.1.2/Conv',
        '/model.22/cv3.1/cv3.1.2/Conv', 
        '/model.22/cv2.2/cv2.2.2/Conv', 
        '/model.22/cv3.2/cv3.2.2/Conv'
    ],                                         
    net_input_shapes={'images': [1, 3, 640, 640]}
)

# Save HAR file
output_har_path = os.path.join(output_dir, 'yolov8s_efb_parsed_v1.har')
print(f"💾 Saving HAR file to: {output_har_path}")
runner.save_har(output_har_path)

# Print summary
print("\n✅ PARSING COMPLETED SUCCESSFULLY!")



#run the following command to see the SVG
#hailo visualizer {output_har_path} 

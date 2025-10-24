"""Calibrate a parsed YOLOv8s HAR by generating a calibration set and running Hailo optimization."""

import os
from hailo_sdk_client import ClientRunner
import numpy as np
from PIL import Image
import tensorflow as tf

from tensorflow.python.eager.context import eager_mode

CALIBRATION_IMAGES_DIR = '/path/to/calibration_dataset/images'
PARSED_HAR_PATH = '/path/to/yolov8s_efb_parsed_v1.har'
NMS_CONFIG_PATH = '/path/to/yolov8s_nms_config.json'

assert os.path.isdir(CALIBRATION_IMAGES_DIR), 'Update CALIBRATION_IMAGES_DIR with a valid directory'
assert os.path.isfile(PARSED_HAR_PATH), 'Update PARSED_HAR_PATH with a valid HAR file'
assert os.path.isfile(NMS_CONFIG_PATH), 'Update NMS_CONFIG_PATH with a valid NMS config JSON'


def preproc(image, output_height=640, output_width=640, resize_side=256):
    ''' imagenet-standard: aspect-preserving resize to 256px smaller-side, then central-crop to 224px'''
    with eager_mode():
        h, w = image.shape[0], image.shape[1]
        scale = tf.cond(tf.less(h, w), lambda: resize_side / h, lambda: resize_side / w)
        resized_image = tf.compat.v1.image.resize_bilinear(tf.expand_dims(image, 0), [int(h*scale), int(w*scale)])
        cropped_image = tf.compat.v1.image.resize_with_crop_or_pad(resized_image, output_height, output_width)

        return tf.squeeze(cropped_image)

# Update CALIBRATION_IMAGES_DIR to point at your calibration image directory.
images_list = [
    img_name for img_name in os.listdir(CALIBRATION_IMAGES_DIR)
    if os.path.splitext(img_name)[1].lower() in ('.jpg', '.jpeg', '.png')
]

calib_dataset = np.zeros((len(images_list), 640, 640, 3), dtype=np.float32)
for idx, img_name in enumerate(sorted(images_list)):
    img = np.array(Image.open(os.path.join(CALIBRATION_IMAGES_DIR, img_name)))
    img_preproc = preproc(img)
    calib_dataset[idx,:,:,:] = img_preproc.numpy().astype(np.uint8)

np.save('calib_set.npy', calib_dataset)


model_name = 'yolov8s_efb'  
# hailo_model_har_name = 'hailo_conversion_codes/{}_parsed_best.har'.format(model_name)
# Update PARSED_HAR_PATH to the parsed HAR generated in the parsing stage.
hailo_model_har_name = PARSED_HAR_PATH
assert os.path.isfile(hailo_model_har_name), 'Please provide valid path for HAR file'
runner = ClientRunner(hw_arch='hailo8', har=hailo_model_har_name)

# Add model script with NMS layer at the network's output.
# Point to the NMS config that matches your decoder naming.
alls_lines = [
    'normalization1 = normalization([0.0, 0.0, 0.0], [255.0, 255.0, 255.0])\n',
    # 'resize_input1= resize(resize_shapes=[640,640])\n',
    f'nms_postprocess("{NMS_CONFIG_PATH}", meta_arch=yolov8, engine=cpu)\n',
]
#

# Save the commands in an .alls file, this is the Model Script
open('simple_script.alls','w').writelines(alls_lines)

# Load the model script to ClientRunner so it will be considered on optimization
runner.load_model_script('simple_script.alls')

# Call Optimize to perform the optimization process
runner.optimize(calib_dataset)

# Save the result state to a Quantized HAR file
quantized_model_har_path = '{}_quantized_model.har'.format(model_name)
runner.save_har(quantized_model_har_path)

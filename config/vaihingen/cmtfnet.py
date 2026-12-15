from config.comparison import build_config, cmtfnet_training
from geoseg.models.CMTFNet import CMTFNet


max_epoch = 45
crop_size = 768

weights_name = f"cmtfnet-r50-v2-{crop_size}crop-e{max_epoch}"
weights_path = f"model_weights/vaihingen/{weights_name}"
test_weights_name = weights_name
log_name = f"vaihingen/{weights_name}"

globals().update(build_config(
    "vaihingen", CMTFNet, cmtfnet_training,
    max_epoch=max_epoch, crop_size=crop_size,
))

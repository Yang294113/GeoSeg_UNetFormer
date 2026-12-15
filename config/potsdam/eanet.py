from config.comparison import build_config, eanet_training
from geoseg.models.EaNet import EaNet


max_epoch = 45
crop_size = 768

weights_name = f"eanet-r101-v2-{crop_size}crop-e{max_epoch}"
weights_path = f"model_weights/potsdam/{weights_name}"
test_weights_name = weights_name
log_name = f"potsdam/{weights_name}"

globals().update(build_config(
    "potsdam", EaNet, eanet_training,
    max_epoch=max_epoch, crop_size=crop_size,
))

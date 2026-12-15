from config.comparison import build_config, rs3mamba_training
from geoseg.models.RS3Mamba import RS3Mamba


max_epoch = 45
crop_size = 768

weights_name = f"rs3mamba-r18-v2-{crop_size}crop-e{max_epoch}"
weights_path = f"model_weights/vaihingen/{weights_name}"
test_weights_name = weights_name
log_name = f"vaihingen/{weights_name}"

globals().update(build_config(
    "vaihingen", RS3Mamba, rs3mamba_training,
    max_epoch=max_epoch, crop_size=crop_size,
))

from curated import Curated

TEMPLATE = Curated(
    name="sdxl-t2i",
    kind="image",
    task="text2image",
    label="balanced",
    models=(("checkpoints/SDXL", "sd_xl_base_1.0.safetensors"),),
    rating_16gb="ok",
    rating_8gb="ok",
)

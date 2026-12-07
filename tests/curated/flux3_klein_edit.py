from curated import Curated

TEMPLATE = Curated(
    name="flux3-klein-edit",
    kind="image_edit",
    task="image2image",
    label="balanced",
    models=(
        ("diffusion_models/Flux 3", "flux3-image-klein-int8-convrot.safetensors"),
        ("text_encoders", "qwen3vl_4b_int8_convrot.safetensors"),
        ("vae", "flux2-vae.safetensors"),
    ),
    rating_16gb="ok",
    rating_8gb="ok",
)

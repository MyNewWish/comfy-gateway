from curated import Curated

TEMPLATE = Curated(
    name="krea2-t2i",
    kind="image",
    task="text2image",
    label="balanced",
    models=(
        ("diffusion_models/Krea 2", "krea2_turbo_int8_convrot.safetensors"),
        ("text_encoders", "qwen3vl_4b_int8_convrot.safetensors"),
        ("vae", "qwen_image_vae.safetensors"),
    ),
    rating_16gb="ok",
    rating_8gb="tight",
)

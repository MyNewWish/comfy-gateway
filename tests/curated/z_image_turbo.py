from curated import Curated

TEMPLATE = Curated(
    name="z-image-turbo",
    kind="image",
    task="text2image",
    label="balanced",
    models=(
        ("diffusion_models", "z_image_turbo_int8_convrot.safetensors"),
        ("text_encoders", "qwen_3_4b_fp8_mixed.safetensors"),
        ("vae", "ae.safetensors"),
    ),
    rating_16gb="ok",
    rating_8gb="ok",
)

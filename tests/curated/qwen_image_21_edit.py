from curated import Curated

TEMPLATE = Curated(
    name="qwen-image-21-edit",
    kind="image_edit",
    task="image2image",
    label="balanced",
    models=(
        ("diffusion_models/Qwen", "qwen_image_2.1_int8_convrot.safetensors"),
        ("text_encoders", "qwen3vl_8b_int8_convrot.safetensors"),
        ("vae", "qwen_image_2.1_vae_bf16.safetensors"),
    ),
    rating_16gb="ok",
    rating_8gb="tight",
)

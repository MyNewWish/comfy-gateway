from curated import Curated

TEMPLATE = Curated(
    name="moss-t2i",
    kind="image",
    task="text2image",
    label="balanced",
    models=(
        ("diffusion_models/moss", "moss_image_sft_int8_convrot.safetensors"),
        ("text_encoders", "qwen3.5_9b_w4a8_gptq.safetensors"),
        ("vae", "flux2-vae_small.safetensors"),
    ),
    rating_16gb="ok",
    rating_8gb="ok",
)

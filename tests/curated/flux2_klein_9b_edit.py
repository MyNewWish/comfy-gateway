from curated import Curated

TEMPLATE = Curated(
    name="flux2-klein-9b-edit",
    kind="image_edit",
    task="image2image",
    label="fast",
    models=(
        ("diffusion_models/Flux 2", "flux-2-klein-9b-fp8.safetensors"),
        ("text_encoders", "qwen_3_8b_fp8mixed.safetensors"),
        ("vae", "flux2-vae.safetensors"),
    ),
    rating_16gb="ok",
    rating_8gb="tight",
)

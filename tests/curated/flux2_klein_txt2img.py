from curated import Curated

TEMPLATE = Curated(
    name="flux2-klein-txt2img",
    kind="image",
    task="text2image",
    label="fast",
    models=(
        ("diffusion_models", "flux-2-klein-4b.safetensors"),
        ("text_encoders", "qwen_3_4b.safetensors"),
        ("vae", "flux2-vae.safetensors"),
    ),
    rating_16gb="ok",
    rating_8gb="tight",
)

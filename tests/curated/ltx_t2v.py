from curated import Curated

TEMPLATE = Curated(
    name="ltx-t2v",
    kind="video",
    task="text2video",
    label="fast",
    models=(
        ("diffusion_models", "ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors"),
        ("text_encoders", "gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors"),
        ("vae", "ltx-2.5-video-vae-bf16.safetensors"),
        ("vae", "ltx-2.5-audio-vae-bf16.safetensors"),
    ),
    rating_16gb="tight",
    rating_8gb="insufficient",
)

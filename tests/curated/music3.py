from curated import Curated

TEMPLATE = Curated(
    name="music3",
    kind="audio",
    task="text2audio",
    label="best_quality",
    models=(
        ("diffusion_models", "minimax_music3_dit_fp16.safetensors"),
        ("text_encoders", "minimax_music3_text_encoder_pruned_int8_convrot.safetensors"),
        ("vae", "minimax_music3_dav.safetensors"),
    ),
    rating_16gb="ok",
    rating_8gb="tight",
)

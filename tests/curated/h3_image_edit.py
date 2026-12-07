from curated import Curated

TEMPLATE = Curated(
    name="h3-image-edit",
    kind="image_edit",
    task="image2image",
    label="best_quality",
    models=(
        ("diffusion_models", "minimax_h3_image_pruned_int8_convrot.safetensors"),
        ("text_encoders", "qwen3vl_32b_minimax_h3_int4_convrot.safetensors"),
        ("vae", "minimax_h3_image_vae_fp16.safetensors"),
    ),
    rating_16gb="tight",
    rating_8gb="insufficient",
)

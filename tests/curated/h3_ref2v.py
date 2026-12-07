from curated import Curated

TEMPLATE = Curated(
    name="h3-ref2v",
    kind="video",
    task="image2video",
    label="best_quality",
    models=(
        ("diffusion_models/Minimax H3", "minimax_h3_ref2va_pruned_int8_convrot.safetensors"),
        ("loras/MiniMax H3/Turbo", "minimax_h3_DMAD_4step_full_lora_avg_rank_39_bf16.safetensors"),
        ("text_encoders", "qwen3vl_32b_minimax_h3_int4_convrot.safetensors"),
        ("vae", "minimax_h3_video_vae_int8_convrot.safetensors"),
        ("vae", "minimax_h3_audio_vae_fp32.safetensors"),
    ),
    rating_16gb="tight",
    rating_8gb="insufficient",
)

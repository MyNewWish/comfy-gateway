from curated import Curated

TEMPLATE = Curated(
    name="wan21-i2v-14b",
    kind="video",
    task="image2video",
    label="balanced",
    models=(
        ("diffusion_models", "wan2.1_i2v_480p_14B_fp8_scaled.safetensors"),
        ("loras", "lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors"),
        ("text_encoders", "umt5_xxl_fp8_e4m3fn_scaled.safetensors"),
        ("vae", "wan_2.1_vae.safetensors"),
        ("clip_vision", "clip_vision_h.safetensors"),
    ),
    rating_16gb="tight",
    rating_8gb="insufficient",
)

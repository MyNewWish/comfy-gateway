from curated import Curated

TEMPLATE = Curated(
    name="qwen-image-edit",
    kind="image_edit",
    task="image2image",
    label="fast",
    models=(
        ("diffusion_models", "qwen_image_edit_2509_fp8_e4m3fn.safetensors"),
        ("loras", "Qwen-Image-Edit-2509-Lightning-4steps-V1.0-bf16.safetensors"),
        ("text_encoders", "qwen_2.5_vl_7b_fp8_scaled.safetensors"),
        ("vae", "qwen_image_vae.safetensors"),
    ),
    rating_16gb="tight",
    rating_8gb="insufficient",
)

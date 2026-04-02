import torch
import numpy as np
import os
import folder_paths
from PIL import Image
import openvino_genai
import openvino as ov
from huggingface_hub import snapshot_download

# 模型缓存
MODEL_CACHE = {}

def resolve_model_path(model_input):
    """
    将用户输入的模型标识转换为本地绝对路径。
    支持：
    - 本地绝对路径
    - 本地相对路径（相对于 ComfyUI 根目录）
    - HuggingFace repo ID（自动下载到 models/openvino/）
    """
    if os.path.isabs(model_input) and os.path.exists(model_input):
        return model_input

    models_dir = folder_paths.models_dir
    candidates = [
        os.path.join(models_dir, model_input),
        os.path.join(models_dir, "openvino", model_input),
        os.path.join(models_dir, "openvino", model_input.split("/")[-1]),
    ]
    for cand in candidates:
        if os.path.exists(cand):
            return cand

    repo_id = model_input
    local_dir = os.path.join(models_dir, "openvino", repo_id.split("/")[-1])
    if not os.path.exists(local_dir):
        print(f"正在下载模型 {repo_id} 到 {local_dir} ...")
        snapshot_download(repo_id=repo_id, local_dir=local_dir, local_dir_use_symlinks=False)
    return local_dir

def load_vlm_model(model_path, device="CPU"):
    """加载 OpenVINO VL 模型，带缓存"""
    key = (model_path, device)
    if key not in MODEL_CACHE:
        try:
            MODEL_CACHE[key] = openvino_genai.VLMPipeline(model_path, device)
        except Exception as e:
            raise RuntimeError(f"模型加载失败: {e}\n请检查路径 {model_path} 是否包含 openvino_language_model.xml 等文件")
    return MODEL_CACHE[key]

# =========================================================
# 节点：Qwen2.5-VL Inference (图像+提示词→文本)
# =========================================================
class Qwen2_5_VL_Inference:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "prompt": ("STRING", {"multiline": True, "default": "Can you describe the image?"}),
                "max_new_tokens": ("INT", {"default": 500, "min": 1, "max": 512}),
                "model_path": ("STRING", {"default": "helenai/Qwen2.5-VL-7B-Instruct-ov-int4"}),
                "device": (["CPU", "GPU"], {"default": "CPU"}),
            }
        }
    
    RETURN_TYPES = ("STRING",)
    FUNCTION = "generate"
    CATEGORY = "Qwen2.5-VL"
    
    def generate(self, image, prompt, max_new_tokens, model_path, device):
        local_path = resolve_model_path(model_path)
        
        if image.dim() == 4:
            image = image[0]
        img_np = (image.cpu().numpy() * 255).astype(np.uint8)
        pil_img = Image.fromarray(img_np)
        pil_img.thumbnail((512, 512))
        
        img_data = np.array(pil_img).reshape(1, pil_img.height, pil_img.width, 3).astype(np.uint8)
        ov_image = ov.Tensor(img_data)
        
        pipe = load_vlm_model(local_path, device)
        result = pipe.generate(prompt, image=ov_image, max_new_tokens=max_new_tokens)
        return (result.texts[0],)

# =========================================================
# 节点：Qwen2.5-VL Image to Textpose (外观+姿势描述)
# =========================================================
class Qwen2_5_VL_ImageToTextpose:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image1": ("IMAGE",),
                "max_new_tokens": ("INT", {"default": 2048, "min": 1, "max": 2048}),
                "max_description_length": ("INT", {"default": 1002, "min": 50, "max": 2048, "step": 8}),
                "model_path": ("STRING", {"default": "helenai/Qwen2.5-VL-7B-Instruct-ov-int4"}),
                "device": (["CPU", "GPU"], {"default": "CPU"}),
                "style": ([
                    "Standing", "sitting", "walking", "t_pose", "running", "squatting", "None",
                ], {"default": "None"}),
            },
            "optional": {"image2": ("IMAGE",)},
        }
    
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("raw_description", "cleaned_description")
    FUNCTION = "describe"
    CATEGORY = "Qwen2.5-VL"
    
    def describe(self, image1, max_new_tokens, max_description_length, model_path, device, style, image2=None):
        try:
            local_path = resolve_model_path(model_path)
            pipe = load_vlm_model(local_path, device)

            def prepare_image(img_tensor, target_size=(512, 512)):
                if img_tensor.dim() == 4:
                    img_tensor = img_tensor[0]
                img_np = (img_tensor.cpu().numpy() * 255).astype(np.uint8)
                pil_img = Image.fromarray(img_np)
                pil_img = pil_img.resize(target_size, Image.LANCZOS)
                return np.array(pil_img).reshape(1, target_size[1], target_size[0], 3)

            target_w, target_h = 512, 512
            img1_np = prepare_image(image1, (target_w, target_h))

            style_map = {
                "standing": ("POSE SPEC: 1. HEAD: Centered, facing forward, 0-degree tilt. 2. TORSO: Strictly vertical 6:00 axis, shoulders squared. 3. ARMS: Describe each arm separately; mention elbows and wrists relative to torso. 4. LEGS: Hip-width or closed stance, knees locked, feet pointing forward."),
                "sitting": ("POSE SPEC: 1. TORSO: Vertical or slightly leaning back. 2. HIPS: Bent 90-degrees. 3. LEGS: Describe leg crossing or open angle; specify knee flexion (e.g., 90-degree bend) and feet placement. 4. ARMS: Mention if hands are on lap, armrests, or raised, specifying elbow angles."),
                "walking": ("POSE SPEC: 1. TORSO: Leaning forward 5-10 degrees. 2. LEGS: One leg extended forward, the other backward; specify stride angle at the hip (e.g., 45 degrees). 3. KNEES: Front knee slightly bent, rear knee extended. 4. ARMS: Opposite arm-leg movement; specify swing angles at shoulders and elbows."),
                "t_pose": ("POSE SPEC: 1. ARMS: Both arms extended perfectly horizontal at 3:00 and 9:00, 90-degrees to the torso. 2. TORSO: Vertical. 3. LEGS: Straight, feet parallel. 4. PALMS: Facing down or forward."),
                "running": ("POSE SPEC: 1. TORSO: Leaning forward at 20 degrees. 2. ARMS: Both elbows bent at sharp 90-degree angles, swinging high. 3. LEGS: One knee lifted high (90-degree hip bend), the other leg extended backward with a 150-degree knee flex."),
                "squatting": ("POSE SPEC: 1. HIPS: Dropped low, knees bent at sharp acute angles (<45 degrees). 2. TORSO: Leaning forward for balance. 3. FEET: Flat on ground. 4. ARMS: Positioned between knees or touching the ground."),
                "none": ""
            }
            style_lower = style.lower()
            style_keywords = style_map.get(style_lower, "")
            pose_source = "Image 2" if image2 is not None else "Image 1"

            if image2 is not None:
                img2_np = prepare_image(image2, (target_w, target_h))
                batch_np = np.concatenate([img1_np, img2_np], axis=0)
                ov_images = ov.Tensor(batch_np)
                prompt = (
                    "Your task is to describe the subject in a single, dense, professional paragraph. "
                    "1. EXHAUSTIVE APPEARANCE (From Image 1): Scan from head to toe. Describe hair texture, "
                    "precise facial expression, and CLOTHING MATERIALS in extreme detail (e.g., intricate lace, "
                    "glossy leather, sheer fabric, silk sheen). Mention all accessories and fit. "
                    f"2. PRECISION POSE (From {pose_source}): {style_keywords} "
                    "Describe the pose with extreme geometric precision. You MUST identify and describe the "
                    "exact angles of EVERY limb: Left/Right Arms (shoulders, elbows, wrists) and "
                    "Left/Right Legs (hips, knees, ankles). Use clock-face positions (e.g., 4:30) "
                    "and degree angles (e.g., 90-degree bend) to define the skeleton. "
                    "Combine appearance and action into ONE seamless paragraph. No bullet points. "
                    "Ensure the description is so detailed that the pose and outfit can be reconstructed perfectly."
                )
            else:
                ov_images = ov.Tensor(img1_np)
                prompt = (
                    "Your task is to describe the subject in a single, dense, professional paragraph. "
                    "1. EXHAUSTIVE APPEARANCE (From Image 1): Scan from head to toe. Describe hair texture, "
                    "precise facial expression, and CLOTHING MATERIALS in extreme detail (e.g., intricate lace, "
                    "glossy leather, sheer fabric, silk sheen). Mention all accessories and fit. "
                    f"2. PRECISION POSE (From {pose_source}): {style_keywords} "
                    "Describe the pose with extreme geometric precision. You MUST identify and describe the "
                    "exact angles of EVERY limb: Left/Right Arms (shoulders, elbows, wrists) and "
                    "Left/Right Legs (hips, knees, ankles). Use clock-face positions (e.g., 4:30) "
                    "and degree angles (e.g., 90-degree bend) to define the skeleton. "
                    "Combine appearance and action into ONE seamless paragraph. No bullet points. "
                    "Ensure the description is so detailed that the pose and outfit can be reconstructed perfectly."
                )

            result = pipe.generate(prompt, image=ov_images, max_new_tokens=max_new_tokens)
            raw_text = result.texts[0]

            # 清洗函数
            def clean_description(text, max_len):
                import re
                sentences = re.split(r'(?<=[.!?])\s+', text)
                cleaned_sentences = []
                for sent in sentences:
                    if re.search(r'second image', sent, re.IGNORECASE):
                        continue
                    sent = re.sub(r'The subject in the first image\b', 'The subject', sent, flags=re.IGNORECASE)
                    sent = re.sub(r'The first image (shows|depicts|captures|presents)\b', 'The subject', sent, flags=re.IGNORECASE)
                    cleaned_sentences.append(sent)
                cleaned = ' '.join(cleaned_sentences).strip()
                cleaned = ' '.join(cleaned.split())
                if len(cleaned) > max_len:
                    trunc_pos = cleaned.rfind(' ', 0, max_len)
                    if trunc_pos == -1:
                        trunc_pos = max_len
                    cleaned = cleaned[:trunc_pos] + "..."
                return cleaned

            cleaned_text = clean_description(raw_text, max_description_length)
            print(f"[Qwen2.5-VL ImageToTextpose] 原始长度 {len(raw_text)}，清洗后长度 {len(cleaned_text)}")
            return (raw_text, cleaned_text)

        except Exception as e:
            import traceback
            traceback.print_exc()
            error_msg = f"❌ 模型推理失败: {str(e)}"
            return (error_msg, error_msg)

# =========================================================
# 节点：Qwen2.5-VL Image to Text (通用描述)
# =========================================================
class Qwen2_5_VL_ImageToText:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image1": ("IMAGE",),
                "max_new_tokens": ("INT", {"default": 2048, "min": 1, "max": 2048}),
                "max_description_length": ("INT", {"default": 1002, "min": 50, "max": 2048, "step": 8}),
                "model_path": ("STRING", {"default": "helenai/Qwen2.5-VL-7B-Instruct-ov-int4"}),
                "device": (["CPU", "GPU"], {"default": "CPU"}),
                "style": ([
                    "Realistic Photo", "3D Render", "Architectural Drawing", "Oil Painting",
                    "Banana Style", "Comic", "EROI", "None"
                ], {"default": "None"}),
            },
            "optional": {"image2": ("IMAGE",)},
        }
    
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("raw_description", "cleaned_description")
    FUNCTION = "describe"
    CATEGORY = "Qwen2.5-VL"
    
    def describe(self, image1, max_new_tokens, max_description_length, model_path, device, style, image2=None):
        try:
            local_path = resolve_model_path(model_path)
            pipe = load_vlm_model(local_path, device)

            def prepare_image(img_tensor, target_size=(512, 512)):
                if img_tensor.dim() == 4:
                    img_tensor = img_tensor[0]
                img_np = (img_tensor.cpu().numpy() * 255).astype(np.uint8)
                pil_img = Image.fromarray(img_np)
                pil_img = pil_img.resize(target_size, Image.LANCZOS)
                return np.array(pil_img).reshape(1, target_size[1], target_size[0], 3)

            target_w, target_h = 512, 512
            img1_np = prepare_image(image1, (target_w, target_h))

            style_map = {
                "Realistic Photo":       "raw photo, 8k uhd, photorealistic, cinematic lighting",
                "3D Render":             "octane render, unreal engine 5, stylized 3d, soft shadows",
                "Architectural Drawing": "architectural blueprint, technical drawing, clean lines, white background",
                "Oil Painting":          "textured brush strokes, oil on canvas, artistic masterpiece",
                "Banana Style":          "yellow and vibrant pop art style, vibrant yellow, high saturation",
                "Comic":                 "Japanese animated works",
                "EROI":                  "Sexy, lewd, erotic",
                "None":                  ""
            }
            style_keywords = style_map.get(style, "")

            if image2 is not None:
                img2_np = prepare_image(image2, (target_w, target_h))
                batch_np = np.concatenate([img1_np, img2_np], axis=0)
                ov_images = ov.Tensor(batch_np)
                prompt = (
                    f"{style_keywords}\n"
                    "You are given two images. They represent the same subject in different aspects. "
                    "The first image defines the appearance (visual details). The second image is a pose reference. "
                    "Describe the subject in a single, seamless, coherent paragraph. "
                    "First, provide a DEEPLY DETAILED and RICH DESCRIPTION of the appearance, based strictly on the first image. "
                    "First, incorporate the visual details from the first image. "
                    "Then, translate the pose from the second image using a STRICT HEAD-TO-TOE SCANNING sequence. "
                    "You MUST explicitly describe the following without omission: "
                    "1. HEAD & NECK: Tilt or orientation. "
                    "2. TORSO: Lean angle and spinal alignment. "
                    "3. ARMS: Specific angles for shoulders, elbows, and wrists on both sides (e.g., Left arm at 10:00, Right at 3:00). "
                    "4. LEGS: Specific flexion at hips, knees, and ankles for both legs (e.g., L-shape, V-shape). "
                    "Use geometric precision (degree angles, clock-face positions) for every joint. "
                    "Combine appearance and action into one dense, professional paragraph. "
                    "Ensure the description is so precise that the full-body pose can be reconstructed without seeing the image."
                )
            else:
                ov_images = ov.Tensor(img1_np)
                prompt = f"{style_keywords}\nDescribe the appearance of the subject in this image in detail."

            result = pipe.generate(prompt, image=ov_images, max_new_tokens=max_new_tokens)
            raw_text = result.texts[0]

            # 清洗函数
            def clean_description(text, max_len):
                import re
                sentences = re.split(r'(?<=[.!?])\s+', text)
                cleaned_sentences = []
                for sent in sentences:
                    if re.search(r'second image', sent, re.IGNORECASE):
                        continue
                    sent = re.sub(r'The subject in the first image\b', 'The subject', sent, flags=re.IGNORECASE)
                    sent = re.sub(r'The first image (shows|depicts|captures|presents)\b', 'The subject', sent, flags=re.IGNORECASE)
                    cleaned_sentences.append(sent)
                cleaned = ' '.join(cleaned_sentences).strip()
                cleaned = ' '.join(cleaned.split())
                if len(cleaned) > max_len:
                    trunc_pos = cleaned.rfind(' ', 0, max_len)
                    if trunc_pos == -1:
                        trunc_pos = max_len
                    cleaned = cleaned[:trunc_pos] + "..."
                return cleaned

            cleaned_text = clean_description(raw_text, max_description_length)
            print(f"[Qwen2.5-VL] 原始长度 {len(raw_text)}，清洗后长度 {len(cleaned_text)}")
            return (raw_text, cleaned_text)

        except Exception as e:
            import traceback
            traceback.print_exc()
            error_msg = f"❌ 模型推理失败: {str(e)}"
            return (error_msg, error_msg)

# =========================================================
# 节点：Qwen2.5-VL Encode Condition (单图视觉特征 → conditioning)
# =========================================================
class Qwen2_5_VL_EncodeCondition:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "model_path": ("STRING", {"default": "helenai/Qwen2.5-VL-7B-Instruct-ov-int4"}),
                "device": (["CPU", "GPU"], {"default": "CPU"}),
            }
        }
    
    RETURN_TYPES = ("CONDITIONING",)
    FUNCTION = "encode"
    CATEGORY = "Qwen2.5-VL"
    
    def encode(self, image, model_path, device):
        local_path = resolve_model_path(model_path)
        vision_model_path = os.path.join(local_path, "openvino_vision_embeddings_model.xml")
        if not os.path.exists(vision_model_path):
            raise FileNotFoundError(f"未找到视觉嵌入模型: {vision_model_path}")

        core = ov.Core()
        model = core.read_model(vision_model_path)
        compiled = core.compile_model(model, device)

        # 安全获取输入尺寸
        input_shape = model.input(0).get_partial_shape()
        rank = input_shape.rank.get_length()
        target_size = (224, 224)  # 默认尺寸
        if rank >= 4:
            if input_shape[2].is_static and input_shape[3].is_static:
                target_size = (input_shape[3].get_length(), input_shape[2].get_length())
        else:
            print(f"[EncodeCondition] 模型输入形状秩不足 ({rank})，使用默认尺寸 224x224")

        if image.dim() == 4:
            image = image[0]
        img_np = (image.cpu().numpy() * 255).astype(np.uint8)
        pil_img = Image.fromarray(img_np).resize(target_size, Image.LANCZOS)

        img_array = np.array(pil_img).astype(np.float32) / 255.0
        img_tensor = np.transpose(img_array, (2, 0, 1))[None, ...]

        result = compiled([img_tensor])[compiled.output(0)]
        if result.ndim == 4:
            feature = result.mean(axis=(2, 3))
        else:
            feature = result

        cond_tensor = torch.from_numpy(feature).float()
        return ([[cond_tensor, {}]],)

# =========================================================
# 节点：Qwen2.5-VL Clip Encoder (单图视觉特征 → conditioning)
# =========================================================
class Qwen2_5_VL_ClipEncoder:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "model_path": ("STRING", {"default": "helenai/Qwen2.5-VL-7B-Instruct-ov-int4"}),
                "device": (["CPU", "GPU"], {"default": "CPU"}),
            }
        }

    RETURN_TYPES = ("CONDITIONING",)
    FUNCTION = "encode"
    CATEGORY = "Qwen2.5-VL"

    def encode(self, image, model_path, device):
        local_path = resolve_model_path(model_path)
        vision_model_path = os.path.join(local_path, "openvino_vision_embeddings_model.xml")
        if not os.path.exists(vision_model_path):
            raise FileNotFoundError(f"未找到视觉嵌入模型: {vision_model_path}")

        core = ov.Core()
        model = core.read_model(vision_model_path)
        compiled = core.compile_model(model, device)

        # 安全获取输入尺寸
        input_shape = model.input(0).get_partial_shape()
        rank = input_shape.rank.get_length()
        target_size = (224, 224)
        if rank >= 4:
            if input_shape[2].is_static and input_shape[3].is_static:
                target_size = (input_shape[3].get_length(), input_shape[2].get_length())
        else:
            print(f"[ClipEncoder] 模型输入形状秩不足 ({rank})，使用默认尺寸 224x224")

        if image.dim() == 4:
            image = image[0]
        img_np = (image.cpu().numpy() * 255).astype(np.uint8)
        pil_img = Image.fromarray(img_np).resize(target_size, Image.LANCZOS)

        img_array = np.array(pil_img).astype(np.float32) / 255.0
        img_tensor = np.transpose(img_array, (2, 0, 1))[None, ...]

        result = compiled([img_tensor])[compiled.output(0)]
        if result.ndim == 4:
            feature = result.mean(axis=(2, 3))
        else:
            feature = result

        cond_tensor = torch.from_numpy(feature).float()
        return ([[cond_tensor, {}]],)

# =========================================================
# 节点：Qwen2.5-VL Dual Clip Encoder (双图视觉特征)
# =========================================================
class Qwen2_5_VL_DualClipEncoder:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image1": ("IMAGE",),
                "image2": ("IMAGE",),
                "model_path": ("STRING", {"default": "helenai/Qwen2.5-VL-7B-Instruct-ov-int4"}),
                "device": (["CPU", "GPU"], {"default": "CPU"}),
            }
        }

    RETURN_TYPES = ("CONDITIONING", "CONDITIONING")
    RETURN_NAMES = ("positive_conditioning", "negative_conditioning")
    FUNCTION = "encode"
    CATEGORY = "Qwen2.5-VL"

    def encode(self, image1, image2, model_path, device):
        local_path = resolve_model_path(model_path)
        vision_model_path = os.path.join(local_path, "openvino_vision_embeddings_model.xml")
        if not os.path.exists(vision_model_path):
            raise FileNotFoundError(f"未找到视觉嵌入模型: {vision_model_path}")

        core = ov.Core()
        model = core.read_model(vision_model_path)
        compiled = core.compile_model(model, device)

        # 安全获取输入尺寸
        input_shape = model.input(0).get_partial_shape()
        rank = input_shape.rank.get_length()
        target_size = (224, 224)
        if rank >= 4:
            if input_shape[2].is_static and input_shape[3].is_static:
                target_size = (input_shape[3].get_length(), input_shape[2].get_length())
        else:
            print(f"[DualClip] 模型输入形状秩不足 ({rank})，使用默认尺寸 224x224")

        def get_feature(img_tensor):
            if img_tensor.dim() == 4:
                img_tensor = img_tensor[0]
            img_np = (img_tensor.cpu().numpy() * 255).astype(np.uint8)
            pil_img = Image.fromarray(img_np).resize(target_size, Image.LANCZOS)
            img_array = np.array(pil_img).astype(np.float32) / 255.0
            img_tensor_np = np.transpose(img_array, (2, 0, 1))[None, ...]
            result = compiled([img_tensor_np])[compiled.output(0)]
            if result.ndim == 4:
                feature = result.mean(axis=(2, 3))
            else:
                feature = result
            return torch.from_numpy(feature).float()

        cond1 = get_feature(image1)
        cond2 = get_feature(image2)
        return ([[cond1, {}]], [[cond2, {}]])

# =========================================================
# 节点注册
# =========================================================
NODE_CLASS_MAPPINGS = {
    "Qwen2.5-VL Inference": Qwen2_5_VL_Inference,
    "Qwen2.5-VL Image to Textpose": Qwen2_5_VL_ImageToTextpose,
    "Qwen2.5-VL Image to Text": Qwen2_5_VL_ImageToText,
    "Qwen2.5-VL Encode Condition": Qwen2_5_VL_EncodeCondition,
    "Qwen2.5-VL Clip Encoder": Qwen2_5_VL_ClipEncoder,
    "Qwen2.5-VL Dual Clip Encoder": Qwen2_5_VL_DualClipEncoder,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "Qwen2.5-VL Inference": "Qwen2.5-VL Inference (Image+Prompt→Text)",
    "Qwen2.5-VL Image to Textpose": "Qwen2.5-VL Image to Textpose",
    "Qwen2.5-VL Image to Text": "Qwen2.5-VL Image to Text",
    "Qwen2.5-VL Encode Condition": "Qwen2.5-VL Encode Condition",
    "Qwen2.5-VL Clip Encoder": "🔍 Qwen2.5-VL Clip Encoder (单图特征)",
    "Qwen2.5-VL Dual Clip Encoder": "🔍 Qwen2.5-VL Dual Clip Encoder (双图特征)",
}
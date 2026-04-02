from .nodes import (
 
     Qwen2_5_VL_Inference,
     Qwen2_5_VL_ImageToTextpose,
     Qwen2_5_VL_ImageToText,
     Qwen2_5_VL_EncodeCondition,
     Qwen2_5_VL_ClipEncoder,
)
# 节点注册
NODE_CLASS_MAPPINGS = {
    "Qwen2.5-VL Inference": Qwen2_5_VL_Inference,
    "Qwen2.5-VL Image to Textpose": Qwen2_5_VL_ImageToTextpose,
    "Qwen2.5-VL Image to Text": Qwen2_5_VL_ImageToText,
    "Qwen2.5-VL Clip Encoder": Qwen2_5_VL_ClipEncoder,
    "Qwen2.5-VL Encode Condition": Qwen2_5_VL_EncodeCondition,
}

NODE_DISPLAY_NAME_MAPPINGS = {
   "Qwen2.5-VL Inference": "Qwen2.5-VL Inference (Image+Prompt→Text)",
   "Qwen2.5-VL Image to Textpose": "Qwen2_5_VL_ImageToTextpose",
   "Qwen2.5-VL Image to Text": "Qwen2_5_VL_ImageToText",
   "Qwen2.5-VL Encode Condition": "Qwen2.5-VL Encode Condition",
   "Qwen2.5-VL Clip Encoder": "🔍 Qwen2.5-VL Clip Encoder (单图特征)",
}

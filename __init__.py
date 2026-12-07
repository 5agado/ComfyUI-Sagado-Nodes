from .nodes.nodes import *
from .nodes.llm_nodes import OllamaNode, GetLlamaCppResponseNode, ImageToPNGDataURINode, CallLLMAPINode
from .nodes.wildcards import WildcardProcessor
from .nodes.load_image_crop import LoadImageCrop

WEB_DIRECTORY = "./web"

NODE_CLASS_MAPPINGS = {
    "SGD_Wildcard_Processor": WildcardProcessor,
    "SGD_Load_Image_Crop": LoadImageCrop,
    "SGD_Image_Loader": ImageLoaderNode,
    "SGD_Get_Num_Frames": GetNumFramesNode,
    "SGD_Get_Resolution": GetResolutionNode,
    "SGD_Video_Loader": VideoLoaderNode,
    "SGD_Text_Loader": TextLoaderNode,
    "SGD_Load_Latent": LatentLoaderNode,
    "SGD_Video_Thumbnail_Grid": VideoThumbnailGridNode,
    "SGD_Film_Grain": FilmGrainNode,
    "SGD_Step_Every_N": StepEveryNNode,
    "SGD_Any_Type_Switch": AnyTypeSwitch,
    "SGD_Any_Type_Switch_Multi": AnyTypeSwitchMulti,
    "SGD_Text_Template": TextTemplate,
    "SGD_String_Splitter": StringSplitter,
    "SGD_Any_List_Selector": AnyListSelector,
    "SGD_Call_Ollama": OllamaNode,
    "SGD_Get_Llama_Cpp_Response": GetLlamaCppResponseNode,
    "SGD_Image_To_PNG_Data_URI": ImageToPNGDataURINode,
    "SGD_Call_LLM_API": CallLLMAPINode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SGD_Wildcard_Processor": "Wildcard Processor",
    "SGD_Load_Image_Crop": "Load Image (Crop)",
    "SGD_Image_Loader": "Image Loader",
    "SGD_Get_Num_Frames": "Get Num Frames",
    "SGD_Get_Resolution": "Get Resolution",
    "SGD_Video_Loader": "Video Loader",
    "SGD_Text_Loader": "Text Loader",
    "SGD_Load_Latent": "Load Latent",
    "SGD_Video_Thumbnail_Grid": "Video Thumbnail Grid",
    "SGD_Film_Grain": "Film Grain",
    "SGD_Step_Every_N": "Step Every N",
    "SGD_Any_Type_Switch": "Any Type Switch",
    "SGD_Any_Type_Switch_Multi": "Any Type Switch Multi",
    "SGD_Text_Template": "Text Template",
    "SGD_String_Splitter": "String Splitter",
    "SGD_Any_List_Selector": "Any List Selector",
    "SGD_Call_Ollama": "Call Ollama",
    "SGD_Get_Llama_Cpp_Response": "Get LLama CPP Response",
    "SGD_Image_To_PNG_Data_URI": "Image to PNG Data URI",
    "SGD_Call_LLM_API": "Call LLM API",
}
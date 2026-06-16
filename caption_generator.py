import logging
import torch
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration
import streamlit as st

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@st.cache_resource
def load_blip_model(model_name: str = "Salesforce/blip-image-captioning-base"):
    """
    Load the BLIP model and processor and cache them using Streamlit's cache_resource.
    This ensures the model is only loaded once during the application lifecycle.
    """
    logger.info(f"Loading BLIP model and processor for {model_name}...")
    try:
        # Auto-detect device (GPU if available, else CPU)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device for BLIP: {device}")
        
        processor = BlipProcessor.from_pretrained(model_name)
        model = BlipForConditionalGeneration.from_pretrained(model_name).to(device)
        logger.info("BLIP Model loaded successfully.")
        return processor, model, device
    except Exception as e:
        logger.error(f"Error loading BLIP model: {str(e)}")
        raise e

class ImageCaptioner:
    """
    A class to manage image captioning logic using Hugging Face BLIP model.
    """
    def __init__(self, model_name: str = "Salesforce/blip-image-captioning-base"):
        self.processor, self.model, self.device = load_blip_model(model_name)

    def generate_standard_caption(self, image: Image.Image, min_length: int = 15, max_length: int = 60, num_beams: int = 4) -> str:
        """
        Generate a basic descriptive caption for the image.
        """
        try:
            if image.mode != "RGB":
                image = image.convert("RGB")
            
            inputs = self.processor(images=image, return_tensors="pt").to(self.device)
            
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_length=max_length,
                    min_length=min_length,
                    num_beams=num_beams,
                    no_repeat_ngram_size=2
                )
            
            caption = self.processor.decode(outputs[0], skip_special_tokens=True)
            return caption.strip().capitalize()
        except Exception as e:
            logger.error(f"Error generating standard caption: {str(e)}")
            return f"Error: Unable to generate standard caption. ({str(e)})"

    def generate_detailed_caption(self, image: Image.Image, min_length: int = 25, max_length: int = 90, num_beams: int = 5) -> str:
        """
        Generate a detailed caption by using a guiding prompt.
        """
        try:
            if image.mode != "RGB":
                image = image.convert("RGB")
            
            # Guiding prompt to encourage details
            prompt = "a detailed description of"
            inputs = self.processor(images=image, text=prompt, return_tensors="pt").to(self.device)
            
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_length=max_length,
                    min_length=min_length,
                    num_beams=num_beams,
                    repetition_penalty=1.2,
                    no_repeat_ngram_size=2
                )
            
            caption = self.processor.decode(outputs[0], skip_special_tokens=True)
            
            # Clean up prompt prefix if it exists in the output
            if caption.lower().startswith(prompt.lower()):
                caption = caption[len(prompt):].strip()
            
            # If the resulting caption is too short or empty, fallback to standard captioning
            if not caption:
                caption = self.generate_standard_caption(image, min_length, max_length, num_beams)
                
            return caption.strip().capitalize()
        except Exception as e:
            logger.error(f"Error generating detailed caption: {str(e)}")
            return f"Error: Unable to generate detailed caption. ({str(e)})"

    def generate_social_media_caption(self, image: Image.Image, min_length: int = 15, max_length: int = 60, num_beams: int = 4) -> str:
        """
        Generate a caption optimized for social media posts (uses instagram-style prompt guidance).
        """
        try:
            if image.mode != "RGB":
                image = image.convert("RGB")
            
            prompt = "a photograph of"
            inputs = self.processor(images=image, text=prompt, return_tensors="pt").to(self.device)
            
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_length=max_length,
                    min_length=min_length,
                    num_beams=num_beams,
                    no_repeat_ngram_size=2
                )
            
            caption = self.processor.decode(outputs[0], skip_special_tokens=True)
            
            if caption.lower().startswith(prompt.lower()):
                caption = caption[len(prompt):].strip()
                
            return caption.strip().capitalize()
        except Exception as e:
            logger.error(f"Error generating social media base caption: {str(e)}")
            return f"Error: Unable to generate social media caption. ({str(e)})"

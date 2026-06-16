import io
import os
import json
import logging
from typing import Dict, List, Tuple, Optional, Any
from PIL import Image, ImageDraw

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def validate_and_open_image(uploaded_file) -> Tuple[Optional[Image.Image], Optional[str]]:
    """
    Validates the uploaded file.
    Checks file type, verifies if PIL can open it, and ensures it's not corrupted.
    Returns (PIL.Image, None) if valid, or (None, error_message) if invalid.
    """
    if uploaded_file is None:
        return None, "No file uploaded."
    
    # Check extension
    file_ext = os.path.splitext(uploaded_file.name)[1].lower()
    if file_ext not in ['.jpg', '.jpeg', '.png']:
        return None, f"Unsupported file type '{file_ext}'. Only JPG, JPEG, and PNG are supported."
    
    try:
        # Read bytes and try to open
        image_bytes = uploaded_file.read()
        uploaded_file.seek(0)
        
        image = Image.open(io.BytesIO(image_bytes))
        image.verify()  # Verify it's not corrupted
        
        # Re-open because verify() closes the file pointer in PIL
        image = Image.open(io.BytesIO(image_bytes))
        return image, None
    except Exception as e:
        logger.error(f"Failed to open image file: {str(e)}")
        return None, f"Invalid or corrupted image file. Details: {str(e)}"


def create_download_package(
    image_name: str, 
    standard: str, 
    detailed: str, 
    social: str,
    insights: Dict[str, Any]
) -> Dict[str, str]:
    """
    Creates string representations in TXT, Markdown, and JSON formats for downloading,
    including the new AI Image Insights panel details.
    """
    use_cases_txt = "\n".join([f"- {uc}" for uc in insights["use_cases"]])
    
    # Check if hashtags is a list or string
    tags = insights["hashtags"]
    tags_str = " ".join(tags) if isinstance(tags, list) else str(tags)
    
    # Plain text format
    txt_content = (
        f"Smart Image Captioning & Analysis System Report\n"
        f"=============================================\n"
        f"Source Image: {image_name}\n\n"
        f"--- AI IMAGE INSIGHTS ---\n"
        f"Image Summary:\n{insights['summary']}\n\n"
        f"Category:\n{insights['category']}\n\n"
        f"Hashtags:\n{tags_str}\n\n"
        f"Suggested Use Cases:\n{use_cases_txt}\n\n"
        f"--- STANDARD CAPTION ---\n{standard}\n\n"
        f"--- DETAILED CAPTION ---\n{detailed}\n\n"
        f"--- SOCIAL MEDIA POST ---\n{social}\n"
    )
    
    # Markdown format
    use_cases_md = "\n".join([f"* {uc}" for uc in insights["use_cases"]])
    md_content = (
        f"# Smart Image Captioning & Analysis System Report\n\n"
        f"**Source Image:** `{image_name}`\n\n"
        f"## 💡 AI Image Insights\n\n"
        f"**Image Summary:**  \n{insights['summary']}\n\n"
        f"**Category:**  \n`{insights['category']}`\n\n"
        f"**Suggested Hashtags:**  \n{tags_str}\n\n"
        f"**Suggested Use Cases:**\n{use_cases_md}\n\n"
        f"## 📝 Captions\n\n"
        f"### 1. Standard Caption\n"
        f"> {standard}\n\n"
        f"### 2. Detailed Caption\n"
        f"> {detailed}\n\n"
        f"### 3. Social Media Caption\n"
        f"```text\n"
        f"{social}\n"
        f"```\n\n"
        f"---\n"
        f"*Generated via Salesforce BLIP and Google Flan-T5 models.*"
    )
    
    # JSON format
    json_data = {
        "source_image": image_name,
        "insights": insights,
        "captions": {
            "standard": standard,
            "detailed": detailed,
            "social_media": social
        }
    }
    json_content = json.dumps(json_data, indent=4)
    
    return {
        "txt": txt_content,
        "md": md_content,
        "json": json_content
    }


def generate_procedural_sample_images(target_dir: str):
    """
    Generates three gradient/geometric images programmatically if the sample_images folder is empty.
    """
    os.makedirs(target_dir, exist_ok=True)
    
    sunset_path = os.path.join(target_dir, "nature_sunset.jpg")
    if not os.path.exists(sunset_path):
        img = Image.new("RGB", (800, 500))
        draw = ImageDraw.Draw(img)
        for y in range(500):
            r = int(255 * (1 - y/500))
            g = int(120 * (1 - y/500))
            b = int(200 * (y/500))
            draw.line([(0, y), (800, y)], fill=(r, g, b))
        draw.ellipse([320, 150, 480, 310], fill=(255, 223, 0))
        draw.polygon([(0, 500), (250, 300), (500, 500)], fill=(40, 20, 50))
        draw.polygon([(300, 500), (550, 250), (800, 500)], fill=(20, 10, 35))
        img.save(sunset_path, quality=90)
        logger.info(f"Generated sample image: {sunset_path}")
        
    desk_path = os.path.join(target_dir, "minimalist_workspace.jpg")
    if not os.path.exists(desk_path):
        img = Image.new("RGB", (800, 500))
        draw = ImageDraw.Draw(img)
        draw.rectangle([0, 0, 800, 350], fill=(224, 240, 244))
        draw.rectangle([0, 350, 800, 500], fill=(210, 160, 120))
        draw.rectangle([250, 200, 550, 380], fill=(120, 120, 125))
        draw.rectangle([260, 210, 540, 370], fill=(40, 40, 45))
        draw.polygon([(200, 380), (250, 380), (550, 380), (600, 380)], fill=(150, 150, 155))
        draw.rectangle([230, 380, 570, 395], fill=(170, 170, 175))
        draw.ellipse([630, 385, 680, 435], fill=(240, 230, 220))
        draw.ellipse([640, 395, 670, 425], fill=(110, 70, 40))
        draw.rectangle([100, 280, 140, 350], fill=(220, 110, 90))
        draw.ellipse([80, 230, 160, 280], fill=(70, 140, 80))
        img.save(desk_path, quality=90)
        logger.info(f"Generated sample image: {desk_path}")
        
    pet_path = os.path.join(target_dir, "cute_dog_concept.jpg")
    if not os.path.exists(pet_path):
        img = Image.new("RGB", (800, 500))
        draw = ImageDraw.Draw(img)
        draw.rectangle([0, 0, 800, 250], fill=(135, 206, 235))
        draw.rectangle([0, 250, 800, 500], fill=(120, 200, 100))
        draw.ellipse([320, 200, 480, 360], fill=(210, 180, 140))
        draw.ellipse([370, 270, 430, 330], fill=(245, 222, 179))
        draw.ellipse([392, 278, 408, 294], fill=(30, 30, 30))
        draw.ellipse([350, 240, 365, 255], fill=(30, 30, 30))
        draw.ellipse([435, 240, 450, 255], fill=(30, 30, 30))
        draw.polygon([(300, 200), (330, 210), (290, 290)], fill=(180, 130, 80))
        draw.polygon([(500, 200), (470, 210), (510, 290)], fill=(180, 130, 80))
        img.save(pet_path, quality=90)
        logger.info(f"Generated sample image: {pet_path}")

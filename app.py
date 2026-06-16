import os
import streamlit as st
from PIL import Image
from caption_generator import ImageCaptioner
from insights_generator import InsightGenerator
import utils

# Set page configuration first
st.set_page_config(
    page_title="Smart Image Captioning & Analysis System",
    page_icon="🎨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium CSS Styling for Glassmorphism UI
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Outfit:wght@400;500;600;700;800&display=swap');

/* Main application container */
.stApp {
    background-color: #0b0d13;
    color: #e2e8f0;
    font-family: 'Inter', sans-serif;
}

/* Sidebar Custom Styling */
section[data-testid="stSidebar"] {
    background-color: #10141f;
    border-right: 1px solid rgba(255, 255, 255, 0.05);
}

/* Gradient Headers */
.gradient-text {
    font-family: 'Outfit', sans-serif;
    background: linear-gradient(135deg, #a78bfa 0%, #3b82f6 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-weight: 800;
    font-size: 2.8rem;
    margin-bottom: 5px;
}

.subtitle-text {
    font-size: 1.15rem;
    color: #94a3b8;
    margin-bottom: 30px;
    font-weight: 300;
}

/* Glassmorphism Cards */
.glass-card {
    background: rgba(22, 28, 41, 0.45);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid rgba(255, 255, 255, 0.07);
    border-radius: 20px;
    padding: 28px;
    margin-bottom: 25px;
    box-shadow: 0 12px 40px 0 rgba(0, 0, 0, 0.4);
}

/* Styled Container Headers */
.section-title {
    font-family: 'Outfit', sans-serif;
    color: #f1f5f9;
    font-weight: 600;
    font-size: 1.4rem;
    margin-bottom: 15px;
    display: flex;
    align-items: center;
    gap: 10px;
}

/* Custom Output Box */
.caption-box {
    background: rgba(15, 23, 42, 0.6);
    border-radius: 12px;
    border: 1px solid rgba(59, 130, 246, 0.2);
    padding: 20px;
    font-size: 1.1rem;
    line-height: 1.6;
    color: #f8fafc;
    margin-top: 10px;
}

.caption-box-social {
    background: rgba(15, 23, 42, 0.6);
    border-radius: 12px;
    border: 1px solid rgba(167, 139, 250, 0.2);
    padding: 20px;
    font-size: 1.05rem;
    white-space: pre-wrap;
    line-height: 1.5;
    color: #f8fafc;
    margin-top: 10px;
    font-family: 'Inter', sans-serif;
}

/* Custom badge styling */
.tech-badge {
    background: rgba(59, 130, 246, 0.15);
    color: #60a5fa;
    border: 1px solid rgba(59, 130, 246, 0.3);
    padding: 4px 10px;
    border-radius: 9999px;
    font-size: 0.8rem;
    font-weight: 500;
}

.cuda-badge {
    background: rgba(34, 197, 94, 0.15);
    color: #4ade80;
    border: 1px solid rgba(34, 197, 94, 0.3);
}

.insights-badge {
    background: rgba(167, 139, 250, 0.15);
    color: #c084fc;
    border: 1px solid rgba(167, 139, 250, 0.3);
    padding: 6px 14px;
    border-radius: 8px;
    font-weight: 600;
    font-size: 1rem;
    display: inline-block;
    margin-bottom: 15px;
}

/* Premium Buttons overrides */
div.stButton > button {
    background: linear-gradient(135deg, #6366f1 0%, #3b82f6 100%) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 12px 24px !important;
    font-weight: 600 !important;
    font-size: 1rem !important;
    transition: all 0.3s ease-in-out !important;
    box-shadow: 0 4px 15px rgba(59, 130, 246, 0.3) !important;
    width: 100% !important;
}

div.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 25px rgba(59, 130, 246, 0.5) !important;
    background: linear-gradient(135deg, #4f46e5 0%, #2563eb 100%) !important;
}

/* Custom Style for tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
}
.stTabs [data-baseweb="tab"] {
    background-color: rgba(255, 255, 255, 0.02);
    border: 1px solid rgba(255, 255, 255, 0.05);
    border-radius: 8px;
    padding: 10px 20px;
    color: #94a3b8;
    font-weight: 500;
    transition: all 0.2s ease;
}
.stTabs [data-baseweb="tab"]:hover {
    color: #e2e8f0;
    background-color: rgba(255, 255, 255, 0.05);
    border-color: #3b82f6;
}
.stTabs [aria-selected="true"] {
    background-color: rgba(59, 130, 246, 0.15) !important;
    border-color: #3b82f6 !important;
    color: #ffffff !important;
    font-weight: 600;
}
</style>
""", unsafe_allow_html=True)

# Define directories
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPLE_DIR = os.path.join(BASE_DIR, "sample_images")

# Setup default sample images on startup
utils.generate_procedural_sample_images(SAMPLE_DIR)

# Initialize engines (will fetch/load cached models)
@st.cache_resource
def get_captioner():
    return ImageCaptioner()

@st.cache_resource
def get_insights_generator():
    return InsightGenerator()

with st.spinner("Initializing Deep Learning Engine (BLIP & Flan-T5)... (May take a moment on first launch)"):
    try:
        captioner = get_captioner()
        insights_gen = get_insights_generator()
        device_name = "CUDA GPU" if captioner.device.type == "cuda" else "CPU"
        device_badge_class = "cuda-badge" if captioner.device.type == "cuda" else ""
    except Exception as e:
        st.error(f"Error initializing deep learning engine: {e}")
        st.stop()

# Header Layout
st.markdown('<div class="gradient-text">Smart Image Captioning System</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle-text">Synthesize standard, detailed, and social media captions with dynamic model-generated AI Image Insights.</div>', unsafe_allow_html=True)

# Sidebar UI
with st.sidebar:
    st.markdown("### ⚙️ System Status")
    st.markdown(f"**Device:** <span class='tech-badge {device_badge_class}'>{device_name}</span>", unsafe_allow_html=True)
    st.markdown("**Model:** `Salesforce/blip-image-captioning-base`")
    st.markdown("---")
    
    st.markdown("### 🛠️ Generation Tuning")
    min_len = st.slider("Minimum Length", min_value=10, max_value=40, value=20, help="Minimum words in the output caption.")
    max_len = st.slider("Maximum Length", min_value=40, max_value=120, value=80, help="Maximum words in the output caption.")
    num_beams = st.slider("Beam Search Width", min_value=1, max_value=8, value=4, help="Width of beam search. Higher values explore more paths.")
    
    st.markdown("---")
    st.markdown("### 💡 Quick Tips")
    st.info(
        "1. Select from sample images or upload your own.\n"
        "2. The AI Insights Panel runs automatically on CPU in microseconds.\n"
        "3. Download the full markdown, JSON, or text report at the bottom of the page."
    )

# Main Grid Layout (2 columns: Left for Image input/preview, Right for Insights & Captions)
col_left, col_right = st.columns([1, 1], gap="large")

# State variables to hold generated captions
if 'captions' not in st.session_state:
    st.session_state.captions = None
if 'insights' not in st.session_state:
    st.session_state.insights = None
if 'current_image_name' not in st.session_state:
    st.session_state.current_image_name = None

with col_left:
    st.markdown("""
    <div class="glass-card">
        <div class="section-title">🖼️ Input Selection & Preview</div>
    </div>
    """, unsafe_allow_html=True)
    
    # Selection Mode Toggle
    input_source = st.radio("Choose Image Source:", ["Sample Images", "Upload Image"], horizontal=True)
    
    active_image = None
    active_image_name = ""
    
    if input_source == "Sample Images":
        sample_files = [f for f in os.listdir(SAMPLE_DIR) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        if sample_files:
            selected_file = st.selectbox("Select a sample image:", sample_files)
            image_path = os.path.join(SAMPLE_DIR, selected_file)
            try:
                active_image = Image.open(image_path)
                active_image_name = selected_file
            except Exception as e:
                st.error(f"Error loading sample image: {e}")
        else:
            st.warning("No sample images found in sample_images directory.")
            
    else:
        uploaded_file = st.file_uploader("Upload JPEG or PNG image:", type=["jpg", "jpeg", "png"])
        if uploaded_file is not None:
            img, err = utils.validate_and_open_image(uploaded_file)
            if err:
                st.error(err)
            else:
                active_image = img
                active_image_name = uploaded_file.name
                
    # Display Preview & Metadata
    if active_image:
        st.image(active_image, use_container_width=True, caption=active_image_name)
        
        # Details of the Image
        width, height = active_image.size
        st.markdown(f"""
        <div style='font-size: 0.85rem; color: #94a3b8; margin-top: 10px; display: flex; gap: 15px;'>
            <span>📏 <b>Dimensions:</b> {width} x {height}px</span>
            <span>🖼️ <b>Format:</b> {active_image.format or 'JPEG'}</span>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        # Action button to trigger generation
        generate_btn = st.button("🚀 Analyze & Generate Captions")
        
        if generate_btn:
            st.session_state.current_image_name = active_image_name
            with st.spinner("Decoding image & generating captions... Please stand by."):
                try:
                    # 1. Standard Caption
                    standard_cap = captioner.generate_standard_caption(
                        active_image, min_length=min_len, max_length=max_len, num_beams=num_beams
                    )
                    # 2. Detailed Caption
                    detailed_cap = captioner.generate_detailed_caption(
                        active_image, min_length=min_len, max_length=max_len, num_beams=num_beams
                    )
                    
                    # 3. Generate AI Insights based on standard caption using Flan-T5
                    insights = insights_gen.generate_insights(standard_cap)
                    social_cap = insights.get("social_post", "")
                    
                    st.session_state.captions = {
                        "standard": standard_cap,
                        "detailed": detailed_cap,
                        "social": social_cap
                    }
                    st.session_state.insights = insights
                except Exception as e:
                    st.error(f"An error occurred during caption/insight generation: {e}")
    else:
        st.info("Please select a sample image or upload a file to proceed.")

# Right Column - Output Insights & Captions
with col_right:
    if st.session_state.captions and st.session_state.current_image_name == active_image_name:
        insights = st.session_state.insights
        
        # CARD 1: AI Image Insights Panel
        st.markdown("""
        <div class="glass-card">
            <div class="section-title">💡 AI Image Insights Panel</div>
        </div>
        """, unsafe_allow_html=True)
        
        # Display Category
        st.markdown(f"**Image Category:** <span class='insights-badge'>{insights['category']}</span>", unsafe_allow_html=True)
        
        # Display Summary
        st.markdown(f"**Image Summary:**\n*{insights['summary']}*")
        st.markdown("---")
        
        # Display Hashtags
        st.markdown(f"**Suggested Social Media Hashtags:**\n`{insights['hashtags']}`")
        st.markdown("---")
        
        # Display Use Cases
        st.markdown("**Possible Use Cases:**")
        for uc in insights["use_cases"]:
            st.markdown(f"* {uc}")
        
        # CARD 2: Caption Variations
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("""
        <div class="glass-card">
            <div class="section-title">✨ Caption Variations</div>
        </div>
        """, unsafe_allow_html=True)
        
        # Create a nice layout of tabs
        tab_standard, tab_detailed, tab_social = st.tabs([
            "📝 Standard Caption", 
            "🔍 Detailed Description", 
            "📱 Social Media Post"
        ])
        
        with tab_standard:
            st.markdown("#### Standard Caption")
            st.write("A clean, concise description of the image content, suitable for alt-text or indexing.")
            st.markdown(f'<div class="caption-box">{st.session_state.captions["standard"]}</div>', unsafe_allow_html=True)
            
        with tab_detailed:
            st.markdown("#### Detailed Description")
            st.write("A deep, elaborate representation highlighting key actions, contexts, and object properties.")
            st.markdown(f'<div class="caption-box">{st.session_state.captions["detailed"]}</div>', unsafe_allow_html=True)
            
        with tab_social:
            st.markdown("#### Social Media Post")
            st.write("A pre-formatted post with emojis, engaging hook, and curated hashtags based on image themes.")
            st.markdown(f'<div class="caption-box-social">{st.session_state.captions["social"]}</div>', unsafe_allow_html=True)
            
        # Download Package Section
        st.markdown("<br><br>", unsafe_allow_html=True)
        st.markdown("### 💾 Export Reports")
        
        # Build export files using helper
        export_packages = utils.create_download_package(
            active_image_name,
            st.session_state.captions["standard"],
            st.session_state.captions["detailed"],
            st.session_state.captions["social"],
            st.session_state.insights
        )
        
        # Provide multiple formats
        dl_col1, dl_col2, dl_col3 = st.columns(3)
        
        with dl_col1:
            st.download_button(
                label="Download Text (.txt)",
                data=export_packages["txt"],
                file_name=f"report_{os.path.splitext(active_image_name)[0]}.txt",
                mime="text/plain"
            )
            
        with dl_col2:
            st.download_button(
                label="Download Markdown (.md)",
                data=export_packages["md"],
                file_name=f"report_{os.path.splitext(active_image_name)[0]}.md",
                mime="text/markdown"
            )
            
        with dl_col3:
            st.download_button(
                label="Download JSON (.json)",
                data=export_packages["json"],
                file_name=f"report_{os.path.splitext(active_image_name)[0]}.json",
                mime="application/json"
            )
            
    else:
        # Placeholder before user hits analyze
        st.markdown("""
        <div class="glass-card">
            <div class="section-title">📊 Analytics Dashboard</div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("""
        <div style="text-align: center; padding: 120px 20px; color: #64748b;">
            <div style="font-size: 3.5rem;">🤖</div>
            <div style="font-size: 1.25rem; margin-top: 15px; font-weight: 500; color: #94a3b8;">Awaiting Image Input</div>
            <div style="font-size: 0.95rem; margin-top: 5px; color: #475569;">Click the "Analyze & Generate Captions" button on the left to start processing.</div>
        </div>
        """, unsafe_allow_html=True)

# Footer
st.markdown("<hr style='border-color: rgba(255,255,255,0.05); margin-top: 40px;'>", unsafe_allow_html=True)
st.markdown(
    "<div style='text-align: center; color: #475569; font-size: 0.8rem; margin-bottom: 20px;'>"
    "Smart Image Captioning and Analysis System &copy; 2026 | Powered by Streamlit, Hugging Face &amp; Salesforce BLIP"
    "</div>", 
    unsafe_allow_html=True
)

# app.py — AdvisIQ: Complete Enhanced Version with Query Forwarding
# Beautiful Modern UI with Dark Theme and Animations

import streamlit as st
import numpy as np
from typing import List, Dict, Any
import time

# Optional dependencies
try:
    from langchain_community.vectorstores import FAISS
    from sentence_transformers import SentenceTransformer
except ImportError:
    st.error("Please install required packages using: pip install streamlit langchain-community sentence-transformers faiss-cpu numpy")
    st.stop()

# -----------------------------
# MODERN ENHANCED CSS
# -----------------------------
MODERN_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
    
    * {
        font-family: 'Inter', sans-serif;
    }
    
    /* Dark Animated Background */
    .stApp {
        background: linear-gradient(-45deg, #0f172a, #1e1b4b, #312e81, #1e293b);
        background-size: 400% 400%;
        animation: gradientShift 15s ease infinite;
    }
    
    @keyframes gradientShift {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    
    /* Floating Orbs */
    .stApp::before {
        content: '';
        position: fixed;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: radial-gradient(circle, rgba(139, 92, 246, 0.15) 0%, transparent 70%);
        animation: rotate 20s linear infinite;
        pointer-events: none;
        z-index: 0;
    }
    
    @keyframes rotate {
        from { transform: rotate(0deg); }
        to { transform: rotate(360deg); }
    }
    
    /* Glassmorphism Container */
    .main .block-container {
        background: rgba(255, 255, 255, 0.03);
        backdrop-filter: blur(20px);
        border-radius: 30px;
        padding: 2.5rem;
        border: 1px solid rgba(255, 255, 255, 0.1);
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
        position: relative;
        z-index: 1;
    }
    
    /* Headers */
    h1, h2, h3 {
        color: white !important;
        font-weight: 800 !important;
    }
    
    h1 {
        background: linear-gradient(135deg, #a78bfa 0%, #06b6d4 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        font-size: 3.5rem !important;
        text-align: center;
        animation: titleGlow 3s ease-in-out infinite;
    }
    
    @keyframes titleGlow {
        0%, 100% { filter: drop-shadow(0 0 10px rgba(167, 139, 250, 0.3)); }
        50% { filter: drop-shadow(0 0 25px rgba(167, 139, 250, 0.6)); }
    }
    
    /* Text Colors */
    p, span, div, label {
        color: rgba(255, 255, 255, 0.9) !important;
    }
    
    /* Modern Input Fields */
    .stTextInput > div > div > input,
    .stTextArea > div > div > textarea,
    .stSelectbox > div > div > select {
        background: rgba(255, 255, 255, 0.05) !important;
        border: 2px solid rgba(139, 92, 246, 0.3) !important;
        border-radius: 20px !important;
        padding: 1rem 1.5rem !important;
        color: white !important;
        font-size: 1.1rem !important;
        transition: all 0.3s ease !important;
        backdrop-filter: blur(10px);
    }
    
    .stTextInput > div > div > input:focus,
    .stTextArea > div > div > textarea:focus,
    .stSelectbox > div > div > select:focus {
        border-color: rgba(139, 92, 246, 0.8) !important;
        box-shadow: 0 0 30px rgba(139, 92, 246, 0.4) !important;
        background: rgba(255, 255, 255, 0.08) !important;
    }
    
    .stTextInput > div > div > input::placeholder {
        color: rgba(167, 139, 250, 0.5) !important;
    }
    
    /* Premium Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #8b5cf6 0%, #06b6d4 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 20px !important;
        padding: 0.9rem 2.5rem !important;
        font-weight: 700 !important;
        font-size: 1.1rem !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 10px 30px rgba(139, 92, 246, 0.4) !important;
        position: relative;
        overflow: hidden;
    }
    
    .stButton > button:hover {
        transform: translateY(-3px) scale(1.05) !important;
        box-shadow: 0 15px 40px rgba(139, 92, 246, 0.6) !important;
    }
    
    .stButton > button::before {
        content: '';
        position: absolute;
        top: 50%;
        left: 50%;
        width: 0;
        height: 0;
        border-radius: 50%;
        background: rgba(255, 255, 255, 0.3);
        transform: translate(-50%, -50%);
        transition: width 0.6s, height 0.6s;
    }
    
    .stButton > button:hover::before {
        width: 300px;
        height: 300px;
    }
    
    /* Result Cards with 3D Effect */
    .element-container {
        animation: slideUp 0.6s ease-out;
    }
    
    @keyframes slideUp {
        from {
            opacity: 0;
            transform: translateY(30px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
    
    /* Info/Success/Warning Boxes */
    .stAlert {
        background: rgba(139, 92, 246, 0.15) !important;
        backdrop-filter: blur(10px);
        border: 1px solid rgba(139, 92, 246, 0.3) !important;
        border-radius: 20px !important;
        padding: 1.5rem !important;
        animation: slideInRight 0.5s ease-out;
        color: white !important;
    }
    
    @keyframes slideInRight {
        from {
            opacity: 0;
            transform: translateX(50px);
        }
        to {
            opacity: 1;
            transform: translateX(0);
        }
    }
    
    .stSuccess {
        background: rgba(34, 197, 94, 0.15) !important;
        border-color: rgba(34, 197, 94, 0.3) !important;
    }
    
    .stWarning {
        background: rgba(251, 191, 36, 0.15) !important;
        border-color: rgba(251, 191, 36, 0.3) !important;
    }
    
    .stError {
        background: rgba(239, 68, 68, 0.15) !important;
        border-color: rgba(239, 68, 68, 0.3) !important;
    }
    
    /* Expander Styling */
    .streamlit-expanderHeader {
        background: rgba(139, 92, 246, 0.15) !important;
        backdrop-filter: blur(10px);
        border: 1px solid rgba(139, 92, 246, 0.3) !important;
        border-radius: 15px !important;
        padding: 1rem 1.5rem !important;
        color: white !important;
        font-weight: 600 !important;
        transition: all 0.3s ease !important;
    }
    
    .streamlit-expanderHeader:hover {
        background: rgba(139, 92, 246, 0.25) !important;
        transform: translateX(5px);
    }
    
    /* Metric Cards */
    [data-testid="stMetricValue"] {
        font-size: 2.5rem !important;
        font-weight: 800 !important;
        background: linear-gradient(135deg, #a78bfa 0%, #06b6d4 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    
    [data-testid="stMetricDelta"] {
        color: rgba(167, 139, 250, 0.8) !important;
    }
    
    /* Sidebar Dark Theme */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, rgba(30, 27, 75, 0.95) 0%, rgba(15, 23, 42, 0.95) 100%) !important;
        backdrop-filter: blur(20px);
        border-right: 1px solid rgba(139, 92, 246, 0.2);
    }
    
    [data-testid="stSidebar"] * {
        color: white !important;
    }
    
    [data-testid="stSidebar"] .stButton > button {
        width: 100%;
        margin-top: 0.5rem;
    }
    
    /* Tabs Modern Style */
    .stTabs [data-baseweb="tab-list"] {
        gap: 15px;
        background: transparent;
    }
    
    .stTabs [data-baseweb="tab"] {
        background: rgba(139, 92, 246, 0.15) !important;
        backdrop-filter: blur(10px);
        border: 1px solid rgba(139, 92, 246, 0.3);
        border-radius: 15px 15px 0 0 !important;
        padding: 1rem 2rem !important;
        color: white !important;
        font-weight: 600 !important;
        transition: all 0.3s ease;
    }
    
    .stTabs [data-baseweb="tab"]:hover {
        transform: translateY(-3px);
        background: rgba(139, 92, 246, 0.25) !important;
    }
    
    .stTabs [data-baseweb="tab"][aria-selected="true"] {
        background: linear-gradient(135deg, #8b5cf6 0%, #06b6d4 100%) !important;
        border-color: transparent;
    }
    
    /* Loading Spinner */
    .stSpinner > div {
        border-top-color: #8b5cf6 !important;
        border-right-color: #06b6d4 !important;
    }
    
    /* Scrollbar Styling */
    ::-webkit-scrollbar {
        width: 12px;
        height: 12px;
    }
    
    ::-webkit-scrollbar-track {
        background: rgba(15, 23, 42, 0.5);
        border-radius: 10px;
    }
    
    ::-webkit-scrollbar-thumb {
        background: linear-gradient(135deg, #8b5cf6 0%, #06b6d4 100%);
        border-radius: 10px;
        border: 2px solid rgba(15, 23, 42, 0.5);
    }
    
    ::-webkit-scrollbar-thumb:hover {
        background: linear-gradient(135deg, #a78bfa 0%, #22d3ee 100%);
    }
    
    /* Column Gap Fix */
    [data-testid="column"] {
        padding: 0.5rem;
    }
    
    /* Radio Buttons */
    .stRadio > div {
        background: rgba(139, 92, 246, 0.1);
        padding: 1rem;
        border-radius: 15px;
        border: 1px solid rgba(139, 92, 246, 0.2);
    }
    
    /* Link Styling */
    a {
        color: #a78bfa !important;
        text-decoration: none !important;
        transition: all 0.3s ease;
    }
    
    a:hover {
        color: #06b6d4 !important;
        text-shadow: 0 0 10px rgba(167, 139, 250, 0.5);
    }
    
    /* Smooth Scroll */
    html {
        scroll-behavior: smooth;
    }
    
    /* Hide Streamlit Branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Responsive Design */
    @media (max-width: 768px) {
        h1 {
            font-size: 2rem !important;
        }
        
        .main .block-container {
            padding: 1.5rem;
        }
        
        .stButton > button {
            padding: 0.7rem 1.5rem !important;
            font-size: 1rem !important;
        }
    }
</style>
"""

# -----------------------------
# AI CATALOG DATA
# -----------------------------
AI_CATALOG: List[Dict[str, Any]] = [
    {
        "name": "ChatGPT (GPT-4o)",
        "provider": "OpenAI",
        "link": "https://chat.openai.com/",
        "domains": ["general QA", "coding", "reasoning", "tutoring", "writing"],
        "use_cases": ["Explain code", "Draft emails", "Brainstorm ideas", "Learn concepts", "Debug code"],
        "description": "Multimodal assistant for reasoning, writing, and code generation. Best for general-purpose tasks.",
        "modalities": ["text", "image"],
        "best_for": "General-purpose AI assistant with strong reasoning and coding abilities",
        "category": "General AI",
        "icon": "🤖"
    },
    {
        "name": "Claude 3.5 Sonnet",
        "provider": "Anthropic",
        "link": "https://claude.ai/",
        "domains": ["reasoning", "analysis", "writing", "coding"],
        "use_cases": ["Long-form writing", "Code review", "Detailed analysis", "Research papers"],
        "description": "High-context LLM ideal for structured reasoning and analysis with extended conversations.",
        "modalities": ["text", "image"],
        "best_for": "Complex analysis, long documents, and thoughtful reasoning tasks",
        "category": "General AI",
        "icon": "💬"
    },
    {
        "name": "GitHub Copilot",
        "provider": "GitHub",
        "link": "https://github.com/features/copilot",
        "domains": ["software development", "coding", "debugging"],
        "use_cases": ["Code autocompletion", "Generate functions", "Write tests", "Debug"],
        "description": "AI pair programmer that helps write code faster with context-aware suggestions.",
        "modalities": ["text"],
        "best_for": "Professional software development and coding productivity",
        "category": "Coding",
        "icon": "💻"
    },
    {
        "name": "DALL·E 3",
        "provider": "OpenAI",
        "link": "https://openai.com/dall-e-3",
        "domains": ["image generation", "art", "design"],
        "use_cases": ["Create illustrations", "Design posters", "Generate concepts"],
        "description": "Text-to-image generator for clean and creative illustrations with precise prompt following.",
        "modalities": ["image"],
        "best_for": "Professional image generation with text accuracy",
        "category": "Image Generation",
        "icon": "🎨"
    },
    {
        "name": "Midjourney",
        "provider": "Midjourney",
        "link": "https://www.midjourney.com/",
        "domains": ["artistic generation", "design", "creativity"],
        "use_cases": ["Art design", "Character creation", "Concept art"],
        "description": "Artistic image generation through Discord, known for stunning aesthetic results.",
        "modalities": ["image"],
        "best_for": "Artistic and aesthetic image generation",
        "category": "Image Generation",
        "icon": "🖼️"
    },
    {
        "name": "Whisper",
        "provider": "OpenAI",
        "link": "https://openai.com/research/whisper",
        "domains": ["speech recognition", "transcription", "audio"],
        "use_cases": ["Transcribe audio", "Generate subtitles", "Meeting notes"],
        "description": "Speech-to-text model supporting multiple languages with high accuracy.",
        "modalities": ["audio"],
        "best_for": "Accurate audio transcription and subtitle generation",
        "category": "Audio",
        "icon": "🎤"
    },
    {
        "name": "Perplexity AI",
        "provider": "Perplexity",
        "link": "https://www.perplexity.ai/",
        "domains": ["search", "research", "fact-checking"],
        "use_cases": ["Fact-based answers", "Research", "Current events", "Citations"],
        "description": "AI search engine that provides cited, trustworthy responses with sources.",
        "modalities": ["text"],
        "best_for": "Research, fact-checking, and getting answers with reliable sources",
        "category": "Research",
        "icon": "🔍"
    },
    {
        "name": "Stable Diffusion",
        "provider": "Stability AI",
        "link": "https://stability.ai/",
        "domains": ["image generation", "art", "open-source"],
        "use_cases": ["Custom art", "Fine-tuned models", "Local generation"],
        "description": "Open-source image generation model that runs locally with full customization.",
        "modalities": ["image"],
        "best_for": "Open-source image generation with full control and privacy",
        "category": "Image Generation",
        "icon": "🎨"
    },
    {
        "name": "Google Gemini",
        "provider": "Google",
        "link": "https://gemini.google.com/",
        "domains": ["general QA", "multimodal", "reasoning", "integration"],
        "use_cases": ["Answer questions", "Analyze images", "Workspace integration"],
        "description": "Google's multimodal AI with deep integration into Google services.",
        "modalities": ["text", "image", "video"],
        "best_for": "Google ecosystem integration and multimodal tasks",
        "category": "General AI",
        "icon": "🌟"
    },
    {
        "name": "ElevenLabs",
        "provider": "ElevenLabs",
        "link": "https://elevenlabs.io/",
        "domains": ["voice synthesis", "text-to-speech", "voice cloning"],
        "use_cases": ["Voice generation", "Audiobooks", "Podcasts", "Voice cloning"],
        "description": "Advanced text-to-speech with realistic voice cloning and generation.",
        "modalities": ["audio"],
        "best_for": "High-quality voice synthesis and voice cloning",
        "category": "Audio",
        "icon": "🎙️"
    }
]

# Categories
CATEGORIES = {
    "💻 Coding": ["coding", "software development", "programming", "debug"],
    "🎨 Image": ["image generation", "art", "design", "visual"],
    "✍️ Writing": ["writing", "content", "copywriting", "text"],
    "🎵 Audio": ["audio", "voice", "speech", "sound"],
    "🔍 Research": ["research", "search", "analysis", "data"],
    "🤖 General AI": ["general", "assistant", "chat", "QA"]
}

SAMPLE_QUERIES = {
    "💻 Coding": ["write Python web scraper", "debug React component", "generate SQL query"],
    "🎨 Image": ["generate fantasy art", "create logo design", "realistic portrait"],
    "✍️ Writing": ["write blog post", "draft email", "create marketing copy"],
    "🎵 Audio": ["transcribe meeting", "generate voice narration", "create podcast"],
    "🔍 Research": ["research with citations", "fact check article", "analyze trends"],
    "🤖 General AI": ["explain quantum physics", "brainstorm ideas", "solve problem"]
}

# -----------------------------
# EMBEDDING & SEARCH FUNCTIONS
# -----------------------------
class SentenceTransformerEmbeddings:
    def __init__(self, model_name="all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
    
    def embed_documents(self, texts):
        return self.model.encode(texts, normalize_embeddings=True).tolist()
    
    def embed_query(self, text):
        return self.model.encode([text], normalize_embeddings=True)[0].tolist()
    
    def __call__(self, text):
        return self.embed_query(text)

@st.cache_resource
def get_embedder():
    return SentenceTransformerEmbeddings()

@st.cache_resource
def build_index(catalog):
    embedder = get_embedder()
    texts = [
        f"{t['name']} {t['description']} {' '.join(t['domains'])} {' '.join(t['use_cases'])} {t['best_for']}"
        for t in catalog
    ]
    metadatas = catalog
    index = FAISS.from_texts(texts=texts, embedding=embedder, metadatas=metadatas)
    return index, embedder

def search_catalog(query, index, embedder, top_k=5):
    docs_and_scores = index.similarity_search_with_score(query, k=top_k)
    results = []
    query_emb = np.array(embedder.embed_query(query))
    query_emb = query_emb / np.linalg.norm(query_emb)
    
    for doc, distance in docs_and_scores:
        tool = doc.metadata
        tool_text = f"{tool['name']} {tool['description']} {' '.join(tool['domains'])} {' '.join(tool['use_cases'])} {tool['best_for']}"
        tool_emb = np.array(embedder.embed_query(tool_text))
        tool_emb = tool_emb / np.linalg.norm(tool_emb)
        cosine_sim = float(np.dot(query_emb, tool_emb))
        faiss_score = 1 / (1 + distance)
        final_score = (cosine_sim * 0.7) + (faiss_score * 0.3)
        final_score = max(0.0, min(1.0, final_score))
        results.append({"tool": tool, "score": final_score})
    
    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:top_k]

# -----------------------------
# ENHANCED DISPLAY FUNCTION
# -----------------------------
def build_ai_url_with_query(tool, user_query):
    """Build URL with user query automatically forwarded to the AI tool"""
    base_url = tool["link"]
    encoded_query = user_query.strip().replace(" ", "+")
    
    # Different URL patterns for different AI tools
    if "chat.openai.com" in base_url:
        # ChatGPT - Opens with query in the input
        return f"https://chat.openai.com/?q={encoded_query}"
    
    elif "claude.ai" in base_url:
        # Claude - Opens with new chat
        return f"https://claude.ai/new?q={encoded_query}"
    
    elif "perplexity.ai" in base_url:
        # Perplexity - Direct search
        return f"https://www.perplexity.ai/search?q={encoded_query}"
    
    elif "gemini.google.com" in base_url:
        # Google Gemini
        return f"https://gemini.google.com/app?q={encoded_query}"
    
    elif "bing.com/chat" in base_url or "copilot" in base_url.lower():
        # Microsoft Copilot
        return f"https://copilot.microsoft.com/?q={encoded_query}"
    
    elif "you.com" in base_url:
        # You.com AI search
        return f"https://you.com/search?q={encoded_query}"
    
    elif "phind.com" in base_url:
        # Phind - Developer search
        return f"https://www.phind.com/search?q={encoded_query}"
    
    elif "huggingface.co" in base_url:
        # HuggingFace Chat
        return f"https://huggingface.co/chat?q={encoded_query}"
    
    # For image generation tools - encode as prompt
    elif any(keyword in base_url.lower() for keyword in ["dall-e", "midjourney", "stable", "leonardo"]):
        # Return base URL - these typically don't support URL params
        # User will need to paste the prompt
        return base_url
    
    # Default: return base URL for tools that don't support query params
    else:
        return base_url

def display_result_card(tool, score, index, user_query=""):
    """Display a beautiful result card with animations"""
    relevance = score * 100
    
    # Determine color based on score
    if relevance >= 70:
        badge_color = "#22c55e"
        emoji = "🟢"
        badge_label = "Excellent"
    elif relevance >= 50:
        badge_color = "#f59e0b"
        emoji = "🟡"
        badge_label = "Good"
    else:
        badge_color = "#ef4444"
        emoji = "🔴"
        badge_label = "Fair"
    
    st.markdown(f"""
    <div style="
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(139, 92, 246, 0.3);
        border-radius: 20px;
        padding: 1.5rem;
        margin: 1rem 0;
        transition: all 0.3s ease;
        animation: slideUp 0.6s ease-out;
    ">
        <div style="display: flex; justify-content: space-between; align-items: start; flex-wrap: wrap;">
            <div style="flex: 1; min-width: 250px;">
                <div style="display: flex; align-items: center; gap: 1rem; margin-bottom: 1rem;">
                    <span style="font-size: 2.5rem;">{tool['icon']}</span>
                    <div>
                        <h3 style="color: white; margin: 0; font-size: 1.8rem;">{tool['name']}</h3>
                        <p style="color: rgba(167, 139, 250, 0.8); font-size: 0.9rem; margin: 0.3rem 0 0 0;">
                            by {tool['provider']}
                        </p>
                    </div>
                </div>
                <p style="color: rgba(255, 255, 255, 0.9); margin: 1rem 0; line-height: 1.6;">
                    {tool['description']}
                </p>
                <div style="background: rgba(139, 92, 246, 0.1); padding: 0.8rem; border-radius: 12px; margin-top: 1rem;">
                    <p style="color: rgba(167, 139, 250, 0.9); margin: 0;">
                        <strong>💡 Best For:</strong> {tool['best_for']}
                    </p>
                </div>
            </div>
            <div style="
                background: {badge_color}33;
                color: {badge_color};
                padding: 0.8rem 1.5rem;
                border-radius: 20px;
                font-weight: bold;
                margin-left: 1rem;
                text-align: center;
                min-width: 100px;
            ">
                <div style="font-size: 1.5rem;">{emoji}</div>
                <div style="font-size: 1.5rem; margin: 0.5rem 0;">{relevance:.0f}%</div>
                <div style="font-size: 0.8rem; opacity: 0.8;">{badge_label}</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Build URL with query
    final_url = build_ai_url_with_query(tool, user_query) if user_query else tool['link']
    
    # Check if query forwarding is supported
    query_forwarded = final_url != tool['link']
    
    # Add buttons with enhanced styling
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.link_button(
            f"🚀 Try {tool['name']}" + (" with Your Query" if query_forwarded else ""),
            final_url,
            use_container_width=True
        )
    
    # Show copy prompt button for image generation tools
    if any(keyword in tool['category'].lower() for keyword in ["image", "art"]) and user_query:
        with st.expander("📋 Copy Prompt for Image Generation"):
            st.code(user_query, language=None)
            st.caption("💡 Copy this prompt and paste it into the image generation tool")

# -----------------------------
# SESSION STATE INITIALIZATION
# -----------------------------
if 'show_welcome' not in st.session_state:
    st.session_state.show_welcome = True
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'selected_category' not in st.session_state:
    st.session_state.selected_category = None

# -----------------------------
# PAGE CONFIGURATION
# -----------------------------
st.set_page_config(
    page_title="AdvisIQ - Your AI Advisor",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Inject custom CSS
st.markdown(MODERN_CSS, unsafe_allow_html=True)

# -----------------------------
# SIDEBAR
# -----------------------------
with st.sidebar:
    st.markdown('<div style="text-align: center; padding: 1rem 0;">', unsafe_allow_html=True)
    st.markdown("# 🧠 AdvisIQ")
    st.markdown("### *Your Smart AI Advisor*")
    st.markdown('</div>', unsafe_allow_html=True)
    st.markdown("---")
    
    st.markdown("### ✨ Features")
    st.info("🎯 Smart Recommendations\n\n⚡ Instant Results\n\n🛡️ Responsible AI\n\n💡 Easy to Use")
    
    st.markdown("---")
    st.markdown("### 📊 Statistics")
    col1, col2 = st.columns(2)
    with col1:
        st.metric("AI Tools", len(AI_CATALOG), delta="Live")
    with col2:
        st.metric("Categories", len(CATEGORIES))
    
    if st.session_state.chat_history:
        st.markdown("---")
        st.markdown("### 💬 Recent Searches")
        for i, chat in enumerate(st.session_state.chat_history[-3:]):
            st.caption(f"💭 {chat[:35]}...")
    
    st.markdown("---")
    if st.button("🔄 New Session", use_container_width=True, type="primary"):
        st.session_state.show_welcome = True
        st.session_state.chat_history = []
        st.session_state.selected_category = None
        st.rerun()

# -----------------------------
# MAIN CONTENT
# -----------------------------
if st.session_state.show_welcome:
    # Hero Section
    st.markdown("""
    <div style="text-align: center; padding: 3rem 0 2rem 0;">
        <h1 style="font-size: 4rem; margin-bottom: 0;">
            🧠 AdvisIQ
        </h1>
        <p style="font-size: 1.5rem; color: rgba(167, 139, 250, 0.9); margin-top: 1rem;">
            Discover the Perfect AI Tool for Any Task
        </p>
        <div style="display: flex; align-items: center; justify-content: center; gap: 0.5rem; margin-top: 1rem;">
            <span style="color: rgba(167, 139, 250, 0.7);"></span>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # How It Works Section
    st.markdown("### ✨ How It Works")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div style="
            background: rgba(139, 92, 246, 0.15);
            padding: 2rem;
            border-radius: 20px;
            text-align: center;
            border: 1px solid rgba(139, 92, 246, 0.3);
            transition: transform 0.3s ease;
            height: 100%;
        ">
            <div style="font-size: 3rem; margin-bottom: 1rem;">🔍</div>
            <h3 style="color: white; margin-bottom: 0.5rem;">Describe Task</h3>
            <p style="color: rgba(255, 255, 255, 0.8);">Tell us what you need to accomplish</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div style="
            background: rgba(139, 92, 246, 0.15);
            padding: 2rem;
            border-radius: 20px;
            text-align: center;
            border: 1px solid rgba(139, 92, 246, 0.3);
            height: 100%;
        ">
            <div style="font-size: 3rem; margin-bottom: 1rem;">✨</div>
            <h3 style="color: white; margin-bottom: 0.5rem;">Get Matches</h3>
            <p style="color: rgba(255, 255, 255, 0.8);">AI finds the best tools for you</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div style="
            background: rgba(139, 92, 246, 0.15);
            padding: 2rem;
            border-radius: 20px;
            text-align: center;
            border: 1px solid rgba(139, 92, 246, 0.3);
            height: 100%;
        ">
            <div style="font-size: 3rem; margin-bottom: 1rem;">🚀</div>
            <h3 style="color: white; margin-bottom: 0.5rem;">Start Using</h3>
            <p style="color: rgba(255, 255, 255, 0.8);">Click and begin your journey</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<br><br>", unsafe_allow_html=True)
    
    # Category Selection
    st.markdown("### 🎯 Choose Your Category")
    st.markdown("<br>", unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    categories_list = list(CATEGORIES.keys())
    
    for idx, category in enumerate(categories_list):
        with [col1, col2, col3][idx % 3]:
            if st.button(category, use_container_width=True, key=f"cat_{idx}"):
                st.session_state.selected_category = category
                st.session_state.show_welcome = False
                st.rerun()
    
    st.markdown("<br><br>", unsafe_allow_html=True)
    
    # Skip to Search Button
    col_a, col_b, col_c = st.columns([1, 2, 1])
    with col_b:
        if st.button("⚡Search Your Query ", use_container_width=True, type="primary", key="skip_btn"):
            st.session_state.show_welcome = False
            st.rerun()
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Feature Highlights
    st.markdown("---")
    st.markdown("### 🌟 Why Choose AdvisIQ?")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div style="padding: 1rem; background: rgba(139, 92, 246, 0.1); border-radius: 15px; margin: 0.5rem 0;">
            <h4 style="color: white;">⚡ Lightning Fast</h4>
            <p style="color: rgba(255, 255, 255, 0.8);">Get instant AI tool recommendations in seconds</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div style="padding: 1rem; background: rgba(139, 92, 246, 0.1); border-radius: 15px; margin: 0.5rem 0;">
            <h4 style="color: white;">🎯 Highly Accurate</h4>
            <p style="color: rgba(255, 255, 255, 0.8);">Advanced AI matching for perfect results</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div style="padding: 1rem; background: rgba(139, 92, 246, 0.1); border-radius: 15px; margin: 0.5rem 0;">
            <h4 style="color: white;">🔒 Privacy First</h4>
            <p style="color: rgba(255, 255, 255, 0.8);">Your searches are private and secure</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div style="padding: 1rem; background: rgba(139, 92, 246, 0.1); border-radius: 15px; margin: 0.5rem 0;">
            <h4 style="color: white;">📈 Always Updated</h4>
            <p style="color: rgba(255, 255, 255, 0.8);">Fresh catalog with the latest AI tools</p>
        </div>
        """, unsafe_allow_html=True)

else:
    # Chat Interface
    st.markdown("""
    <div style="
        background: rgba(139, 92, 246, 0.15);
        backdrop-filter: blur(10px);
        padding: 2rem;
        border-radius: 20px;
        border: 1px solid rgba(139, 92, 246, 0.3);
        margin-bottom: 2rem;
    ">
        <div style="display: flex; align-items: center; gap: 1rem;">
            <span style="font-size: 2.5rem;">🧠</span>
            <div>
                <h2 style="margin: 0; color: white;">Chat with AdvisIQ</h2>
                <p style="margin: 0.5rem 0 0 0; color: rgba(167, 139, 250, 0.9);">
                    Ask me to recommend the perfect AI tool for your task!
                </p>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Show category context if selected
    if st.session_state.selected_category:
        st.info(f"📂 Category: **{st.session_state.selected_category}**")
        
        with st.expander("💡 Try These Examples", expanded=False):
            samples = SAMPLE_QUERIES.get(st.session_state.selected_category, [])
            cols = st.columns(len(samples))
            for idx, sample in enumerate(samples):
                with cols[idx]:
                    if st.button(sample, key=f"sample_{idx}", use_container_width=True):
                        st.session_state.current_query = sample
                        st.rerun()
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Search Input
    query = st.text_input(
        "💭 What do you want to do?",
        value=st.session_state.get('current_query', ''),
        placeholder="e.g., 'generate logo', 'write Python code', 'transcribe audio'",
        key="main_query",
        label_visibility="collapsed"
    )
    
    if 'current_query' in st.session_state:
        del st.session_state.current_query
    
    # Settings Tabs
    tab1, tab2, tab3 = st.tabs(["⚙️ Settings", "📊 Advanced", "ℹ️ Help"])
    
    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            num_results = st.selectbox(
                "Number of Results",
                ["Top 3", "Top 5", "Top 7", "All"],
                index=1,
                key="num_results"
            )
        with col2:
            min_score = st.selectbox(
                "Minimum Score",
                ["Any (0%)", "Fair (50%+)", "Good (70%+)", "Excellent (85%+)"],
                index=0,
                key="min_score"
            )
    
    with tab2:
        st.markdown("#### 🔧 Advanced Options")
        col1, col2 = st.columns(2)
        with col1:
            show_details = st.checkbox("Show detailed info", value=True)
        with col2:
            auto_open = st.checkbox("Auto-open links", value=False)
    
    with tab3:
        st.markdown("### 🎯 Tips for Best Results")
        st.markdown("""
        - **Be specific** about your task (e.g., "write Python web scraper" instead of "code")
        - **Mention the output** you need (e.g., "generate logo design")
        - **Use action words** like 'generate', 'create', 'analyze', 'transcribe'
        - **Include context** when relevant (e.g., "transcribe meeting notes")
        """)
        
        st.markdown("### 🤔 Example Queries")
        st.code("""
✅ "generate realistic portrait art"
✅ "write Python code for data analysis"
✅ "transcribe audio to text with timestamps"
✅ "research quantum computing with citations"
        """)
    
    # Search Button
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        search_clicked = st.button("🔍 Search AI Tools", use_container_width=True, type="primary")
    
    # Build Index
    index, embedder = build_index(AI_CATALOG)
    
    # Handle Search
    if query and (search_clicked or query != st.session_state.get('last_query', '')):
        st.session_state.last_query = query
        
        # Add to chat history
        if query not in st.session_state.chat_history:
            st.session_state.chat_history.append(query)
        
        # Parse settings
        if num_results == "All":
            k_results = len(AI_CATALOG)
        else:
            k_results = int(num_results.split()[1])
        
        # Parse min score
        if "Any" in min_score:
            score_threshold = 0.0
        elif "Fair" in min_score:
            score_threshold = 0.5
        elif "Good" in min_score:
            score_threshold = 0.7
        else:  # Excellent
            score_threshold = 0.85
        
        # Search with loading animation
        with st.spinner("🔮 Finding perfect AI tools for you..."):
            time.sleep(0.8)  # Dramatic pause for effect
            results = search_catalog(query, index, embedder, top_k=k_results)
        
        # Filter by threshold
        filtered_results = [r for r in results if r['score'] >= score_threshold]
        
        if filtered_results:
            # Display user query
            st.markdown(f"""
            <div style="
                background: rgba(6, 182, 212, 0.15);
                backdrop-filter: blur(10px);
                padding: 1.5rem;
                border-radius: 20px;
                border: 1px solid rgba(6, 182, 212, 0.3);
                margin: 2rem 0 1rem 0;
            ">
                <div style="display: flex; align-items: center; gap: 0.5rem;">
                    <span style="font-size: 1.5rem;">👤</span>
                    <strong style="color: white;">You asked:</strong>
                    <span style="color: rgba(255, 255, 255, 0.9);">"{query}"</span>
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            # Display AI response
            st.success(f"🎯 Found **{len(filtered_results)}** perfect AI tool{'s' if len(filtered_results) != 1 else ''} for you!")
            
            st.markdown("<br>", unsafe_allow_html=True)
            
            # Display results using the enhanced card function
            for i, r in enumerate(filtered_results, start=1):
                display_result_card(r['tool'], r['score'], i, user_query=query)
                st.markdown("<br>", unsafe_allow_html=True)
            
            # Show summary stats
            st.markdown("---")
            col1, col2, col3 = st.columns(3)
            with col1:
                avg_score = sum(r['score'] for r in filtered_results) / len(filtered_results) * 100
                st.metric("Average Match", f"{avg_score:.1f}%")
            with col2:
                top_score = filtered_results[0]['score'] * 100
                st.metric("Top Match", f"{top_score:.1f}%")
            with col3:
                st.metric("Results Found", len(filtered_results))
            
        else:
            st.warning(f"😕 No AI tools found matching your criteria. Try lowering the minimum score or broadening your search.")
            
            st.markdown("### 💡 Suggestions:")
            st.markdown("""
            - Try a different search term
            - Lower the minimum score threshold
            - Remove category filters
            - Use more general keywords
            """)
    
    elif not query and search_clicked:
        st.warning("⚠️ Please enter a search query to find AI tools!")

# -----------------------------
# FOOTER
# -----------------------------
st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown("---")
st.markdown("""
<div style="text-align: center; padding: 2rem 0; color: rgba(167, 139, 250, 0.7);">
    <p style="margin: 0;">Made with 💜 SHANCHAL's intelligence</p>
    <p style="margin: 0.5rem 0 0 0; font-size: 0.9rem;">
        Helping you discover the perfect AI tools for any task
    </p>
</div>
""", unsafe_allow_html=True)
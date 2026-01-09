import streamlit as st
# Import the LLMEngine class from our other file
from llm_engine import LLMEngine

# --- Page Configuration ---
st.set_page_config(
    page_title="GenAI Playground",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Custom CSS (The Size Fix) ---
# We use 'rem' units. 1rem is standard.
# We are forcing titles down to 2rem (approx 32px) and body text to 1rem (16px).
st.markdown("""
<style>
    /* Force the main title (H1) to be smaller */
    h1 {
        font-size: 2.0rem !important; /* Was much larger */
        padding-bottom: 0.5rem !important;
    }

    /* Force headers (H2) to be smaller */
    h2 {
        font-size: 1.5rem !important;
        padding-top: 1rem !important;
    }

    /* Force subheaders (H3) to be smaller */
    h3 {
        font-size: 1.2rem !important;
    }

    /* Force normal body text to be standard size */
    p, .stMarkdown {
        font-size: 1rem !important;
    }

    /* Make buttons look cleaner/full width */
    .stButton>button {
        width: 100%;
    }
</style>
""", unsafe_allow_html=True)

# --- Title and Header ---
st.title("🤖 Applied GenAI Workspace")
st.markdown("""
Welcome to your local AI agent interface. This application uses the 
`google/flan-t5-small` model running locally on your machine to perform various 
Natural Language Processing tasks. Use the sidebar to navigate between different capabilities.
""")
st.markdown("---")


# --- Initialize the Brain (Cached) ---
@st.cache_resource
def load_engine():
    return LLMEngine()


with st.spinner("Initializing AI Engine..."):
    engine = load_engine()

# --- Sidebar Navigation ---
st.sidebar.header("Navigation Panel")
task = st.sidebar.radio("Select Capabilities:",
                        ["Text Generation",
                         "Summarization Agent",
                         "RAG Contextual Q&A",
                         "Conversational Interface"],
                        index=0)
st.sidebar.markdown("---")
st.sidebar.info("Running locally: google/flan-t5-small")

# ================================
# === TASK 1: TEXT GENERATION ===
# ================================
if task == "Text Generation":
    st.header("📝 Creative Text Generation")
    st.caption("Give the AI a starting phrase, and it will continue the thought.")

    col1, col2 = st.columns([2, 1])

    with col1:
        user_prompt = st.text_area("Enter prompt:",
                                   "The future of artificial intelligence in healthcare is...",
                                   height=150)
    with col2:
        st.markdown("**⚙️ Parameters**")
        length = st.slider("Max Output Length", min_value=20, max_value=250, value=100)
        do_sample = st.checkbox("Creative Mode (Sampling)", value=True)

    if st.button("▶️ Generate Content", type="primary"):
        if user_prompt:
            with st.spinner("Generating thoughts..."):
                result = engine.generate_text(user_prompt, length, do_sample=do_sample)
            st.markdown("### Result:")
            st.success(result)
        else:
            st.warning("Please enter a prompt first.")


# ===================================
# === TASK 2: SUMMARIZATION AGENT ===
# ===================================
elif task == "Summarization Agent":
    st.header("📄 Document Summarization")
    st.caption("Paste a long block of text, and the AI will extract the key points.")

    txt_to_summarize = st.text_area("Paste article or report here:", height=250)

    if st.button("📉 Summarize Text", type="primary"):
        if txt_to_summarize and len(txt_to_summarize) > 50:
            with st.spinner("Reading and analyzing document..."):
                summary = engine.summarize_text(txt_to_summarize)
            st.markdown("### Concise Summary:")
            st.info(summary)
        elif len(txt_to_summarize) <= 50:
            st.warning("Please enter a longer text block (at least 50 characters).")
        else:
            st.warning("Please paste some text first.")


# ===================================
# === TASK 3: RAG CONTEXTUAL Q&A ===
# ===================================
elif task == "RAG Contextual Q&A":
    st.header("❓ Retrieval Augmented Generation (Proto-RAG)")
    st.caption("Provide a 'knowledge base' (context) and ask questions specifically about that information.")

    with st.expander("Step 1: Provide Context (The Knowledge Base)", expanded=True):
        context_data = st.text_area("Paste context here:",
                                    value=("Gemini is a family of multimodal AI models developed by Google. "
                                           "It is designed to understand, operate across, and combine different "
                                           "types of information, including text, images, audio, video, and code. "
                                           "The first version, Gemini 1.0, was announced in December 2023."),
                                    height=150)

    st.markdown("Step 2: Ask a Question")
    col_q1, col_q2 = st.columns([3, 1])
    with col_q1:
        question = st.text_input("Enter your question based on the text above:",
                                 "When was Gemini announced?")
    with col_q2:
        # Spacer to align button with text input
        st.write("")
        st.write("")
        ask_button = st.button("🔍 Find Answer", type="primary")

    if ask_button:
        if context_data and question:
            with st.spinner("Scanning context for answer..."):
                answer = engine.answer_question(context_data, question)
            st.markdown("### Answer Found:")
            st.success(answer)
        else:
            st.error("Please provide both context and a question.")


# ==========================================
# === TASK 4: CONVERSATIONAL INTERFACE ===
# ==========================================
elif task == "Conversational Interface":
    st.header("💬 Basic Chat Loop")
    st.caption("A simple chat interface.")

    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {"role": "assistant", "content": "Hello! I am ready for your instructions."}
        ]

    # Display chat
    chat_container = st.container()

    # Input
    if prompt := st.chat_input("Type your message here..."):
        st.session_state.messages.append({"role": "user", "content": prompt})

        # Generate response
        response = engine.generate_text(prompt, max_length=128)
        st.session_state.messages.append({"role": "assistant", "content": response})

    # Render history
    with chat_container:
        for message in st.session_state.messages:
            if message["role"] == "user":
                with st.chat_message("user", avatar="👤"):
                    st.markdown(message["content"])
            else:
                with st.chat_message("assistant", avatar="🤖"):
                    st.markdown(message["content"])
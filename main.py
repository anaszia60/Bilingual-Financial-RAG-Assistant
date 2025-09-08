"""
Main Streamlit application for the bilingual RAG system (clean, readable UI).
"""

import os
import streamlit as st
import google.generativeai as genai
from dotenv import load_dotenv
import time

# Import custom modules
from chunking import DocumentProcessor
from embedding import EmbeddingManager
from retriever import DocumentRetriever
from translator import Translator
from utils import get_file_icon, extract_metadata, chunk_text_by_sentences

# Load environment variables
load_dotenv()

# Configure Streamlit page
st.set_page_config(
    page_title="Financial Reports RAG Assistant",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Simple, Clean CSS ---
st.markdown("""
<style>
    /* Import fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    @import url('https://fonts.googleapis.com/css2?family=Noto+Sans+Arabic:wght@400;500;600&display=swap');
    
    /* Global styles - ensure all text is visible */
    .stApp {
        font-family: 'Inter', sans-serif;
        background: #ffffff;
        color: #000000 !important;
    }
    
    /* Force all text to be black and visible */
    * {
        color: #000000 !important;
    }
    
    /* Override any Streamlit default colors */
    .stMarkdown, .stText, .stTextInput, .stTextArea, .stSelectbox, .stSlider, .stButton, .stFileUploader {
        color: #000000 !important;
    }
    
    /* Make sure all text elements are visible */
    p, div, span, h1, h2, h3, h4, h5, h6, label, strong, em {
        color: #000000 !important;
    }
    
    /* Header styling */
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        text-align: center;
        color: #000000 !important;
        margin-bottom: 1rem;
    }
    
    .subtitle {
        text-align: center;
        font-size: 1.1rem;
        color: #000000 !important;
        margin-bottom: 2rem;
    }
    
    /* Section headers */
    .section-header {
        font-size: 1.3rem;
        font-weight: 600;
        color: #000000 !important;
        margin-bottom: 1rem;
        padding: 0.5rem;
        background: #f8f9fa;
        border-left: 4px solid #007bff;
        border-radius: 4px;
    }
    
    /* Card styling */
    .upload-card, .question-card {
        background: #ffffff;
        padding: 1.5rem;
        border-radius: 8px;
        border: 1px solid #dee2e6;
        margin-bottom: 1rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    
    /* Answer container */
    .answer-container {
        background: #ffffff;
        border-radius: 8px;
        padding: 1.5rem;
        margin: 1rem 0;
        border-left: 4px solid #007bff;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    
    /* Text styling */
    .urdu-text {
        direction: rtl;
        text-align: right;
        font-family: 'Noto Sans Arabic', sans-serif;
        font-size: 1rem;
        line-height: 1.6;
        color: #000000 !important;
    }
    
    .english-text {
        direction: ltr;
        text-align: left;
        font-family: 'Inter', sans-serif;
        font-size: 1rem;
        line-height: 1.6;
        color: #000000 !important;
    }
    
    /* File info */
    .file-info {
        background: #e3f2fd;
        padding: 0.5rem 1rem;
        border-radius: 4px;
        margin: 0.5rem 0;
        border-left: 3px solid #2196f3;
        color: #000000 !important;
    }
    
    /* Status messages */
    .status-success {
        background: #d4edda;
        color: #155724 !important;
        padding: 1rem;
        border-radius: 4px;
        border-left: 4px solid #28a745;
        margin: 1rem 0;
    }
    
    .status-info {
        background: #d1ecf1;
        color: #0c5460 !important;
        padding: 1rem;
        border-radius: 4px;
        border-left: 4px solid #17a2b8;
        margin: 1rem 0;
    }
    
    /* Footer */
    .footer {
        text-align: center;
        color: #000000 !important;
        font-size: 0.9rem;
        margin-top: 2rem;
        padding: 1rem;
        border-top: 1px solid #dee2e6;
        background: #f8f9fa;
    }
    
    /* Button styling */
    .stButton > button {
        background: #007bff;
        color: white !important;
        border: none;
        padding: 0.5rem 1rem;
        border-radius: 4px;
        font-weight: 500;
        width: 100%;
    }
    
    .stButton > button:hover {
        background: #0056b3;
    }
    
    /* Input styling */
    .stTextInput > div > div > input,
    .stTextArea > div > div > textarea {
        border: 1px solid #ced4da;
        border-radius: 4px;
        padding: 0.5rem;
        color: #000000 !important;
        background: #ffffff !important;
    }
    
    .stTextInput > div > div > input:focus,
    .stTextArea > div > div > textarea:focus {
        border-color: #007bff;
        box-shadow: 0 0 0 2px rgba(0,123,255,0.25);
    }
    
    /* File uploader */
    .stFileUploader > div {
        background: #f8f9fa;
        border: 2px dashed #6c757d;
        border-radius: 4px;
        padding: 2rem;
        text-align: center;
        color: #000000 !important;
    }
    
    .stFileUploader > div:hover {
        border-color: #007bff;
        background: #e3f2fd;
    }
    
    /* Sidebar */
    .css-1d391kg {
        background: #ffffff;
        border-radius: 8px;
        padding: 1rem;
        margin: 1rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    
    /* Radio buttons */
    .stRadio > div {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 4px;
        border: 1px solid #dee2e6;
    }
    
    /* Responsive design */
    @media (max-width: 768px) {
        .main-header {
            font-size: 2rem;
        }
        
        .upload-card, .question-card {
            padding: 1rem;
        }
    }
</style>
""", unsafe_allow_html=True)

# -----------------
# Session state initialization
# -----------------
def init_session_state():
    """Initialize session state variables"""
    defaults = {
        'documents_processed': False,
        'embedding_manager': None,
        'retriever': None,
        'translator': None,
        'chat_history': [],
        'language': 'English',
        'processed_files': [],
        'theme': 'light'  # Add theme state
    }
    
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

# -----------------
# Helper functions
# -----------------
def display_file_info(files):
    """Display uploaded file information"""
    if files:
        st.markdown("### 📋 Uploaded Files:")
        for file in files:
            file_size = len(file.getvalue()) / 1024  # KB
            st.markdown(f"""
            <div class="file-info">
                📄 <strong>{file.name}</strong> 
                <span style="color: #64748b;">({file_size:.1f} KB)</span>
            </div>
            """, unsafe_allow_html=True)

def process_documents(uploaded_files):
    """Process uploaded documents using real RAG system"""
    try:
        with st.spinner("🔄 Processing documents..."):
            # Initialize components
            if st.session_state.embedding_manager is None:
                st.session_state.embedding_manager = EmbeddingManager()
            
            if st.session_state.translator is None:
                st.session_state.translator = Translator()
            
            # Process documents
            processor = DocumentProcessor()
            processed_docs = []
            
            for file in uploaded_files:
                # Extract text and metadata
                file_content = file.getvalue()  # Get file content as bytes
                text = processor.extract_text(file_content, file.name)
                metadata = extract_metadata(file.name)
                
                # Chunk the text
                chunks = chunk_text_by_sentences(text)
                
                processed_docs.append({
                    'filename': file.name,
                    'success': True,
                    'chunks': chunks,
                    'metadata': metadata
                })
            
            # Generate embeddings and create index
            success = st.session_state.embedding_manager.build_index(processed_docs)
            
            if not success:
                st.error("Failed to create index. Please try again.")
                return
            
            # Create retriever with embedding manager
            st.session_state.retriever = DocumentRetriever(st.session_state.embedding_manager)
            
            st.session_state.documents_processed = True
            st.session_state.processed_files = [f.name for f in uploaded_files]
            
        st.markdown("""
        <div class="status-success">
            ✅ <strong>Documents processed successfully!</strong> 
            You can now ask questions about your financial reports.
        </div>
        """, unsafe_allow_html=True)
        
    except Exception as e:
        st.error(f"Error processing documents: {str(e)}")

def get_answer(question, language):
    """Get answer for the question using real RAG system"""
    try:
        with st.spinner("🤔 Thinking..."):
            # Debug: Check if retriever exists
            if not hasattr(st.session_state, 'retriever') or st.session_state.retriever is None:
                return "Error: No retriever available. Please process documents first."
            
            # Debug: Check if embedding manager has index
            if not hasattr(st.session_state.embedding_manager, 'index') or st.session_state.embedding_manager.index is None:
                return "Error: No index available. Please process documents first."
            
            # Retrieve relevant chunks with lower threshold for debugging
            retrieved_chunks = st.session_state.retriever.retrieve_chunks(question, k=4, min_score=0.1)
            
            if not retrieved_chunks:
                if language == "Urdu":
                    return "معذرت، آپ کے سوال کے لیے کوئی متعلقہ معلومات نہیں ملی۔"
                else:
                    return "Sorry, no relevant information found for your question."
            
            # Prepare context for Gemini
            context = "\n\n".join([chunk['chunk'] for chunk in retrieved_chunks])
            
            # Generate answer using Gemini
            answer = generate_answer_with_gemini(question, context, language)
            
            return answer
        
    except Exception as e:
        return f"Error generating answer: {str(e)}"

def generate_answer_with_gemini(question, context, language):
    """Generate answer using Gemini API"""
    try:
        import google.generativeai as genai
        from dotenv import load_dotenv
        import os
        
        load_dotenv()
        api_key = os.getenv('GEMINI_API_KEY')
        
        if not api_key:
            return "Error: Gemini API key not found. Please check your .env file."
        
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel('gemini-1.5-flash')
        
        # Create prompt based on language
        if language == "Urdu":
            prompt = f"""آپ ایک مالی رپورٹس کے ماہر ہیں۔ صرف فراہم کردہ متن کی بنیاد پر سوال کا جواب دیں۔

مالی رپورٹس: \"\"\" {context} \"\"\"

صارف کا سوال: \"{question}\"

ہدایات:
1. صرف فراہم کردہ متن سے جواب دیں
2. اگر معلومات دستیاب نہیں تو "دستیاب نہیں" کہیں
3. واضح، پیشہ ورانہ مالی خلاصہ دیں
4. بلٹ پوائنٹس یا مختصر پیراگراف استعمال کریں
5. اگر اعداد و شمار دستیاب ہیں تو انہیں شامل کریں

جواب:"""
        else:
            prompt = f"""You are an expert in financial reports. Answer the question based ONLY on the provided text.

Financial reports: \"\"\" {context} \"\"\"

User question: \"{question}\"

Instructions:
1. Answer based ONLY on the text above
2. If information is not available, state "Not available"
3. Provide a clear, professional financial summary
4. Use bullet points or short paragraphs
5. Include exact numbers if available

Answer:"""
        
        response = model.generate_content(prompt)
        answer = response.text.strip()
        
        return answer
        
    except Exception as e:
        return f"Error generating answer: {str(e)}"

# -----------------
# Main application
# -----------------
def main():
    init_session_state()
    
    # Header
    st.markdown('<h1 class="main-header">📊 Financial Reports RAG Assistant</h1>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">Upload financial reports and ask questions in English or Urdu</p>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.markdown("## ⚙️ Settings")
        
        
        # Custom language selection with better visibility
        st.markdown("### 🌐 Select Language:")
        
        # Use single column for full width buttons
        current_lang = st.session_state.get('language', 'English')
        
        # English button
        if st.button("🇺🇸 English", key="lang_en", 
                    use_container_width=True,
                    type="primary" if current_lang == "English" else "secondary"):
            st.session_state.language = "English"
            st.rerun()
        
        # Urdu button  
        if st.button("🇵🇰 اردو (Urdu)", key="lang_ur", 
                    use_container_width=True,
                    type="primary" if current_lang == "Urdu" else "secondary"):
            st.session_state.language = "Urdu"
            st.rerun()
        
        # Show current selection
        st.markdown(f"**Selected:** {st.session_state.language}")
        
        language = st.session_state.language
        
        if st.session_state.documents_processed:
            st.markdown("### 📊 Status")
            st.markdown("""
            <div class="status-info">
                ✅ Documents Ready<br>
                📄 Files: {}<br>
                🤖 RAG System: Active
            </div>
            """.format(len(st.session_state.processed_files)), unsafe_allow_html=True)
            
            # Clear documents button
            if st.button("🗑️ Clear Documents"):
                st.session_state.documents_processed = False
                st.session_state.processed_files = []
                st.rerun()
    
    # Main content
    col1, col2 = st.columns([1, 1], gap="large")
    
    # Document upload section
    with col1:
        st.markdown('<div class="upload-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-header">📁 Document Upload</div>', unsafe_allow_html=True)
        
        uploaded_files = st.file_uploader(
            "Choose files",
            type=['pdf', 'docx', 'txt'],
            accept_multiple_files=True,
            help="Upload your financial reports (PDF, DOCX, or TXT format)"
        )
        
        if uploaded_files:
            display_file_info(uploaded_files)
            
            col_btn1, col_btn2 = st.columns([1, 1])
            with col_btn1:
                if st.button("🚀 Process Documents", key="process_btn"):
                    process_documents(uploaded_files)
            
            with col_btn2:
                if st.button("🔄 Clear Files", key="clear_btn"):
                    st.rerun()
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Question section
    with col2:
        st.markdown('<div class="question-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-header">💬 Ask Questions</div>', unsafe_allow_html=True)
        
        # Question input
        question_placeholder = {
            "English": "e.g., What was the company's profit margin last quarter?",
            "Urdu": "مثال: پچھلی سہ ماہی میں کمپنی کا منافع کیا تھا؟"
        }
        
        question = st.text_area(
            "Enter your question:",
            placeholder=question_placeholder[language],
            height=120,
            help=f"Ask questions about your financial reports in {language}"
        )
        
        # Answer button
        if st.button("🎯 Get Answer", key="answer_btn"):
            if not st.session_state.documents_processed:
                st.warning("⚠️ Please upload and process documents first!")
            elif not question.strip():
                st.warning("⚠️ Please enter a question!")
            else:
                answer = get_answer(question, language)
                
                # Display answer
                st.markdown('<div class="answer-container">', unsafe_allow_html=True)
                st.markdown(f"### 💡 Answer:")
                
                if language == "Urdu":
                    st.markdown(f'<div class="urdu-text">{answer}</div>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="english-text">{answer}</div>', unsafe_allow_html=True)
                
                st.markdown('</div>', unsafe_allow_html=True)
                
                # Add to chat history
                st.session_state.chat_history.append({
                    "question": question,
                    "answer": answer,
                    "language": language
                })
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Chat History
    if st.session_state.chat_history:
        st.markdown("---")
        st.markdown('<div class="section-header">📜 Chat History</div>', unsafe_allow_html=True)
        
        for i, chat in enumerate(reversed(st.session_state.chat_history[-3:])):  # Show last 3
            with st.expander(f"❓ {chat['question'][:50]}..." if len(chat['question']) > 50 else f"❓ {chat['question']}"):
                if chat['language'] == "Urdu":
                    st.markdown(f'<div class="urdu-text">{chat["answer"]}</div>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="english-text">{chat["answer"]}</div>', unsafe_allow_html=True)
    
    # Footer
    st.markdown("""
    <div class="footer">
        <strong>Financial Reports RAG Assistant</strong><br>
        Built with ❤️ using Streamlit, FAISS, and Google Gemini<br>
        <em>Supports English and Urdu languages</em>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
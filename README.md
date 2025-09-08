# Financial Reports RAG Assistant

A bilingual (Urdu + English) Retrieval-Augmented Generation (RAG) application for analyzing financial reports using Streamlit, FAISS, and Google Gemini.

## Features

- **Document Processing**: Upload and process PDF, DOCX, and TXT files
- **Bilingual Support**: Ask questions and get answers in English or Urdu
- **Smart Retrieval**: Uses FAISS vector search to find relevant document chunks
- **AI-Powered Answers**: Leverages Google Gemini for intelligent responses
- **Professional UI**: Clean, minimalistic interface designed for financial analysis

## Installation

1. **Clone or download the project files**

2. **Install dependencies** [[memory:8096191]]:
   ```bash
   pipr install -r requirements.txt
   ```

3. **Set up environment variables**:
   Create a `.env` file in the project root with your Gemini API key:
   ```
   GEMINI_API_KEY=your_gemini_api_key_here
   ```

## Usage

1. **Start the application**:
   ```bash
   streamlit run main.py
   ```

2. **Upload documents**:
   - Click "Choose files" in the Document Upload section
   - Select one or more PDF, DOCX, or TXT files containing financial reports
   - Click "Process Documents" to build the search index

3. **Ask questions**:
   - Enter your question in the text area
   - Select your preferred language (English or Urdu)
   - Click "Get Answer" to receive a response based on your documents

## Project Structure

```
RAG/
├── main.py              # Streamlit frontend application
├── chunking.py          # Text extraction and document processing
├── embedding.py          # FAISS indexing and embedding generation
├── retriever.py          # Document chunk retrieval
├── translator.py         # Urdu/English translation
├── utils.py              # Utility functions
├── requirements.txt      # Python dependencies
├── .env                  # Environment variables (not in git)
├── .gitignore           # Git ignore rules
└── README.md            # This file
```

## Dependencies

- **Streamlit**: Web application framework
- **sentence-transformers**: Hugging Face model for embeddings
- **faiss-cpu**: Vector similarity search
- **PyPDF2**: PDF text extraction
- **python-docx**: DOCX text extraction
- **googletrans**: Translation between Urdu and English
- **google-generativeai**: Google Gemini API integration
- **python-dotenv**: Environment variable management

## Configuration

### Language Settings
- **English**: Direct display of Gemini responses
- **Urdu**: Automatic translation of responses using googletrans

### Retrieval Settings
- **Number of chunks**: Adjust how many document chunks to retrieve (3-10)
- **Minimum similarity score**: Set threshold for chunk relevance (0.0-1.0)

## API Requirements

- **Google Gemini API Key**: Required for generating answers
- **Internet Connection**: Needed for translation and Gemini API calls

## Features in Detail

### Document Processing
- Supports multiple file formats (PDF, DOCX, TXT)
- Automatic text extraction and cleaning
- Intelligent chunking with overlap for better context
- Metadata extraction and file validation

### Vector Search
- Uses sentence-transformers/all-MiniLM-L6-v2 for embeddings
- FAISS IndexFlatL2 for fast similarity search
- Configurable retrieval parameters
- Local storage of embeddings and indices

### Translation
- Automatic detection of text language
- High-quality translation using googletrans
- Proper RTL formatting for Urdu text
- Fallback handling for translation failures

### User Interface
- Professional, minimalistic design
- Responsive layout with sidebar controls
- Real-time processing indicators
- Chat history with expandable conversations
- File upload progress and validation

## Troubleshooting

### Common Issues

1. **"Gemini API key not found"**
   - Ensure your `.env` file contains the correct API key
   - Check that the key is valid and has sufficient quota

2. **"Failed to process documents"**
   - Verify file formats are supported (PDF, DOCX, TXT)
   - Check file size limits (Streamlit default: 200MB)
   - Ensure files are not corrupted or password-protected

3. **Translation not working**
   - Check internet connection
   - Verify googletrans is properly installed
   - Try refreshing the page if translation fails

4. **Slow performance**
   - Reduce the number of chunks retrieved
   - Use smaller documents for faster processing
   - Check system resources (RAM, CPU)

## Security Notes

- The `.env` file is automatically excluded from version control
- API keys should never be committed to the repository
- All document processing happens locally except for Gemini API calls
- No document content is stored permanently (only embeddings)

## License

This project is for educational and personal use. Please ensure you comply with the terms of service for all third-party APIs used (Google Gemini, googletrans).

## Support

For issues or questions:
1. Check the troubleshooting section above
2. Verify all dependencies are correctly installed
3. Ensure your API keys are valid and have sufficient quota
4. Check the console for detailed error messages




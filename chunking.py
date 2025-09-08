"""
Text extraction and chunking functionality for various document formats.
"""

import io
import os
from typing import List, Dict, Any
import PyPDF2
from docx import Document
from utils import clean_text, chunk_text_by_sentences, extract_metadata, validate_file_type


class DocumentProcessor:
    """Handles text extraction and chunking from various document formats."""
    
    def __init__(self, chunk_size: int = 500, overlap: int = 50):
        """
        Initialize the document processor.
        
        Args:
            chunk_size: Target size for each text chunk
            overlap: Number of characters to overlap between chunks
        """
        self.chunk_size = chunk_size
        self.overlap = overlap
    
    def extract_text_from_pdf(self, file_content: bytes) -> str:
        """
        Extract text from PDF file content.
        
        Args:
            file_content: PDF file content as bytes
            
        Returns:
            Extracted text as string
        """
        try:
            pdf_reader = PyPDF2.PdfReader(io.BytesIO(file_content))
            text = ""
            
            for page in pdf_reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
            
            return clean_text(text)
        except Exception as e:
            print(f"Error extracting text from PDF: {e}")
            return ""
    
    def extract_text_from_docx(self, file_content: bytes) -> str:
        """
        Extract text from DOCX file content.
        
        Args:
            file_content: DOCX file content as bytes
            
        Returns:
            Extracted text as string
        """
        try:
            doc = Document(io.BytesIO(file_content))
            text = ""
            
            for paragraph in doc.paragraphs:
                if paragraph.text.strip():
                    text += paragraph.text + "\n"
            
            return clean_text(text)
        except Exception as e:
            print(f"Error extracting text from DOCX: {e}")
            return ""
    
    def extract_text_from_txt(self, file_content: bytes) -> str:
        """
        Extract text from TXT file content.
        
        Args:
            file_content: TXT file content as bytes
            
        Returns:
            Extracted text as string
        """
        try:
            # Try different encodings
            encodings = ['utf-8', 'latin-1', 'cp1252', 'iso-8859-1']
            
            for encoding in encodings:
                try:
                    text = file_content.decode(encoding)
                    return clean_text(text)
                except UnicodeDecodeError:
                    continue
            
            # If all encodings fail, use utf-8 with error handling
            text = file_content.decode('utf-8', errors='ignore')
            return clean_text(text)
        except Exception as e:
            print(f"Error extracting text from TXT: {e}")
            return ""
    
    def extract_text(self, file_content: bytes, filename: str) -> str:
        """
        Extract text from file based on its extension.
        
        Args:
            file_content: File content as bytes
            filename: Name of the file
            
        Returns:
            Extracted text as string
        """
        if not validate_file_type(filename):
            print(f"Unsupported file type: {filename}")
            return ""
        
        file_extension = filename.split('.')[-1].lower()
        
        if file_extension == 'pdf':
            return self.extract_text_from_pdf(file_content)
        elif file_extension == 'docx':
            return self.extract_text_from_docx(file_content)
        elif file_extension == 'txt':
            return self.extract_text_from_txt(file_content)
        else:
            print(f"Unsupported file type: {file_extension}")
            return ""
    
    def chunk_text(self, text: str) -> List[str]:
        """
        Split text into chunks with overlap.
        
        Args:
            text: Text to chunk
            
        Returns:
            List of text chunks
        """
        if not text or not text.strip():
            return []
        
        return chunk_text_by_sentences(text, self.chunk_size, self.overlap)
    
    def process_document(self, file_content: bytes, filename: str) -> Dict[str, Any]:
        """
        Process a single document: extract text and create chunks.
        
        Args:
            file_content: File content as bytes
            filename: Name of the file
            
        Returns:
            Dictionary containing processed document data
        """
        # Extract text
        text = self.extract_text(file_content, filename)
        
        if not text:
            return {
                "filename": filename,
                "text": "",
                "chunks": [],
                "metadata": extract_metadata(filename),
                "success": False,
                "error": "Failed to extract text from document"
            }
        
        # Create chunks
        chunks = self.chunk_text(text)
        
        return {
            "filename": filename,
            "text": text,
            "chunks": chunks,
            "metadata": extract_metadata(filename),
            "success": True,
            "error": None
        }
    
    def process_multiple_documents(self, files: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Process multiple documents.
        
        Args:
            files: List of file dictionaries with 'content' and 'name' keys
            
        Returns:
            List of processed document dictionaries
        """
        processed_docs = []
        
        for file in files:
            if 'content' in file and 'name' in file:
                processed_doc = self.process_document(file['content'], file['name'])
                processed_docs.append(processed_doc)
            else:
                print(f"Invalid file format: {file}")
                processed_docs.append({
                    "filename": "unknown",
                    "text": "",
                    "chunks": [],
                    "metadata": {"filename": "unknown", "file_type": "unknown"},
                    "success": False,
                    "error": "Invalid file format"
                })
        
        return processed_docs
    
    def get_chunk_statistics(self, processed_docs: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Get statistics about processed documents and chunks.
        
        Args:
            processed_docs: List of processed document dictionaries
            
        Returns:
            Dictionary containing statistics
        """
        total_docs = len(processed_docs)
        successful_docs = sum(1 for doc in processed_docs if doc['success'])
        total_chunks = sum(len(doc['chunks']) for doc in processed_docs if doc['success'])
        total_text_length = sum(len(doc['text']) for doc in processed_docs if doc['success'])
        
        return {
            "total_documents": total_docs,
            "successful_documents": successful_docs,
            "failed_documents": total_docs - successful_docs,
            "total_chunks": total_chunks,
            "total_text_length": total_text_length,
            "average_chunks_per_doc": total_chunks / successful_docs if successful_docs > 0 else 0,
            "average_text_length": total_text_length / successful_docs if successful_docs > 0 else 0
        }

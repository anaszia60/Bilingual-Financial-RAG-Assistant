"""
Utility functions for text processing and formatting.
"""

import re
import string
from typing import List, Optional


def clean_text(text: str) -> str:
    """
    Clean and normalize text by removing extra whitespace, 
    special characters, and normalizing spacing.
    
    Args:
        text: Raw text to clean
        
    Returns:
        Cleaned text
    """
    if not text:
        return ""
    
    # Remove extra whitespace and normalize
    text = re.sub(r'\s+', ' ', text)
    text = text.strip()
    
    # Remove excessive punctuation
    text = re.sub(r'[.]{2,}', '.', text)
    text = re.sub(r'[!]{2,}', '!', text)
    text = re.sub(r'[?]{2,}', '?', text)
    
    # Remove non-printable characters except newlines
    text = ''.join(char for char in text if char.isprintable() or char in '\n\t')
    
    return text


def format_chunk(chunk: str, max_length: int = 1000) -> str:
    """
    Format a text chunk for display, ensuring it doesn't exceed max_length.
    
    Args:
        chunk: Text chunk to format
        max_length: Maximum length of formatted chunk
        
    Returns:
        Formatted chunk
    """
    if not chunk:
        return ""
    
    # Clean the chunk
    chunk = clean_text(chunk)
    
    # Truncate if too long
    if len(chunk) > max_length:
        chunk = chunk[:max_length].rsplit(' ', 1)[0] + "..."
    
    return chunk


def format_answer(answer: str, language: str = "english") -> str:
    """
    Format the final answer for display based on language.
    
    Args:
        answer: Answer text to format
        language: Language of the answer
        
    Returns:
        Formatted answer
    """
    if not answer:
        return ""
    
    # Clean the answer
    answer = clean_text(answer)
    
    # Add language-specific formatting
    if language.lower() == "urdu":
        # For Urdu, ensure proper RTL formatting
        return f"<div dir='rtl' style='text-align: right; font-family: Arial, sans-serif;'>{answer}</div>"
    else:
        # For English, standard LTR formatting
        return f"<div dir='ltr' style='text-align: left; font-family: Arial, sans-serif;'>{answer}</div>"


def extract_metadata(filename: str) -> dict:
    """
    Extract metadata from filename.
    
    Args:
        filename: Name of the file
        
    Returns:
        Dictionary containing metadata
    """
    return {
        "filename": filename,
        "file_type": filename.split('.')[-1].lower() if '.' in filename else "unknown"
    }


def validate_file_type(filename: str) -> bool:
    """
    Validate if the file type is supported.
    
    Args:
        filename: Name of the file to validate
        
    Returns:
        True if file type is supported, False otherwise
    """
    supported_types = ['pdf', 'docx', 'txt']
    file_extension = filename.split('.')[-1].lower() if '.' in filename else ""
    return file_extension in supported_types


def chunk_text_by_sentences(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
    """
    Split text into chunks based on sentences with overlap.
    
    Args:
        text: Text to chunk
        chunk_size: Target size of each chunk
        overlap: Number of characters to overlap between chunks
        
    Returns:
        List of text chunks
    """
    if not text:
        return []
    
    # Split into sentences
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    
    chunks = []
    current_chunk = ""
    
    for sentence in sentences:
        # If adding this sentence would exceed chunk_size, save current chunk
        if len(current_chunk) + len(sentence) > chunk_size and current_chunk:
            chunks.append(current_chunk.strip())
            
            # Start new chunk with overlap from previous chunk
            if overlap > 0 and current_chunk:
                overlap_text = current_chunk[-overlap:] if len(current_chunk) > overlap else current_chunk
                current_chunk = overlap_text + " " + sentence
            else:
                current_chunk = sentence
        else:
            current_chunk += " " + sentence if current_chunk else sentence
    
    # Add the last chunk if it exists
    if current_chunk.strip():
        chunks.append(current_chunk.strip())
    
    return chunks


def get_file_icon(file_type: str) -> str:
    """
    Get appropriate icon for file type.
    
    Args:
        file_type: Type of file
        
    Returns:
        Icon string
    """
    icons = {
        'pdf': '📄',
        'docx': '📝',
        'txt': '📃'
    }
    return icons.get(file_type.lower(), '📁')



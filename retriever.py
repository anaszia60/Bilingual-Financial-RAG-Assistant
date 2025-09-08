"""
Retrieval functionality for finding relevant chunks based on queries.
"""

from typing import List, Dict, Any, Optional
import streamlit as st
from embedding import EmbeddingManager
from utils import format_chunk


class DocumentRetriever:
    """Handles retrieval of relevant document chunks based on queries."""
    
    def __init__(self, embedding_manager: EmbeddingManager):
        """
        Initialize the document retriever.
        
        Args:
            embedding_manager: Instance of EmbeddingManager
        """
        self.embedding_manager = embedding_manager
    
    def retrieve_chunks(self, query: str, k: int = 5, min_score: float = 0.0) -> List[Dict[str, Any]]:
        """
        Retrieve the most relevant chunks for a given query.
        
        Args:
            query: Query string
            k: Number of chunks to retrieve
            min_score: Minimum similarity score threshold
            
        Returns:
            List of relevant chunks with metadata
        """
        if not query or not query.strip():
            return []
        
        # Search for relevant chunks
        search_results = self.embedding_manager.search(query, k)
        
        # Filter by minimum score
        filtered_results = [
            result for result in search_results 
            if result['score'] >= min_score
        ]
        
        return filtered_results
    
    def format_retrieved_chunks(self, chunks: List[Dict[str, Any]], max_chunk_length: int = 500) -> str:
        """
        Format retrieved chunks for display or use in prompts.
        
        Args:
            chunks: List of retrieved chunks
            max_chunk_length: Maximum length for each chunk display
            
        Returns:
            Formatted string of chunks
        """
        if not chunks:
            return ""
        
        formatted_chunks = []
        
        for i, chunk_data in enumerate(chunks, 1):
            chunk_text = chunk_data['chunk']
            metadata = chunk_data['metadata']
            score = chunk_data['score']
            
            # Format chunk text
            formatted_chunk = format_chunk(chunk_text, max_chunk_length)
            
            # Create chunk header with metadata
            chunk_header = f"Chunk {i} (Score: {score:.3f}, Source: {metadata['filename']})"
            
            # Combine header and content
            formatted_chunk_with_header = f"{chunk_header}\n{formatted_chunk}"
            formatted_chunks.append(formatted_chunk_with_header)
        
        return "\n\n".join(formatted_chunks)
    
    def get_context_for_query(self, query: str, k: int = 5, min_score: float = 0.1) -> str:
        """
        Get formatted context chunks for a query to be used in LLM prompts.
        
        Args:
            query: Query string
            k: Number of chunks to retrieve
            min_score: Minimum similarity score threshold
            
        Returns:
            Formatted context string
        """
        chunks = self.retrieve_chunks(query, k, min_score)
        
        if not chunks:
            return "No relevant context found for the query."
        
        return self.format_retrieved_chunks(chunks)
    
    def get_detailed_results(self, query: str, k: int = 5) -> Dict[str, Any]:
        """
        Get detailed retrieval results including statistics.
        
        Args:
            query: Query string
            k: Number of chunks to retrieve
            
        Returns:
            Dictionary containing detailed results
        """
        chunks = self.retrieve_chunks(query, k)
        
        if not chunks:
            return {
                "query": query,
                "total_results": 0,
                "chunks": [],
                "sources": [],
                "average_score": 0.0,
                "max_score": 0.0,
                "min_score": 0.0
            }
        
        # Extract statistics
        scores = [chunk['score'] for chunk in chunks]
        sources = list(set(chunk['metadata']['filename'] for chunk in chunks))
        
        return {
            "query": query,
            "total_results": len(chunks),
            "chunks": chunks,
            "sources": sources,
            "average_score": sum(scores) / len(scores),
            "max_score": max(scores),
            "min_score": min(scores)
        }
    
    def search_by_source(self, query: str, source_filename: str, k: int = 5) -> List[Dict[str, Any]]:
        """
        Search for chunks from a specific source file.
        
        Args:
            query: Query string
            source_filename: Name of the source file to search in
            k: Number of chunks to retrieve
            
        Returns:
            List of relevant chunks from the specified source
        """
        all_chunks = self.retrieve_chunks(query, k * 2)  # Get more chunks to filter
        
        # Filter by source filename
        filtered_chunks = [
            chunk for chunk in all_chunks
            if chunk['metadata']['filename'] == source_filename
        ]
        
        return filtered_chunks[:k]  # Return only the requested number
    
    def get_source_summary(self, source_filename: str) -> Dict[str, Any]:
        """
        Get summary information about a specific source file.
        
        Args:
            source_filename: Name of the source file
            
        Returns:
            Dictionary containing source summary
        """
        # Get all chunks from the source
        source_chunks = [
            chunk for chunk in self.embedding_manager.chunks
            if chunk['metadata']['filename'] == source_filename
        ]
        
        if not source_chunks:
            return {
                "filename": source_filename,
                "total_chunks": 0,
                "total_text_length": 0,
                "average_chunk_length": 0
            }
        
        # Calculate statistics
        chunk_lengths = [len(chunk['chunk']) for chunk in source_chunks]
        total_text_length = sum(chunk_lengths)
        
        return {
            "filename": source_filename,
            "total_chunks": len(source_chunks),
            "total_text_length": total_text_length,
            "average_chunk_length": total_text_length / len(source_chunks) if source_chunks else 0
        }
    
    def validate_query(self, query: str) -> Dict[str, Any]:
        """
        Validate a query and provide suggestions if needed.
        
        Args:
            query: Query string to validate
            
        Returns:
            Dictionary containing validation results
        """
        if not query:
            return {
                "valid": False,
                "error": "Query cannot be empty",
                "suggestions": ["Please enter a question about your documents"]
            }
        
        if len(query.strip()) < 3:
            return {
                "valid": False,
                "error": "Query too short",
                "suggestions": ["Please enter a more detailed question (at least 3 characters)"]
            }
        
        if len(query) > 1000:
            return {
                "valid": False,
                "error": "Query too long",
                "suggestions": ["Please shorten your question (maximum 1000 characters)"]
            }
        
        return {
            "valid": True,
            "error": None,
            "suggestions": []
        }
    
    def get_retrieval_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the retrieval system.
        
        Returns:
            Dictionary containing retrieval statistics
        """
        index_info = self.embedding_manager.get_index_info()
        
        return {
            "index_exists": index_info["index_exists"],
            "total_chunks": index_info["total_chunks"],
            "embedding_dimension": index_info["dimension"],
            "model_name": index_info["model_name"]
        }




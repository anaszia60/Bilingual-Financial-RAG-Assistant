"""
Embedding generation and FAISS indexing functionality.
"""

import os
import pickle
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any, Optional, Tuple
import streamlit as st


class EmbeddingManager:
    """Manages embedding generation and FAISS indexing."""
    
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        """
        Initialize the embedding manager.
        
        Args:
            model_name: Name of the sentence transformer model to use
        """
        self.model_name = model_name
        self.model = None
        self.index = None
        self.chunks = []
        self.metadata = []
        self.index_file = "faiss_index.bin"
        self.chunks_file = "chunks.pkl"
        self.metadata_file = "metadata.pkl"
    
    @st.cache_resource
    def load_model(_self):
        """
        Load the sentence transformer model (cached by Streamlit).
        
        Returns:
            Loaded sentence transformer model
        """
        try:
            model = SentenceTransformer(_self.model_name)
            return model
        except Exception as e:
            st.error(f"Error loading embedding model: {e}")
            return None
    
    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        """
        Generate embeddings for a list of texts.
        
        Args:
            texts: List of text strings to embed
            
        Returns:
            Numpy array of embeddings
        """
        if not texts:
            return np.array([])
        
        # Load model if not already loaded
        if self.model is None:
            self.model = self.load_model()
            if self.model is None:
                return np.array([])
        
        try:
            embeddings = self.model.encode(texts, convert_to_numpy=True)
            return embeddings
        except Exception as e:
            st.error(f"Error generating embeddings: {e}")
            return np.array([])
    
    def create_faiss_index(self, embeddings: np.ndarray) -> faiss.Index:
        """
        Create a FAISS index from embeddings.
        
        Args:
            embeddings: Numpy array of embeddings
            
        Returns:
            FAISS index
        """
        if embeddings.size == 0:
            return None
        
        # Get embedding dimension
        dimension = embeddings.shape[1]
        
        # Create FAISS index (using L2 distance)
        index = faiss.IndexFlatL2(dimension)
        
        # Add embeddings to index
        index.add(embeddings.astype('float32'))
        
        return index
    
    def build_index(self, processed_docs: List[Dict[str, Any]]) -> bool:
        """
        Build FAISS index from processed documents.
        
        Args:
            processed_docs: List of processed document dictionaries
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Extract all chunks and metadata
            all_chunks = []
            all_metadata = []
            
            for doc in processed_docs:
                if doc['success'] and doc['chunks']:
                    for i, chunk in enumerate(doc['chunks']):
                        all_chunks.append(chunk)
                        all_metadata.append({
                            'filename': doc['filename'],
                            'chunk_index': i,
                            'document_metadata': doc['metadata']
                        })
            
            if not all_chunks:
                st.warning("No chunks found in processed documents")
                return False
            
            # Generate embeddings
            st.info(f"Generating embeddings for {len(all_chunks)} chunks...")
            embeddings = self.generate_embeddings(all_chunks)
            
            if embeddings.size == 0:
                st.error("Failed to generate embeddings")
                return False
            
            # Create FAISS index
            st.info("Creating FAISS index...")
            self.index = self.create_faiss_index(embeddings)
            
            if self.index is None:
                st.error("Failed to create FAISS index")
                return False
            
            # Store data
            self.chunks = all_chunks
            self.metadata = all_metadata
            
            # Save to files
            self.save_index()
            
            st.success(f"Successfully built index with {len(all_chunks)} chunks")
            return True
            
        except Exception as e:
            st.error(f"Error building index: {e}")
            return False
    
    def save_index(self) -> bool:
        """
        Save the FAISS index and associated data to files.
        
        Returns:
            True if successful, False otherwise
        """
        try:
            # Save FAISS index
            if self.index is not None:
                faiss.write_index(self.index, self.index_file)
            
            # Save chunks
            with open(self.chunks_file, 'wb') as f:
                pickle.dump(self.chunks, f)
            
            # Save metadata
            with open(self.metadata_file, 'wb') as f:
                pickle.dump(self.metadata, f)
            
            return True
            
        except Exception as e:
            st.error(f"Error saving index: {e}")
            return False
    
    def load_index(self) -> bool:
        """
        Load the FAISS index and associated data from files.
        
        Returns:
            True if successful, False otherwise
        """
        try:
            # Check if files exist
            if not all(os.path.exists(f) for f in [self.index_file, self.chunks_file, self.metadata_file]):
                return False
            
            # Load FAISS index
            self.index = faiss.read_index(self.index_file)
            
            # Load chunks
            with open(self.chunks_file, 'rb') as f:
                self.chunks = pickle.load(f)
            
            # Load metadata
            with open(self.metadata_file, 'rb') as f:
                self.metadata = pickle.load(f)
            
            return True
            
        except Exception as e:
            st.error(f"Error loading index: {e}")
            return False
    
    def search(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        """
        Search for similar chunks using FAISS.
        
        Args:
            query: Query string
            k: Number of results to return
            
        Returns:
            List of search results with chunks and metadata
        """
        if self.index is None or not self.chunks:
            return []
        
        try:
            # Generate embedding for query
            query_embedding = self.generate_embeddings([query])
            
            if query_embedding.size == 0:
                return []
            
            # Search in FAISS index
            distances, indices = self.index.search(query_embedding.astype('float32'), k)
            
            # Prepare results
            results = []
            for i, (distance, idx) in enumerate(zip(distances[0], indices[0])):
                if idx < len(self.chunks) and idx < len(self.metadata):
                    results.append({
                        'chunk': self.chunks[idx],
                        'metadata': self.metadata[idx],
                        'distance': float(distance),
                        'score': 1.0 / (1.0 + distance),  # Convert distance to similarity score
                        'rank': i + 1
                    })
            
            return results
            
        except Exception as e:
            st.error(f"Error searching index: {e}")
            return []
    
    def get_index_info(self) -> Dict[str, Any]:
        """
        Get information about the current index.
        
        Returns:
            Dictionary containing index information
        """
        if self.index is None:
            return {
                "index_exists": False,
                "total_chunks": 0,
                "dimension": 0
            }
        
        return {
            "index_exists": True,
            "total_chunks": self.index.ntotal,
            "dimension": self.index.d,
            "model_name": self.model_name
        }
    
    def clear_index(self) -> bool:
        """
        Clear the current index and delete saved files.
        
        Returns:
            True if successful, False otherwise
        """
        try:
            # Clear in-memory data
            self.index = None
            self.chunks = []
            self.metadata = []
            
            # Delete files
            for file_path in [self.index_file, self.chunks_file, self.metadata_file]:
                if os.path.exists(file_path):
                    os.remove(file_path)
            
            return True
            
        except Exception as e:
            st.error(f"Error clearing index: {e}")
            return False




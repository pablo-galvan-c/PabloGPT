"""
Qdrant vector database manager for RAG support.

Manages embedding, storing, and searching file chunks in Qdrant.
"""

import os
import uuid
from typing import List, Dict, Any, Optional

try:
    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, VectorParams, PointStruct
    QDRANT_AVAILABLE = True
except ImportError:
    QDRANT_AVAILABLE = False

try:
    from sentence_transformers import SentenceTransformer
    EMBEDDINGS_AVAILABLE = True
except ImportError:
    EMBEDDINGS_AVAILABLE = False


class QdrantManager:
    """
    Manages Qdrant vector database for RAG functionality.
    
    Uses in-memory storage for session isolation and web compatibility.
    Each instance maintains its own isolated vector store in RAM.
    """
    
    def __init__(
        self,
        collection_name: str = "pablogpt_chunks",
        embeddings_model: str = "all-MiniLM-L6-v2"
    ):
        """
        Initialize Qdrant manager with in-memory storage.
        
        Args:
            collection_name: Name of the Qdrant collection
            embeddings_model: Sentence transformer model to use
        """
        if not QDRANT_AVAILABLE:
            raise ImportError("qdrant-client not installed. Run: pip install qdrant-client")
        if not EMBEDDINGS_AVAILABLE:
            raise ImportError("sentence-transformers not installed. Run: pip install sentence-transformers")
        
        self.collection_name = collection_name
        
        # Initialize Qdrant client with in-memory storage
        # Using ":memory:" ensures each instance has isolated session-based storage
        self.client = QdrantClient(path=":memory:")
        
        # Initialize embeddings model
        self.embeddings_model = SentenceTransformer(embeddings_model)
        self.embedding_dim = self.embeddings_model.get_sentence_embedding_dimension()
        
        # Create collection if doesn't exist
        self._ensure_collection()
    
    def _ensure_collection(self) -> None:
        """Create collection if it doesn't exist."""
        collections = self.client.get_collections().collections
        collection_names = [c.name for c in collections]
        
        if self.collection_name not in collection_names:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=self.embedding_dim,
                    distance=Distance.COSINE
                )
            )
    
    def _embed_text(self, text: str) -> List[float]:
        """
        Generate embedding for text.
        
        Args:
            text: Text to embed
        
        Returns:
            Embedding vector
        """
        embedding = self.embeddings_model.encode(text, convert_to_tensor=False)
        return embedding.tolist()
    
    def add_chunks(
        self,
        file_path: str,
        chunks: List[Dict[str, Any]]
    ) -> int:
        """
        Add chunks to the vector database.
        
        Args:
            file_path: Source file path (used as file_id)
            chunks: List of chunk dictionaries (from file_chunker)
        
        Returns:
            Number of chunks added
        """
        file_id = str(hash(file_path) % (10 ** 8))  # Create stable hash for file
        points = []
        
        for chunk in chunks:
            # Generate embedding for chunk text
            embedding = self._embed_text(chunk.get("text", ""))
            
            # Create point with metadata
            point_id = int(uuid.uuid4().int % (10 ** 10))
            
            payload = {
                "file_path": file_path,
                "file_id": file_id,
                "page_index": chunk.get("page_index", 0),
                "page_name": chunk.get("page_name", ""),
                "text": chunk.get("text", ""),
                "metadata": chunk.get("metadata", {})
            }
            
            point = PointStruct(
                id=point_id,
                vector=embedding,
                payload=payload
            )
            points.append(point)
        
        # Upsert points to collection
        self.client.upsert(
            collection_name=self.collection_name,
            points=points
        )
        
        return len(points)
    
    def search_chunks(
        self,
        query: str,
        file_path: Optional[str] = None,
        limit: int = 5,
        score_threshold: float = 0.3
    ) -> List[Dict[str, Any]]:
        """
        Search for relevant chunks.
        
        Args:
            query: Search query
            file_path: Optional file path to limit search to specific file
            limit: Maximum number of results to return
            score_threshold: Minimum similarity score (0-1)
        
        Returns:
            List of relevant chunks sorted by relevance
        """
        # Generate query embedding
        query_embedding = self._embed_text(query)
        
        # Search in Qdrant
        results = self.client.search(
            collection_name=self.collection_name,
            query_vector=query_embedding,
            query_filter=self._build_filter(file_path) if file_path else None,
            limit=limit + 10,  # Get extra results for filtering
            score_threshold=score_threshold
        )
        
        # Convert results to chunk format
        chunks = []
        for scored_point in results[:limit]:
            payload = scored_point.payload
            chunk = {
                "text": payload.get("text", ""),
                "page_index": payload.get("page_index", 0),
                "page_name": payload.get("page_name", ""),
                "metadata": payload.get("metadata", {}),
                "score": scored_point.score  # Similarity score
            }
            chunks.append(chunk)
        
        # Sort by page_index to maintain document order
        chunks.sort(key=lambda x: x["page_index"])
        
        return chunks
    
    def _build_filter(self, file_path: str) -> Dict[str, Any]:
        """Build Qdrant filter for file path."""
        return {
            "must": [
                {
                    "key": "file_path",
                    "match": {"value": file_path}
                }
            ]
        }
    
    def clear_file_chunks(self, file_path: str) -> int:
        """
        Remove all chunks for a specific file.
        
        Args:
            file_path: File path to clear
        
        Returns:
            Number of chunks deleted
        """
        deleted = self.client.delete(
            collection_name=self.collection_name,
            points_selector={
                "filter": self._build_filter(file_path)
            }
        )
        return deleted.deleted
    
    def clear_collection(self) -> None:
        """Delete entire collection."""
        self.client.delete_collection(collection_name=self.collection_name)
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """Get collection statistics."""
        try:
            collection_info = self.client.get_collection(self.collection_name)
            return {
                "collection_name": self.collection_name,
                "points_count": collection_info.points_count,
                "vectors_count": collection_info.vectors_count,
                "table_name": collection_info.config.wal.wal_capacity_mb if hasattr(collection_info.config, 'wal') else None
            }
        except Exception as e:
            return {"error": str(e)}


# Global manager instance
_manager = None


def get_manager(
    collection_name: str = "pablogpt_chunks",
    embeddings_model: str = "all-MiniLM-L6-v2"
) -> Optional[QdrantManager]:
    """
    Get or create global Qdrant manager instance.
    
    Args:
        collection_name: Qdrant collection name
        embeddings_model: Embedding model to use
    
    Returns:
        QdrantManager instance or None if dependencies not available
    """
    global _manager
    
    if not QDRANT_AVAILABLE or not EMBEDDINGS_AVAILABLE:
        return None
    
    if _manager is None:
        _manager = QdrantManager(
            collection_name=collection_name,
            embeddings_model=embeddings_model
        )
    
    return _manager

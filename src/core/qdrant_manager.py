"""
Qdrant vector database manager for the agentic chatbot.

This module handles operations with local Qdrant collections,
including searching and managing vector embeddings.
"""

import atexit
import os
import sys
import time
from typing import Any, Dict, List, Optional
from pathlib import Path
from threading import Lock

try:
    from qdrant_client import QdrantClient
    from qdrant_client.http import models
    from qdrant_client.models import Distance, VectorParams, PointStruct
    QDRANT_AVAILABLE = True
except ImportError:
    QDRANT_AVAILABLE = False


# Global connection pool
_connection_pool: Dict[str, 'QdrantManager'] = {}
_pool_lock = Lock()


class QdrantManager:
    """
    Manager for Qdrant vector database collections.
    
    Handles loading and searching local Qdrant collections stored in specified directories.
    Uses connection pooling to avoid locking issues.
    """
    
    def __init__(self, dbs_path: Optional[str] = None):
        """
        Initialize the Qdrant manager.
        
        Args:
            dbs_path: Path to the directory containing Qdrant collections.
                     Defaults to 'dbs' directory in project root.
        """
        if not QDRANT_AVAILABLE:
            raise ImportError(
                "qdrant-client is required for QdrantManager. "
                "Install it with `pip install qdrant-client`."
            )
        
        # Determine dbs path
        if dbs_path is None:
            # This should rarely happen since get_qdrant_manager() handles this
            # But fallback to project root if called directly
            project_root = Path(__file__).parent.parent.parent
            dbs_path = project_root / "dbs"
        else:
            dbs_path = Path(dbs_path)
        
        self.dbs_path = dbs_path
        
        # Don't create if it doesn't exist in bundled mode (data should already be there)
        if not self.dbs_path.exists() or Path(sys.executable).parent != self.dbs_path.parent:
            self.dbs_path.mkdir(parents=True, exist_ok=True)
        
        self.client = None
        self._initialize_client()
    
    def _initialize_client(self) -> None:
        """Initialize the Qdrant client for local storage with retry logic."""
        max_retries = 3
        retry_delay = 0.5
        
        for attempt in range(max_retries):
            try:
                self.client = QdrantClient(
                    path=str(self.dbs_path),
                    timeout=30,
                    prefer_grpc=False  # Use HTTP to avoid gRPC connection issues
                )
                return
            except Exception as e:
                if attempt < max_retries - 1:
                    time.sleep(retry_delay)
                    retry_delay *= 2  # Exponential backoff
                else:
                    raise RuntimeError(f"Failed to initialize Qdrant client after {max_retries} attempts: {e}")
    
    def get_available_collections(self) -> List[str]:
        """
        Get list of available collection names.
        
        Returns:
            List of collection names
        """
        if not self.client:
            return []
        
        try:
            collections = self.client.get_collections()
            return [c.name for c in collections.collections]
        except Exception as e:
            print(f"Error listing collections: {e}")
            return []
    
    def collection_exists(self, collection_name: str) -> bool:
        """
        Check if a collection exists.
        
        Args:
            collection_name: Name of the collection
            
        Returns:
            True if collection exists, False otherwise
        """
        if not self.client:
            return False
        
        try:
            self.client.get_collection(collection_name)
            return True
        except Exception:
            return False
    
    def search(
        self,
        collection_name: str,
        query_vector: List[float],
        limit: int = 5,
        score_threshold: Optional[float] = None,
        max_retries: int = 3
    ) -> List[Dict[str, Any]]:
        """
        Search for similar vectors in a collection with retry logic.
        
        Args:
            collection_name: Name of the collection to search
            query_vector: Query vector (embedding)
            limit: Maximum number of results to return
            score_threshold: Minimum similarity score (0-1)
            max_retries: Number of retries on lock errors
            
        Returns:
            List of search results with scores and payloads
        """
        if not self.client or not self.collection_exists(collection_name):
            return []
        
        # Retry logic for handling database locks
        retry_delay = 0.2
        last_error = None
        
        for attempt in range(max_retries):
            try:
                # Use query_points instead of search (API change in newer qdrant-client)
                results = self.client.query_points(
                    collection_name=collection_name,
                    query=query_vector,
                    limit=limit,
                    score_threshold=score_threshold
                )
                
                # Convert results to dict format
                search_results = []
                if hasattr(results, 'points'):
                    # Results is a QueryResponse object
                    for result in results.points:
                        search_results.append({
                            'id': result.id,
                            'score': result.score,
                            'payload': result.payload or {}
                        })
                else:
                    # Fallback for different response format
                    for result in results:
                        search_results.append({
                            'id': result.id,
                            'score': result.score,
                            'payload': result.payload or {}
                        })
                
                return search_results
            except Exception as e:
                last_error = e
                if attempt < max_retries - 1:
                    # Add exponential backoff for retries
                    time.sleep(retry_delay)
                    retry_delay *= 2
                else:
                    print(f"Error searching collection {collection_name} after {max_retries} attempts: {e}")
        
        return []
    
    def create_collection(
        self,
        collection_name: str,
        vector_size: int = 1536,  # Default for OpenAI embeddings
        distance: str = "cosine"
    ) -> bool:
        """
        Create a new collection.
        
        Args:
            collection_name: Name for the new collection
            vector_size: Dimension of vectors in this collection
            distance: Distance metric (cosine, euclid, dot)
            
        Returns:
            True if collection created successfully
        """
        if not self.client:
            return False
        
        if self.collection_exists(collection_name):
            print(f"Collection {collection_name} already exists")
            return False
        
        try:
            # Map distance metric
            distance_map = {
                "cosine": Distance.COSINE,
                "euclid": Distance.EUCLID,
                "dot": Distance.DOT,
            }
            
            distance_metric = distance_map.get(distance.lower(), Distance.COSINE)
            
            self.client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(
                    size=vector_size,
                    distance=distance_metric
                )
            )
            print(f"Created collection: {collection_name}")
            return True
        except Exception as e:
            print(f"Error creating collection {collection_name}: {e}")
            return False
    
    def add_points(
        self,
        collection_name: str,
        points: List[Dict[str, Any]]
    ) -> bool:
        """
        Add points (vectors) to a collection.
        
        Args:
            collection_name: Name of the collection
            points: List of points, each containing:
                   - 'id': unique identifier
                   - 'vector': embedding vector
                   - 'payload': metadata dict
                   
        Returns:
            True if points added successfully
        """
        if not self.client or not self.collection_exists(collection_name):
            return False
        
        try:
            qdrant_points = [
                PointStruct(
                    id=point['id'],
                    vector=point['vector'],
                    payload=point.get('payload', {})
                )
                for point in points
            ]
            
            self.client.upsert(
                collection_name=collection_name,
                points=qdrant_points
            )
            print(f"Added {len(points)} points to {collection_name}")
            return True
        except Exception as e:
            print(f"Error adding points to {collection_name}: {e}")
            return False
    
    def delete_collection(self, collection_name: str) -> bool:
        """
        Delete a collection.
        
        Args:
            collection_name: Name of the collection to delete
            
        Returns:
            True if collection deleted successfully
        """
        if not self.client or not self.collection_exists(collection_name):
            return False
        
        try:
            self.client.delete_collection(collection_name=collection_name)
            print(f"Deleted collection: {collection_name}")
            return True
        except Exception as e:
            print(f"Error deleting collection {collection_name}: {e}")
            return False


def get_qdrant_manager(dbs_path: Optional[str] = None) -> QdrantManager:
    """
    Get or create a Qdrant manager instance with connection pooling.
    
    This function implements a simple connection pool to avoid locking issues
    when multiple tools access the database in quick succession.
    
    Args:
        dbs_path: Path to the database directory (default: bundled or project 'dbs' folder)
        
    Returns:
        QdrantManager instance
    """
    # Determine cache key and path
    if dbs_path is None:
        # When running from a bundle, look for dbs next to the executable
        # When running from source, use project root
        exe_path = Path(sys.executable)
        exe_dir = exe_path.parent
        
        # Check if dbs exists next to executable (bundled mode)
        bundled_dbs = exe_dir / "dbs"
        if bundled_dbs.exists():
            dbs_path = str(bundled_dbs)
        else:
            # Development mode: use project root
            project_root = Path(__file__).parent.parent.parent
            dbs_path = str(project_root / "dbs")
    else:
        dbs_path = str(dbs_path)
    
    # Use thread-safe access to pool
    with _pool_lock:
        if dbs_path not in _connection_pool:
            _connection_pool[dbs_path] = QdrantManager(dbs_path)
        
        return _connection_pool[dbs_path]


def cleanup_qdrant_manager() -> None:
    """
    Clean up and close all pooled Qdrant connections.
    
    This function should be called when terminating the application to gracefully
    close all database connections and avoid Python shutdown errors.
    
    Call this in your CLI exit handler or shutdown hook.
    """
    global _connection_pool
    
    with _pool_lock:
        for dbs_path, manager in list(_connection_pool.items()):
            try:
                if manager and manager.client:
                    manager.client.close()
            except Exception:
                # Silently ignore errors during shutdown cleanup
                pass
        
        _connection_pool.clear()


# Register automatic cleanup on application exit
atexit.register(cleanup_qdrant_manager)

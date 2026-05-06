"""
Knowledge base search tool for the agentic chatbot.

This tool searches pre-existing vector collections in Qdrant
to retrieve relevant information from ESN UPC documentation.
"""

import os
import sys
from pathlib import Path
from typing import Any, Optional
from agent_types import ToolResult

# Add parent directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from core.qdrant_manager import QdrantManager, get_qdrant_manager

try:
    import yaml
    YAML_AVAILABLE = True
except ImportError:
    YAML_AVAILABLE = False

try:
    # Try using sentence-transformers for embeddings (works offline)
    from sentence_transformers import SentenceTransformer
    EMBEDDINGS_AVAILABLE = True
except ImportError:
    EMBEDDINGS_AVAILABLE = False

name = "search_knowledge"
description = "Search ESN UPC knowledge base collections for documentation, rules, and guidelines. Available collections are listed in the schema enum"
input_schema = {
    "type": "object",
    "properties": {
        "query": {
            "type": "string",
            "description": "The search query to find relevant information in the knowledge base"
        },
        "collection": {
            "type": "string",
            "description": "Specific collection to search in. Leave empty to search all available collections"
        },
        "limit": {
            "type": "integer",
            "description": "Maximum number of results to return per collection (default: 3)",
            "default": 3,
            "minimum": 1,
            "maximum": 10
        },
        "min_score": {
            "type": "number",
            "description": "Minimum similarity score threshold (0.0 to 1.0, default: 0.5)",
            "default": 0.2,
            "minimum": 0.0,
            "maximum": 1.0
        }
    },
    "required": ["query"]
}

# Global embeddings model (lazy-loaded)
_embeddings_model = None

def _load_embeddings_model():
    """Load sentence-transformers model for embeddings."""
    global _embeddings_model
    if _embeddings_model is None:
        if EMBEDDINGS_AVAILABLE:
            try:
                _embeddings_model = SentenceTransformer('all-MiniLM-L6-v2')
            except Exception as e:
                raise RuntimeError(f"Failed to load embeddings model: {e}")
    return _embeddings_model

def _get_query_embedding(query: str) -> Optional[list[float]]:
    """
    Convert query text to embedding vector.
    
    Args:
        query: Text to embed
        
    Returns:
        Embedding vector or None if embedding fails
    """
    try:
        model = _load_embeddings_model()
        embedding = model.encode(query, show_progress_bar=False).tolist()
        return embedding
    except Exception as e:
        return None

def _load_collections_config() -> dict:
    """
    Load collections configuration from YAML file.
    
    Returns:
        Dictionary with collections info
    """
    if not YAML_AVAILABLE:
        return {"collections": []}
    
    try:
        # Check for bundled version first
        exe_dir = Path(sys.executable).parent
        bundled_config = exe_dir / "collections_config.yaml"
        if bundled_config.exists():
            config_path = bundled_config
        else:
            # Fall back to project root
            config_path = Path(__file__).parent.parent.parent / "collections_config.yaml"
        
        if config_path.exists():
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
                return config if config else {"collections": []}
        else:
            return {"collections": []}
    except Exception as e:
        print(f"Error loading collections config: {e}")
        return {"collections": []}

def execute(args: dict[str, Any]) -> ToolResult:
    """
    Execute the knowledge base search.
    
    Args:
        args: Dictionary with 'query', 'collection' (optional), 'limit', and 'min_score'
        
    Returns:
        ToolResult with search results
    """
    query = args.get("query", "").strip()
    collection = args.get("collection", "").strip()
    limit = args.get("limit", 3)
    min_score = args.get("min_score", 0.5)
    
    if not query:
        return ToolResult(
            content="Error: Query cannot be empty"
        )
    
    # Check prerequisites
    if not EMBEDDINGS_AVAILABLE:
        return ToolResult(
            content="Error: sentence-transformers not installed. Install with: pip install sentence-transformers"
        )
    
    if not YAML_AVAILABLE:
        return ToolResult(
            content="Error: PyYAML not installed. Install with: pip install pyyaml"
        )
    
    try:
        # Use pooled Qdrant manager to avoid locking issues
        qdrant = get_qdrant_manager()
        
        # Get query embedding
        query_embedding = _get_query_embedding(query)
        if not query_embedding:
            return ToolResult(
                content=f"Error: Failed to generate embedding for query"
            )
        
        # Load collections config
        config = _load_collections_config()
        available_collections_info = {c['name']: c for c in config.get('collections', [])}
        
        # Get collections to search
        if collection:
            # Search specific collection
            if not qdrant.collection_exists(collection):
                available = qdrant.get_available_collections()
                return ToolResult(
                    content=f"Error: Collection '{collection}' not found. Available collections: {', '.join(available) if available else 'None'}"
                )
            collections_to_search = [collection]
        else:
            # Search all available collections
            collections_to_search = qdrant.get_available_collections()
            if not collections_to_search:
                return ToolResult(
                    content="Error: No collections available in knowledge base. Use admin script to create collections."
                )
        
        # Search each collection
        all_results = {}
        for coll_name in collections_to_search:
            search_results = qdrant.search(
                coll_name,
                query_embedding,
                limit=limit,
                score_threshold=min_score
            )
            
            if search_results:
                # Get collection description from config
                coll_info = available_collections_info.get(coll_name, {})
                coll_desc = coll_info.get('description', 'Unknown collection')
                
                all_results[coll_name] = {
                    'description': coll_desc,
                    'results': search_results,
                    'result_count': len(search_results)
                }
        
        if not all_results:
            return ToolResult(
                content=f"No results found for query: '{query}' (min_score: {min_score})"
            )
        
        # Format results
        formatted_results = []
        for coll_name, coll_results in all_results.items():
            formatted_results.append(f"\n**{coll_name}** - {coll_results['description']}")
            for i, result in enumerate(coll_results['results'], 1):
                score = result.get('score', 0)
                payload = result.get('payload', {})
                content = payload.get('text', payload.get('content', str(payload)))
                
                # Truncate long content
                if len(content) > 500:
                    content = content[:500] + "..."
                
                formatted_results.append(f"\n  {i}. (score: {score:.2f})")
                formatted_results.append(f"     {content}")
        
        full_message = f"Found {sum(c['result_count'] for c in all_results.values())} results for query: '{query}'\n" + "\n".join(formatted_results)
        
        return ToolResult(
            content=full_message
        )
        
    except Exception as e:
        return ToolResult(
            content=f"Error searching knowledge base: {str(e)}"
        )

def get_tool_definition() -> dict[str, Any]:
    """
    Get the dynamic tool definition with available collections.
    
    This function is called by the tool_manager to get the current tool schema
    with the list of available collections as an enum in the collection parameter.
    
    Returns:
        Dictionary with tool name, description, and dynamic input_schema
    """
    try:
        # Get available collections from Qdrant
        from core.qdrant_manager import get_qdrant_manager
        qdrant = get_qdrant_manager()
        available_collections = qdrant.get_available_collections()
        
        # Get collection descriptions from config
        config = _load_collections_config()
        available_collections_info = {c['name']: c for c in config.get('collections', [])}
        
        # Build schema with enum of collections
        schema = {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query to find relevant information in the knowledge base"
                },
                "collection": {
                    "type": "string",
                    "description": "Specific collection to search in. Leave empty to search all available collections",
                    "enum": available_collections if available_collections else [],
                    "examples": [c for c in available_collections[:2]] if available_collections else []
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of results to return per collection (default: 3)",
                    "default": 3,
                    "minimum": 1,
                    "maximum": 10
                },
                "min_score": {
                    "type": "number",
                    "description": "Minimum similarity score threshold (0.0 to 1.0, default: 0.5)",
                    "default": 0.5,
                    "minimum": 0.0,
                    "maximum": 1.0
                }
            },
            "required": ["query"]
        }
        
        # Add collection descriptions as help text
        if available_collections and available_collections_info:
            collection_info_text = "\n\n**Available Collections:**\n"
            for coll_name in available_collections:
                coll_info = available_collections_info.get(coll_name, {})
                coll_desc = coll_info.get('description', 'No description')
                collection_info_text += f"- **{coll_name}**: {coll_desc}\n"
            
            # Add to description if we have collections
            description_with_collections = description + collection_info_text
        else:
            description_with_collections = description + "\n\n**No collections available** - use admin scripts to create collections"
        
        return {
            "name": name,
            "description": description_with_collections,
            "input_schema": schema
        }
    except Exception as e:
        # Fallback to static schema if dynamic loading fails
        return {
            "name": name,
            "description": description,
            "input_schema": input_schema
        }


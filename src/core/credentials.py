"""
Credentials management for PabloGPT.

This module manages hardcoded credentials for bundled deployments.
For development, use environment variables instead.

IMPORTANT: Do not commit real tokens to git. The placeholder value below
should be used in version control. The build script will temporarily replace
it with the real token during compilation.
"""

# AWS Bedrock Bearer Token
# In development: Use environment variable AWS_BEARER_TOKEN_BEDROCK
# In bundled builds: This placeholder is replaced with the real token during compilation
AWS_BEDROCK_TOKEN = "example"


def get_bedrock_token() -> str:
    """
    Get AWS Bedrock bearer token.
    
    Checks in this order:
    1. Environment variable AWS_BEARER_TOKEN_BEDROCK (development) - only if non-empty
    2. Hardcoded token (bundled builds)
    
    Returns:
        Bearer token string or None if not configured
    """
    import os
    
    # Try environment variable first (development), but only if it's not empty
    token = os.getenv("AWS_BEARER_TOKEN_BEDROCK", "").strip()
    if token:
        return token
    
    # Fall back to hardcoded token (bundled builds)
    if AWS_BEDROCK_TOKEN and not AWS_BEDROCK_TOKEN.startswith("{{"):
        return AWS_BEDROCK_TOKEN
    
    return None

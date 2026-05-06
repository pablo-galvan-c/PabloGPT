"""
User memory management module for PabloGPT.

Manages a persistent user profile stored in the home directory that tracks
relevant information about the user (role, activities, committees, etc.)
which is included in the system prompt to provide context to Claude.
"""

from pathlib import Path
from typing import List
from datetime import datetime


class UserMemory:
    """
    Manages user profile memories stored in markdown format.
    
    Stores information about the user like their position, committees,
    activities organized, etc. This information is automatically
    included in the system prompt for better context awareness.
    """
    
    MEMORY_FILE = Path.home() / ".pablogpt" / ".pablogpt_memory.md"
    
    # Categories of memories that Claude should actively explore
    EXPLORATION_HINTS = {
        "role": "What is your position or role in ESN UPC? (e.g., Board member, volunteer, committee chair, etc.)",
        "status": "Are you a member or collaborator of ESN UPC?",
        "committees": "Which committees or teams are you involved with?",
        "activities": "Which activities or events have you organized or participated in?",
        "nickname": "Do you have a nickname that people use within ESN?",
        "expertise": "What areas are you most knowledgeable or experienced in?"
    }
    
    @classmethod
    def initialize(cls) -> None:
        """Create memory file if it doesn't exist."""
        if not cls.MEMORY_FILE.exists():
            cls.MEMORY_FILE.parent.mkdir(parents=True, exist_ok=True)
            cls.MEMORY_FILE.write_text(
                "# PabloGPT User Memory\n\n"
                "This file stores relevant information about you to provide context to PabloGPT.\n"
                "It is automatically updated when you share information with Claude.\n\n"
            )
    
    @classmethod
    def get_memories(cls) -> str:
        """
        Read all stored memories.
        
        Returns:
            Formatted memory content as string
        """
        if not cls.MEMORY_FILE.exists():
            return ""
        
        return cls.MEMORY_FILE.read_text()
    
    @classmethod
    def get_memory_sections(cls) -> dict[str, List[str]]:
        """
        Parse memories into categorized sections.
        
        Returns:
            Dictionary with category names as keys and list of memories as values
        """
        content = cls.get_memories()
        sections = {}
        
        if not content:
            return sections
        
        current_section = None
        lines = content.split('\n')
        
        for line in lines:
            # Check for section headers (level 2 or 3)
            if line.startswith('## ') or line.startswith('### '):
                current_section = line.lstrip('#').strip()
                sections[current_section] = []
            elif current_section and line.startswith('- '):
                # Add memory item
                memory_text = line[2:].strip()
                if memory_text:
                    sections[current_section].append(memory_text)
        
        return sections
    
    @classmethod
    def memory_exists(cls, memory_text: str) -> bool:
        """
        Check if a memory already exists to avoid duplicates.
        
        Args:
            memory_text: The memory text to check
            
        Returns:
            True if memory already exists
        """
        content = cls.get_memories()
        # Normalize for comparison (lowercase, stripped)
        normalized_memory = memory_text.strip().lower()
        
        for line in content.split('\n'):
            if line.startswith('- '):
                normalized_line = line[2:].strip().lower()
                # Check for fuzzy matching (at least 80% similar)
                if cls._similarity(normalized_line, normalized_memory) > 0.8:
                    return True
        
        return False
    
    @classmethod
    def _similarity(cls, s1: str, s2: str) -> float:
        """
        Calculate simple string similarity (0.0 to 1.0).
        
        Uses ratio of matching characters to total characters.
        """
        if not s1 or not s2:
            return 1.0 if s1 == s2 else 0.0
        
        matches = sum(1 for c1, c2 in zip(s1, s2) if c1 == c2)
        return matches / max(len(s1), len(s2))
    
    @classmethod
    def add_memory(cls, memory_text: str, category: str = "General") -> bool:
        """
        Add a new memory to the file.
        
        Args:
            memory_text: The memory to store
            category: The category/section for this memory (default: "General")
            
        Returns:
            True if memory was added, False if it was a duplicate
        """
        # Check for duplicates
        if cls.memory_exists(memory_text):
            return False
        
        # Initialize if needed
        if not cls.MEMORY_FILE.exists():
            cls.initialize()
        
        # Read current content
        content = cls.get_memories()
        
        # Check if category section exists
        section_header = f"## {category}"
        if section_header not in content:
            # Add new section
            content += f"\n{section_header}\n\n"
        
        # Add memory with timestamp
        memory_entry = f"- {memory_text}\n"
        
        # Insert after the appropriate section header
        lines = content.split('\n')
        insert_index = None
        
        for i, line in enumerate(lines):
            if line == section_header:
                # Find the next non-empty line or section
                insert_index = i + 1
                # Skip blank lines
                while insert_index < len(lines) and not lines[insert_index].strip():
                    insert_index += 1
                break
        
        if insert_index is not None:
            lines.insert(insert_index, memory_entry)
            content = '\n'.join(lines)
        else:
            # Fallback: just append to end
            content += memory_entry
        
        # Add update timestamp
        content = content.replace(
            "# PabloGPT User Memory\n",
            f"# PabloGPT User Memory\n\n*Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*\n"
        )
        
        # Write back
        cls.MEMORY_FILE.write_text(content)
        return True
    
    @classmethod
    def get_summary_for_system_prompt(cls) -> str:
        """
        Get a formatted summary of memories for inclusion in system prompt.
        
        Returns:
            Formatted string suitable for inclusion in system prompt
        """
        sections = cls.get_memory_sections()
        
        if not sections:
            return ""
        
        summary = "\n## About This User\n"
        for section, memories in sorted(sections.items()):
            if section in ["PabloGPT User Memory", "# PabloGPT User Memory"]:
                continue  # Skip file header
            
            if memories:
                summary += f"\n**{section}:**\n"
                for memory in memories:
                    summary += f"- {memory}\n"
        
        return summary if len(summary) > 20 else ""

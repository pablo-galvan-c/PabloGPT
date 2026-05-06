"""
Report writer tool for the agentic chatbot.

This tool generates activity reports for ESN UPC Barcelona by filling in
the official report template (templates/Report.docx) with user-provided data.
Outputs a filled .docx file to the output/ folder in the project root.
"""

import os
import sys
import re
from pathlib import Path
from typing import Any
from agent_types import ToolResult

# Add tools directory to path for local imports
sys.path.insert(0, os.path.dirname(__file__))


# Try to import python-docx
try:
    from docx import Document
    DOCX_AVAILABLE = True
except ImportError:
    DOCX_AVAILABLE = False


name = "report_writer"
description = (
    "Generate a filled activity report (.docx) for ESN UPC Barcelona using the official "
    "report template. Provide activity details and the tool will produce a ready-to-use "
    "report file saved to the output/ folder. The report should be in Spanish."
)
input_schema = {
    "type": "object",
    "properties": {
        # --- INFORMACIÓN BÁSICA ---
        "titulo_actividad": {
            "type": "string",
            "description": "Name/title of the activity [Title]"
        },
        "fecha": {
            "type": "string",
            "description": "Date of the activity, e.g. '15/04/2025' [Date]"
        },
        "lugar": {
            "type": "string",
            "description": "Location / venue of the activity [Location]",
            "default": ""
        },
        "descripcion": {
            "type": "string",
            "description": "Short description of the activity [Brief description]",
            "default": ""
        },
        "fee_erasmus": {
            "type": "string",
            "description": "Fee charged to Erasmus students, e.g. '5' or '0' (number only, € is added by template) [Fee]",
            "default": "0"
        },
        "num_erasmus": {
            "type": "string",
            "description": "Number of Erasmus participants [Number of Erasmus]",
            "default": ""
        },
        "num_coordis": {
            "type": "string",
            "description": "Number of coordinator/OC participants [Organizers]",
            "default": ""
        },
        "planning": {
            "type": "string",
            "description": "Approximate schedule / list of meeting points [List of meeting points]",
            "default": ""
        },
        "autor": {
            "type": "string",
            "description": "Name of the person writing the report [Person writing report]"
        },
        "cargo_autor": {
            "type": "string",
            "description": "Role of the report author in the event [Head/OC]",
            "enum": ["OC", "Head"],
            "default": "Head"
        },
        # --- INFORMACIÓN PRÁCTICA ---
        "link_drive": {
            "type": "string",
            "description": "Link to the Google Drive folder for the activity [Google Drive folder link]",
            "default": ""
        },
        "texto_amp": {
            "type": "string",
            "description": "AMP publication text used to promote the activity [En la carpeta de la actividad/Text]",
            "default": ""
        },
        "coste_total": {
            "type": "string",
            "description": "Total cost of the activity, e.g. '120' (number only, € is added by template) [Cost]",
            "default": ""
        },
        "link_presupuesto": {
            "type": "string",
            "description": "Link to the budget document [Link to budget]",
            "default": "-"
        },
        "materiales": {
            "type": "string",
            "description": "Materials used or needed for the activity [Materials]",
            "default": "-"
        },
        "contactos": {
            "type": "string",
            "description": "Relevant contacts (venues, suppliers, etc.) [Contacts of interest]",
            "default": "-"
        },
        # --- VALORACIÓN ---
        "aspectos_positivos": {
            "type": "string",
            "description": "Positive highlights of the activity [Positives]",
            "default": ""
        },
        "aspectos_mejorar": {
            "type": "string",
            "description": "Areas for improvement [Negatives]",
            "default": ""
        },
        "info_importante": {
            "type": "string",
            "description": "Important notes for future reference [Important info]",
            "default": ""
        },
        # --- OUTPUT ---
        "output_filename": {
            "type": "string",
            "description": "Output filename without extension (default: auto-generated from activity title and date)",
            "default": ""
        }
    },
    "required": ["titulo_actividad", "fecha", "autor"]
}


# Paths - handle both development and compiled contexts
_TOOLS_DIR   = Path(__file__).resolve().parent   # src/tools

# Try to find templates folder (works in both dev and compiled contexts)
_possible_paths = [
    _TOOLS_DIR.parent.parent / "templates" / "Report.docx",     # Development: src/tools -> src -> project root
    Path(sys.executable).parent / "templates" / "Report.docx",   # Compiled: exe parent is PabloGPT/ folder
    Path(sys.executable).parent / "_internal" / "templates" / "Report.docx",  # PyInstaller one-dir mode
    Path.cwd() / "templates" / "Report.docx",                   # Current working directory
]

_TEMPLATE_PATH = None
for path in _possible_paths:
    if path.exists():
        _TEMPLATE_PATH = path
        break

# If no template found, use development path as fallback (for error message clarity)
if _TEMPLATE_PATH is None:
    _TEMPLATE_PATH = _TOOLS_DIR.parent.parent / "templates" / "Report.docx"

_OUTPUT_DIR = Path.cwd() / "output"  # Output to current working directory


def _build_replacements(args: dict[str, Any]) -> dict[str, str]:
    """Map tool arguments to the named placeholder strings in the template."""
    return {
        "[Title]":                          args.get("titulo_actividad", "").strip(),
        "[Date]":                           args.get("fecha", "").strip(),
        "[Location]":                       args.get("lugar", "").strip(),
        "[Brief description]":              args.get("descripcion", "").strip(),
        "[Fee]":                            args.get("fee_erasmus", "0").strip(),
        "[Number of Erasmus]":              args.get("num_erasmus", "").strip(),
        "[Organizers]":                     args.get("num_coordis", "").strip(),
        "[List of meeting points]":         args.get("planning", "").strip(),
        "[Person writing report]":          args.get("autor", "").strip(),
        "[Head/OC]":                        args.get("cargo_autor", "OC").strip(),
        "[Google Drive folder link]":       args.get("link_drive", "").strip(),
        "[En la carpeta de la actividad/Text]": args.get("texto_amp", "").strip(),
        "[Cost]":                           args.get("coste_total", "").strip(),
        "[Link to budget]":                 args.get("link_presupuesto", "").strip(),
        "[Materials]":                      args.get("materiales", "").strip(),
        "[Contacts of interest]":           args.get("contactos", "").strip(),
        "[Positives]":                      args.get("aspectos_positivos", "").strip(),
        "[Negatives]":                      args.get("aspectos_mejorar", "").strip(),
        "[Important info]":                 args.get("info_importante", "").strip(),
    }


def _replace_in_paragraph(paragraph, replacements: dict[str, str]) -> None:
    """
    Replace all placeholders in a paragraph.
    Handles cases where a placeholder is split across multiple XML runs.
    """
    # Fast path: try each run individually
    for run in paragraph.runs:
        for placeholder, value in replacements.items():
            if placeholder in run.text:
                run.text = run.text.replace(placeholder, value)

    # Slow path: rebuild full text and rewrite into first run if any placeholder
    # was split across run boundaries
    full_text = "".join(run.text for run in paragraph.runs)
    modified = full_text
    for placeholder, value in replacements.items():
        modified = modified.replace(placeholder, value)

    if modified != full_text and paragraph.runs:
        paragraph.runs[0].text = modified
        for run in paragraph.runs[1:]:
            run.text = ""


def _fill_template(template_path: Path, replacements: dict[str, str]) -> Document:
    """Load the template and substitute all placeholders throughout the document."""
    doc = Document(str(template_path))

    for paragraph in doc.paragraphs:
        _replace_in_paragraph(paragraph, replacements)

    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                for paragraph in cell.paragraphs:
                    _replace_in_paragraph(paragraph, replacements)

    return doc


def _sanitize_filename(name: str) -> str:
    """Remove characters that are unsafe in filenames."""
    return re.sub(r'[\\/*?:"<>|]', "_", name).strip()


def execute(arguments: dict[str, Any]) -> ToolResult:
    """
    Fill the ESN UPC report template with user-provided activity data
    and save the resulting .docx file to <project_root>/output/.
    """
    if not DOCX_AVAILABLE:
        return ToolResult(
            content="Error: python-docx is required. Install with: pip install python-docx",
            thinking="python-docx library not available"
        )

    titulo = arguments.get("titulo_actividad", "").strip()
    fecha  = arguments.get("fecha", "").strip()
    autor  = arguments.get("autor", "").strip()
    thinking = f"Generating report for activity '{titulo}' on {fecha}"

    # --- Determine output filename ---
    output_filename = arguments.get("output_filename", "").strip()
    if not output_filename:
        safe_title = _sanitize_filename(titulo)
        safe_date  = fecha.replace("/", "-")
        output_filename = f"Report_{safe_title}_{safe_date}"
    output_path = _OUTPUT_DIR / f"{output_filename}.docx"

    try:
        # --- Verify template exists ---
        if not _TEMPLATE_PATH.exists():
            return ToolResult(
                content=f"Error: Report template not found at {_TEMPLATE_PATH}",
                thinking=thinking
            )

        # --- Build replacements and fill template ---
        replacements = _build_replacements(arguments)
        doc = _fill_template(_TEMPLATE_PATH, replacements)

        # --- Create output directory if it doesn't exist ---
        _OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        # --- Save document ---
        doc.save(str(output_path))

        result = (
            f"Report generated successfully.\n"
            f"File: {output_path}\n\n"
            f"Activity: {titulo}\n"
            f"Date:     {fecha}\n"
            f"Author:   {autor} ({arguments.get('cargo_autor', 'OC')})\n"
            f"Template: {_TEMPLATE_PATH}"
        )
        return ToolResult(content=result, thinking=f"Report saved to {output_path}")

    except PermissionError:
        return ToolResult(
            content=f"Error: Permission denied writing to {output_path}",
            thinking=thinking
        )
    except Exception as e:
        return ToolResult(
            content=f"Error generating report: {str(e)}",
            thinking=thinking
        )
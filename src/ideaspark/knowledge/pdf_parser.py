"""PDF parsing module for extracting content from research papers."""

import logging
import re
from pathlib import Path
from typing import Optional

import httpx

logger = logging.getLogger(__name__)


def normalize_arxiv_url(url: str) -> str:
    """Normalize arXiv URLs to canonical HTTPS PDF format.

    Handles:
    - http:// -> https://
    - arxiv.org/abs/ -> arxiv.org/pdf/
    - Ensures .pdf suffix for PDF download URLs

    Args:
        url: Any arXiv URL

    Returns:
        Normalized HTTPS PDF URL
    """
    if not url or "arxiv.org" not in url:
        return url

    # Force HTTPS
    url = url.replace("http://arxiv.org", "https://arxiv.org")

    # Convert abs page to PDF download URL
    if "arxiv.org/abs/" in url:
        arxiv_id = url.split("arxiv.org/abs/")[-1].strip("/")
        url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
    elif "arxiv.org/pdf/" in url and not url.endswith(".pdf"):
        url = url + ".pdf"

    return url


class PDFParser:
    """Parse PDF papers to extract key sections using PyMuPDF."""
    
    # Common section headers in academic papers
    SECTION_PATTERNS = [
        r"(?i)^abstract",
        r"(?i)^introduction",
        r"(?i)^related\s+work",
        r"(?i)^method(?:ology)?",
        r"(?i)^proposed\s+method",
        r"(?i)^experiment(?:s|al)?",
        r"(?i)^result(?:s)?",
        r"(?i)^discussion",
        r"(?i)^conclusion(?:s)?",
        r"(?i)^acknowledg(?:e)?ment(?:s)?",
        r"(?i)^references",
    ]
    
    def extract_sections(self, pdf_path: Path) -> dict[str, str]:
        """
        Extract key sections from a PDF paper.
        
        Focuses on Abstract and Conclusion for idea generation context.
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            Dict mapping section names to text content
        """
        try:
            import fitz  # PyMuPDF
        except ImportError:
            logger.error("PyMuPDF (fitz) not installed. Run: pip install pymupdf")
            return {}
        
        if not pdf_path.exists():
            logger.warning(f"PDF file not found: {pdf_path}")
            return {}
        
        try:
            doc = fitz.open(str(pdf_path))
            full_text = ""
            for page in doc:
                full_text += page.get_text() + "\n"
            doc.close()
        except Exception as e:
            logger.error(f"Failed to read PDF {pdf_path}: {e}")
            return {}
        
        sections = self._split_into_sections(full_text)
        
        # Always try to extract abstract even if section splitting fails
        if "abstract" not in sections:
            abstract = self._extract_abstract_fallback(full_text)
            if abstract:
                sections["abstract"] = abstract
        
        logger.info(f"Extracted {len(sections)} sections from {pdf_path.name}")
        return sections
    
    def extract_text(self, pdf_path: Path) -> str:
        """
        Extract full text from a PDF.
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            Full text content
        """
        try:
            import fitz
        except ImportError:
            logger.error("PyMuPDF (fitz) not installed.")
            return ""
        
        if not pdf_path.exists():
            return ""
        
        try:
            doc = fitz.open(str(pdf_path))
            text = ""
            for page in doc:
                text += page.get_text() + "\n"
            doc.close()
            return text.strip()
        except Exception as e:
            logger.error(f"Failed to extract text from {pdf_path}: {e}")
            return ""
    
    def download_arxiv_pdf(self, url: str, save_dir: Path) -> Optional[Path]:
        """
        Download a PDF from arXiv.

        Args:
            url: arXiv URL (abs or pdf, http or https)
            save_dir: Directory to save the downloaded PDF

        Returns:
            Path to downloaded PDF, or None on failure
        """
        # Normalize URL first (http->https, abs->pdf)
        url = normalize_arxiv_url(url)

        # Validate it's an arXiv PDF URL after normalization
        if "arxiv.org/pdf/" not in url:
            logger.warning(f"Not a recognized arXiv URL: {url}")
            return None

        # Extract filename from arxiv ID
        arxiv_id = url.split("/pdf/")[-1].replace(".pdf", "").replace("/", "_")
        save_path = save_dir / f"{arxiv_id}.pdf"
        
        if save_path.exists():
            logger.info(f"PDF already exists: {save_path}")
            return save_path
        
        save_dir.mkdir(parents=True, exist_ok=True)
        
        try:
            with httpx.Client(timeout=60.0, follow_redirects=True) as client:
                response = client.get(url)
                response.raise_for_status()
                
                save_path.write_bytes(response.content)
                logger.info(f"Downloaded PDF to: {save_path}")
                return save_path
                
        except Exception as e:
            logger.error(f"Failed to download PDF from {url}: {e}")
            return None
    
    def parse_multiple(self, pdf_paths: list[Path]) -> list[dict]:
        """
        Parse multiple PDFs and return structured results.
        
        Args:
            pdf_paths: List of PDF file paths
            
        Returns:
            List of dicts with 'path', 'sections', 'abstract', 'conclusion'
        """
        results = []
        for path in pdf_paths:
            path = Path(path)
            sections = self.extract_sections(path)
            results.append({
                "path": str(path),
                "filename": path.name,
                "sections": sections,
                "abstract": sections.get("abstract", ""),
                "conclusion": sections.get("conclusion", sections.get("conclusions", "")),
            })
        return results
    
    def _split_into_sections(self, text: str) -> dict[str, str]:
        """Split full text into sections based on headings."""
        sections = {}
        lines = text.split("\n")
        
        current_section = None
        current_content = []
        
        for line in lines:
            stripped = line.strip()
            if not stripped:
                if current_section:
                    current_content.append("")
                continue
            
            # Check if this line is a section header
            matched_section = None
            for pattern in self.SECTION_PATTERNS:
                if re.match(pattern, stripped):
                    # Clean up section name
                    matched_section = re.sub(r"[^a-zA-Z\s]", "", stripped).strip().lower()
                    break
            
            if matched_section:
                # Save previous section
                if current_section and current_content:
                    content = "\n".join(current_content).strip()
                    if content:
                        sections[current_section] = content
                
                current_section = matched_section
                current_content = []
            elif current_section:
                current_content.append(stripped)
        
        # Save last section
        if current_section and current_content:
            content = "\n".join(current_content).strip()
            if content:
                sections[current_section] = content
        
        return sections
    
    def _extract_abstract_fallback(self, text: str) -> str:
        """Try to extract abstract using pattern matching."""
        # Common patterns for abstract
        patterns = [
            r"(?i)abstract[:\s]*\n(.*?)(?=\n\s*(?:introduction|keywords|index terms|1\.))",
            r"(?i)abstract[:\s]*(.*?)(?=\n\s*\n\s*\n)",
        ]
        
        for pattern in patterns:
            match = re.search(pattern, text, re.DOTALL)
            if match:
                abstract = match.group(1).strip()
                if len(abstract) > 50:  # Reasonable abstract length
                    return abstract
        
        return ""

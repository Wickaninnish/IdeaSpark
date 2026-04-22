"""Reference manager for systematic literature management and citation support."""

import json
import logging
from pathlib import Path
from typing import Optional

from ideaspark.config.settings import get_settings
from ideaspark.models import Paper

logger = logging.getLogger(__name__)


class ReferenceManager:
    """Manages references for paper writing, including BibTeX generation and citation tracking."""
    
    def __init__(self, references_dir: Optional[Path] = None):
        settings = get_settings()
        self.references_dir = references_dir or settings.data_dir / "references"
        self.references_dir.mkdir(parents=True, exist_ok=True)
        self._papers: dict[str, Paper] = {}  # paper_id -> Paper
        self._cited_keys: set[str] = set()   # citation keys used in the paper
        self._load_existing()
    
    def _load_existing(self):
        """Load existing references from disk."""
        refs_file = self.references_dir / "references.json"
        if refs_file.exists():
            try:
                with open(refs_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                for entry in data.get("papers", []):
                    paper = Paper(
                        paper_id=entry["paper_id"],
                        title=entry["title"],
                        authors=entry.get("authors", []),
                        abstract=entry.get("abstract", ""),
                        venue=entry.get("venue", ""),
                        year=entry.get("year", 0),
                        citation_count=entry.get("citation_count", 0),
                        url=entry.get("url", ""),
                        pdf_url=entry.get("pdf_url"),
                        tldr=entry.get("tldr"),
                    )
                    self._papers[paper.paper_id] = paper
                self._cited_keys = set(data.get("cited_keys", []))
                logger.info(f"Loaded {len(self._papers)} existing references")
            except Exception as e:
                logger.warning(f"Failed to load references: {e}")
    
    def add_paper(self, paper: Paper) -> str:
        """Add a paper to the reference manager. Returns the citation key."""
        if paper.paper_id not in self._papers:
            self._papers[paper.paper_id] = paper
            self._save()
            logger.info(f"Added reference: {paper.citation_key} - {paper.title[:50]}")
        return paper.citation_key
    
    def add_papers(self, papers: list[Paper]) -> list[str]:
        """Add multiple papers. Returns list of citation keys."""
        keys = []
        for paper in papers:
            keys.append(self.add_paper(paper))
        return keys
    
    def add_from_search_results(self, search_results: list[dict]) -> list[str]:
        """Add papers from vector store search results (dict format)."""
        keys = []
        for result in search_results:
            metadata = result.get("metadata", {})
            paper = Paper(
                paper_id=result.get("paper_id", ""),
                title=metadata.get("title", ""),
                authors=[],  # Not always available in search results
                abstract="",
                venue=metadata.get("venue", ""),
                year=metadata.get("year", 0),
                citation_count=metadata.get("citation_count", 0),
                url=metadata.get("url", ""),
            )
            if paper.paper_id:
                keys.append(self.add_paper(paper))
        return keys
    
    def mark_cited(self, citation_key: str):
        """Mark a reference as cited in the paper."""
        self._cited_keys.add(citation_key)
        self._save()
    
    def get_paper_by_key(self, citation_key: str) -> Optional[Paper]:
        """Get a paper by its citation key."""
        for paper in self._papers.values():
            if paper.citation_key == citation_key:
                return paper
        return None
    
    def get_all_papers(self) -> list[Paper]:
        """Get all managed papers."""
        return list(self._papers.values())
    
    def get_cited_papers(self) -> list[Paper]:
        """Get only the papers that have been marked as cited."""
        cited = []
        for paper in self._papers.values():
            if paper.citation_key in self._cited_keys:
                cited.append(paper)
        return cited
    
    def generate_bibtex(self, cited_only: bool = False) -> str:
        """Generate BibTeX for all or cited-only papers."""
        papers = self.get_cited_papers() if cited_only else self.get_all_papers()
        entries = []
        seen_keys = set()
        for paper in papers:
            key = paper.citation_key
            if key not in seen_keys:
                seen_keys.add(key)
                entries.append(paper.to_bibtex())
        return "\n\n".join(entries)
    
    def format_references(self, style: str = "ieee") -> list[dict]:
        """Format references for display.
        
        Returns list of dicts with: citation_key, formatted_text, paper_id, year, venue
        """
        refs = []
        for paper in sorted(self._papers.values(), key=lambda p: (p.year, p.title)):
            authors = ", ".join(paper.authors[:3])
            if len(paper.authors) > 3:
                authors += " et al."
            
            if style == "ieee":
                formatted = f'{authors}, "{paper.title}," {paper.venue}, {paper.year}.'
            else:
                formatted = f'{authors}. {paper.title}. {paper.venue}, {paper.year}.'
            
            refs.append({
                "citation_key": paper.citation_key,
                "formatted_text": formatted,
                "paper_id": paper.paper_id,
                "title": paper.title,
                "authors": paper.authors,
                "year": paper.year,
                "venue": paper.venue,
                "url": paper.url,
                "is_cited": paper.citation_key in self._cited_keys,
            })
        return refs
    
    def get_stats(self) -> dict:
        """Get reference statistics."""
        return {
            "total_references": len(self._papers),
            "cited_count": len(self._cited_keys),
            "venues": list(set(p.venue for p in self._papers.values() if p.venue)),
            "year_range": (
                min((p.year for p in self._papers.values()), default=0),
                max((p.year for p in self._papers.values()), default=0),
            ),
        }
    
    def _save(self):
        """Save references to disk."""
        refs_file = self.references_dir / "references.json"
        data = {
            "papers": [
                {
                    "paper_id": p.paper_id,
                    "title": p.title,
                    "authors": p.authors,
                    "abstract": p.abstract,
                    "venue": p.venue,
                    "year": p.year,
                    "citation_count": p.citation_count,
                    "url": p.url,
                    "pdf_url": p.pdf_url,
                    "tldr": p.tldr,
                    "citation_key": p.citation_key,
                }
                for p in self._papers.values()
            ],
            "cited_keys": list(self._cited_keys),
        }
        with open(refs_file, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    
    def save_bibtex_file(self, output_dir: Path, filename: str = "references.bib") -> Path:
        """Save BibTeX file to the given directory."""
        bibtex = self.generate_bibtex()
        bib_path = output_dir / filename
        with open(bib_path, "w", encoding="utf-8") as f:
            f.write(bibtex)
        logger.info(f"Saved BibTeX file: {bib_path} ({len(self._papers)} entries)")
        return bib_path

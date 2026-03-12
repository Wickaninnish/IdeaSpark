"""Writing Agent for generating IEEE TGRS format LaTeX papers."""

import json
import logging
import re
from pathlib import Path
from typing import Any, Optional

from fars.agents.base_agent import BaseAgent
from fars.llm.base import BaseLLM
from fars.models import ExperimentPlan, ExperimentResult, IdeaProposal

logger = logging.getLogger(__name__)

# Section ordering for IEEE TGRS papers
SECTION_ORDER = [
    "abstract",
    "introduction",
    "related_work",
    "method",
    "experiments",
    "conclusion",
]


class WritingAgent(BaseAgent):
    """Agent for generating IEEE TGRS format LaTeX papers section by section."""
    
    def __init__(
        self,
        llm: Optional[BaseLLM] = None,
        temperature: float = 0.7,
    ):
        """
        Initialize Writing Agent.
        
        Args:
            llm: LLM client
            temperature: Moderate temperature for balanced writing
        """
        super().__init__(
            name="WritingAgent",
            llm=llm,
            prompt_file="writing.yaml",
            temperature=temperature,
        )
        self._template = self._load_latex_template()
    
    def _load_latex_template(self) -> str:
        """Load the IEEE TGRS LaTeX template."""
        template_path = Path("src/fars/output/templates/ieee_tgrs.tex")
        if template_path.exists():
            with open(template_path, "r", encoding="utf-8") as f:
                return f.read()
        logger.warning("IEEE TGRS LaTeX template not found, using built-in template")
        return ""
    
    def run(self, input_data: dict[str, Any]) -> dict[str, Any]:
        """
        Generate paper sections or perform integration/polishing.
        
        Args:
            input_data: Dict containing:
                - action: "generate_sections" | "integrate" | "polish"
                - idea: IdeaProposal
                - plan: ExperimentPlan (optional)
                - results: ExperimentResult (optional)
                - papers: Retrieved papers (optional)
                - sections: Existing sections for integration/polish
                
        Returns:
            Dict containing generated/updated content
        """
        action = input_data.get("action", "generate_sections")
        
        if action == "generate_sections":
            return self._generate_all_sections(input_data)
        elif action == "integrate":
            return self._integrate_paper(input_data)
        elif action == "polish":
            return self._polish_paper(input_data)
        else:
            raise ValueError(f"Unknown action: {action}")
    
    def generate_section(self, section_name: str, context: dict) -> str:
        """
        Generate a single paper section in LaTeX format.
        
        Args:
            section_name: Name of the section to generate
            context: Context information for generation
            
        Returns:
            LaTeX content string for the section
        """
        section_prompts = self.prompt_config.get("section_prompts", {})
        section_prompt = section_prompts.get(section_name, "")
        
        # Build context string
        context_text = self._build_context_text(context)
        
        user_prompt = (
            f"## Task\n"
            f"Generate the **{section_name}** section for an IEEE TGRS paper.\n\n"
            f"## Context\n{context_text}\n\n"
        )
        
        if section_prompt:
            user_prompt += f"## Section-specific Instructions\n{section_prompt}\n\n"
        
        user_prompt += (
            f"## Requirements\n"
            f"- Output pure LaTeX content (no \\begin{{document}} wrapper)\n"
            f"- Use IEEE TGRS style and academic English\n"
            f"- Include appropriate \\cite{{}} references where needed\n"
            f"- Be precise and quantitative where possible\n"
        )
        
        logger.info(f"[{self.name}] Generating section: {section_name}")
        response = self._call_llm(user_prompt)
        
        return self._clean_latex_response(response)
    
    def integrate_paper(self, sections: dict[str, str], idea: IdeaProposal, figures: dict = None) -> str:
        """
        Integrate all sections into a complete LaTeX paper.
        
        Args:
            sections: Dict mapping section names to LaTeX content
            idea: The research idea for metadata
            figures: Optional dict of figure configurations
            
        Returns:
            Complete LaTeX document string
        """
        if self._template:
            return self._fill_template(sections, idea)
        return self._build_latex_document(sections, idea, figures=figures)
    
    def handle_negative_results(self, result: ExperimentResult, idea: IdeaProposal) -> str:
        """
        Generate analysis for negative/failed experiment results.
        
        Analyzes from remote sensing imaging principles and model inductive bias.
        
        Args:
            result: The experiment result
            idea: The research idea
            
        Returns:
            LaTeX content analyzing the failure
        """
        # Handle both IdeaProposal object and dict
        if isinstance(idea, IdeaProposal):
            idea_title = idea.title
            idea_method = idea.transferred_method
            idea_source = idea.source_domain
            idea_hypothesis = idea.hypothesis
        elif isinstance(idea, dict):
            idea_title = idea.get("title", "N/A")
            idea_method = idea.get("transferred_method", "N/A")
            idea_source = idea.get("source_domain", "N/A")
            idea_hypothesis = idea.get("hypothesis", "N/A")
        else:
            idea_title = idea_method = idea_source = idea_hypothesis = "N/A"
        
        user_prompt = (
            f"## Task\n"
            f"The experiment did not achieve expected results. Please analyze the failure.\n\n"
            f"## Idea\n"
            f"Title: {idea_title}\n"
            f"Method: {idea_method} from {idea_source}\n"
            f"Hypothesis: {idea_hypothesis}\n\n"
            f"## Results\n"
            f"Metrics: {json.dumps(result.metrics, indent=2)}\n"
            f"Ablation Results: {json.dumps(result.ablation_results, indent=2) if result.ablation_results else 'N/A'}\n"
            f"Is Successful: {result.is_successful}\n\n"
            f"## Analysis Requirements\n"
            f"Please analyze from these perspectives:\n"
            f"1. Remote sensing imaging characteristics (spatial resolution, spectral properties, viewing angle)\n"
            f"2. Model inductive bias (is the transferred method suitable for RS data?)\n"
            f"3. Domain gap between source domain ({idea_source}) and remote sensing\n"
            f"4. Possible improvements and future directions\n\n"
            f"Output in LaTeX format for the Discussion section."
        )
        
        logger.info(f"[{self.name}] Analyzing negative results")
        response = self._call_llm(user_prompt)
        return self._clean_latex_response(response)
    
    def _generate_all_sections(self, input_data: dict) -> dict[str, Any]:
        """Generate all paper sections."""
        idea = input_data.get("idea")
        plan = input_data.get("plan")
        results = input_data.get("results")
        papers = input_data.get("papers", [])
        
        context = {
            "idea": idea,
            "plan": plan,
            "results": results,
            "papers": papers,
        }
        
        sections = {}
        for section_name in SECTION_ORDER:
            sections[section_name] = self.generate_section(section_name, context)
        
        # Handle negative results
        if results and isinstance(results, ExperimentResult) and not results.is_successful:
            sections["discussion"] = self.handle_negative_results(results, idea)
        
        return {
            "sections": sections,
            "section_count": len(sections),
        }
    
    def _integrate_paper(self, input_data: dict) -> dict[str, Any]:
        """Integrate sections into a complete paper."""
        sections = input_data.get("sections", {})
        idea = input_data.get("idea")
        figures = input_data.get("figures")
        
        full_latex = self.integrate_paper(sections, idea, figures=figures)
        
        return {
            "full_latex": full_latex,
        }
    
    def _polish_paper(self, input_data: dict) -> dict[str, Any]:
        """Polish and refine the paper."""
        sections = input_data.get("sections", {})
        
        polished_sections = {}
        for name, content in sections.items():
            if not content:
                continue
            
            user_prompt = (
                f"## Task\n"
                f"Polish and improve the following {name} section of an IEEE TGRS paper.\n\n"
                f"## Current Content\n```latex\n{content}\n```\n\n"
                f"## Requirements\n"
                f"- Improve academic writing quality\n"
                f"- Ensure logical flow and coherence\n"
                f"- Fix any grammatical or LaTeX formatting issues\n"
                f"- Strengthen claims with quantitative evidence where possible\n"
                f"- Output pure LaTeX content only\n"
            )
            
            logger.info(f"[{self.name}] Polishing section: {name}")
            response = self._call_llm(user_prompt)
            polished_sections[name] = self._clean_latex_response(response)
        
        return {
            "sections": polished_sections,
        }
    
    def _build_context_text(self, context: dict) -> str:
        """Build context text from various inputs."""
        parts = []
        
        idea = context.get("idea")
        if isinstance(idea, IdeaProposal):
            parts.append(
                f"### Research Idea\n"
                f"- Title: {idea.title}\n"
                f"- Painpoint: {idea.painpoint}\n"
                f"- Transferred Method: {idea.transferred_method} (from {idea.source_domain})\n"
                f"- Hypothesis: {idea.hypothesis}\n"
                f"- Expected Gain: {idea.expected_gain}\n"
                f"- Key Components: {', '.join(idea.key_components)}\n"
            )
        elif isinstance(idea, dict):
            parts.append(
                f"### Research Idea\n"
                f"- Title: {idea.get('title', 'N/A')}\n"
                f"- Painpoint: {idea.get('painpoint', 'N/A')}\n"
                f"- Transferred Method: {idea.get('transferred_method', 'N/A')} (from {idea.get('source_domain', 'N/A')})\n"
                f"- Hypothesis: {idea.get('hypothesis', 'N/A')}\n"
                f"- Expected Gain: {idea.get('expected_gain', 'N/A')}\n"
                f"- Key Components: {', '.join(idea.get('key_components', []))}\n"
            )
        elif idea:
            parts.append(f"### Research Idea\n{idea}\n")
        
        plan = context.get("plan")
        if isinstance(plan, ExperimentPlan):
            parts.append(
                f"### Experiment Plan\n"
                f"- Objective: {plan.objective}\n"
                f"- Datasets: {json.dumps(plan.datasets)}\n"
                f"- Baselines: {', '.join(plan.baselines)}\n"
                f"- Metrics: {json.dumps(plan.metrics)}\n"
            )
        elif plan and isinstance(plan, dict):
            parts.append(f"### Experiment Plan\n{json.dumps(plan, indent=2)}\n")
        
        results = context.get("results")
        if isinstance(results, ExperimentResult):
            parts.append(
                f"### Experiment Results\n"
                f"- Comparison Metrics: {json.dumps(results.metrics, indent=2)}\n"
                f"- Best Epoch: {results.best_epoch}\n"
                f"- Successful: {results.is_successful}\n"
            )
            if results.ablation_results:
                parts.append(
                    f"- Ablation Results: {json.dumps(results.ablation_results, indent=2)}\n"
                )
            if results.figures:
                fig_refs = {
                    k: {
                        "label": v.get("label", f"fig:{k}"),
                        "caption": v.get("caption", ""),
                        "position": v.get("position", ""),
                        "has_file": bool(v.get("filename", "").strip()),
                    }
                    for k, v in results.figures.items()
                }
                parts.append(
                    f"- Figures available for \\ref{{}} referencing: {json.dumps(fig_refs, indent=2)}\n"
                )
            elif results.visualization_descriptions:
                parts.append(
                    f"- Visualizations: {json.dumps(results.visualization_descriptions)}\n"
                )
        elif results and isinstance(results, dict):
            parts.append(f"### Experiment Results\n{json.dumps(results, indent=2)}\n")
        
        papers = context.get("papers", [])
        if papers:
            parts.append("### Related Papers\n")
            for i, paper in enumerate(papers[:5], 1):
                if isinstance(paper, dict):
                    title = paper.get("metadata", {}).get("title", paper.get("title", "Unknown"))
                    parts.append(f"{i}. {title}")
                else:
                    parts.append(f"{i}. {str(paper)[:100]}")
        
        return "\n".join(parts)
    
    def _fill_template(self, sections: dict[str, str], idea: IdeaProposal) -> str:
        """Fill the LaTeX template with section content."""
        latex = self._template
        
        # Replace placeholders
        if isinstance(idea, IdeaProposal):
            latex = latex.replace("{{TITLE}}", idea.title)
        elif isinstance(idea, dict):
            latex = latex.replace("{{TITLE}}", idea.get("title", "Research Paper"))
        
        latex = latex.replace("{{ABSTRACT}}", sections.get("abstract", ""))
        latex = latex.replace("{{INTRODUCTION}}", sections.get("introduction", ""))
        latex = latex.replace("{{RELATED_WORK}}", sections.get("related_work", ""))
        latex = latex.replace("{{METHOD}}", sections.get("method", ""))
        latex = latex.replace("{{EXPERIMENTS}}", sections.get("experiments", ""))
        latex = latex.replace("{{CONCLUSION}}", sections.get("conclusion", ""))
        
        # Add discussion if exists
        discussion = sections.get("discussion", "")
        if discussion:
            latex = latex.replace("{{DISCUSSION}}", discussion)
        else:
            latex = latex.replace("{{DISCUSSION}}", "")
        
        return latex
    
    def _generate_figure_latex(self, fig_key: str, fig_data: dict) -> str:
        """
        Generate LaTeX figure environment or placeholder comment.
        
        Args:
            fig_key: Figure identifier (e.g., "fig_architecture")
            fig_data: Dict with filename, caption, label, width
            
        Returns:
            LaTeX code string
        """
        filename = fig_data.get("filename", "").strip()
        caption = fig_data.get("caption", f"Figure {fig_key}")
        label = fig_data.get("label", f"fig:{fig_key}")
        width = fig_data.get("width", r"\linewidth")
        
        if filename:
            return (
                "\\begin{figure}[htbp]\n"
                "\\centering\n"
                f"\\includegraphics[width={width}]{{{filename}}}\n"
                f"\\caption{{{caption}}}\n"
                f"\\label{{{label}}}\n"
                "\\end{figure}"
            )
        else:
            return (
                f"% TODO: Insert figure {label} here\n"
                f"% Expected: {caption}\n"
                f"% Add your image file and update the figures section in results JSON"
            )
    
    def _build_latex_document(self, sections: dict[str, str], idea: IdeaProposal, figures: dict = None) -> str:
        """Build a basic LaTeX document from sections."""
        title = idea.title if isinstance(idea, IdeaProposal) else (idea.get("title", "Research Paper") if isinstance(idea, dict) else "Research Paper")
        
        doc = [
            r"\documentclass[journal]{IEEEtran}",
            r"\usepackage{amsmath,amssymb,amsfonts}",
            r"\usepackage{graphicx}",
            r"\usepackage{booktabs}",
            r"\usepackage{cite}",
            r"\usepackage{algorithm}",
            r"\usepackage{algorithmic}",
            "",
            r"\begin{document}",
            "",
            rf"\title{{{title}}}",
            r"\maketitle",
            "",
        ]
        
        # Abstract
        abstract = sections.get("abstract", "")
        if abstract:
            doc.extend([
                r"\begin{abstract}",
                abstract,
                r"\end{abstract}",
                "",
            ])
        
        # Body sections
        section_map = {
            "introduction": "Introduction",
            "related_work": "Related Work",
            "method": "Proposed Method",
            "experiments": "Experiments",
            "discussion": "Discussion",
            "conclusion": "Conclusion",
        }
        
        for key, heading in section_map.items():
            content = sections.get(key, "")
            if content:
                doc.extend([
                    rf"\section{{{heading}}}",
                    content,
                    "",
                ])
                # Insert figures belonging to this section
                if figures:
                    for fig_key, fig_data in figures.items():
                        if isinstance(fig_data, dict) and fig_data.get("position") == key:
                            doc.extend([self._generate_figure_latex(fig_key, fig_data), ""])
        
        doc.extend([
            r"\bibliographystyle{IEEEtran}",
            r"\bibliography{references}",
            "",
            r"\end{document}",
        ])
        
        return "\n".join(doc)
    
    def _clean_latex_response(self, response: str) -> str:
        """Clean LLM response to extract pure LaTeX content."""
        # Remove markdown code block wrapping
        response = re.sub(r"^```(?:latex|tex)?\s*\n?", "", response, flags=re.MULTILINE)
        response = re.sub(r"\n?```\s*$", "", response, flags=re.MULTILINE)
        
        # Remove thinking/reasoning blocks if present
        response = re.sub(r"<think>.*?</think>", "", response, flags=re.DOTALL)
        
        return response.strip()
    
    def translate_to_chinese(self, sections: dict[str, str]) -> dict[str, str]:
        """
        Translate paper sections from English to Chinese.
        
        Args:
            sections: Dict mapping section names to English LaTeX content
            
        Returns:
            Dict mapping section names to Chinese LaTeX content
        """
        translate_prompt = self.prompt_config.get("translate_to_chinese", "")
        
        cn_sections = {}
        for section_name, content in sections.items():
            if not content:
                continue
            
            user_prompt = (
                f"## 翻译任务\n"
                f"请将以下论文�?**{section_name}** 章节翻译为中文。\n\n"
            )
            if translate_prompt:
                user_prompt += f"## 翻译要求\n{translate_prompt}\n\n"
            user_prompt += f"## 原文内容\n{content}\n"
            
            logger.info(f"[{self.name}] Translating section to Chinese: {section_name}")
            response = self._call_llm(user_prompt)
            cleaned = self._clean_latex_response(response)
            # Remove any section commands that LLM might have added
            cleaned = self._remove_section_commands(cleaned)
            cn_sections[section_name] = cleaned
        
        return cn_sections
    
    def _remove_section_commands(self, content: str) -> str:
        """Remove section/subsection commands from the beginning of content."""
        # Remove leading section commands (e.g., \section{引言}, \section*{...})
        content = re.sub(r"^\s*\\section\*?\{[^}]*\}\s*", "", content)
        # Also remove if it appears again at the start after the first removal
        content = re.sub(r"^\s*\\section\*?\{[^}]*\}\s*", "", content)
        return content.strip()
    
    def integrate_chinese_paper(self, sections: dict[str, str], idea, figures: dict = None) -> str:
        """
        Integrate translated Chinese sections into a complete LaTeX document.
        
        Uses XeLaTeX-compatible setup for Overleaf.
        
        Args:
            sections: Dict mapping section names to Chinese LaTeX content
            idea: The research idea (IdeaProposal or dict)
            figures: Optional dict of figure configurations
            
        Returns:
            Complete Chinese LaTeX document string
        """
        # Extract title
        if isinstance(idea, IdeaProposal):
            title = idea.title
        elif isinstance(idea, dict):
            title = idea.get("title", "Research Paper")
        else:
            title = "Research Paper"
        
        # Use XeLaTeX-compatible document for Overleaf
        doc = [
            r"% !TEX program = xelatex",
            r"\documentclass[11pt,a4paper]{article}",
            r"\usepackage{xeCJK}",
            r"\setCJKmainfont{SimSun}[AutoFakeBold=true, AutoFakeSlant=true]",
            r"\setCJKsansfont{SimHei}",
            r"\setCJKmonofont{FangSong}",
            r"\usepackage{amsmath,amssymb,amsfonts}",
            r"\usepackage{graphicx}",
            r"\usepackage{booktabs}",
            r"\usepackage{cite}",
            r"\usepackage{algorithm}",
            r"\usepackage{algorithmic}",
            r"\usepackage{enumitem}",
            r"\usepackage{geometry}",
            r"\geometry{margin=2.5cm}",
            "",
            r"\begin{document}",
            "",
            rf"\title{{{title}}}",
            r"\maketitle",
            "",
        ]
        
        # Abstract
        abstract = sections.get("abstract", "")
        if abstract:
            doc.extend([
                r"\begin{abstract}",
                abstract,
                r"\end{abstract}",
                "",
            ])
        
        # Body sections with Chinese headings
        section_map = {
            "introduction": "引言",
            "related_work": "相关工作",
            "method": "方法",
            "experiments": "实验",
            "discussion": "讨论",
            "conclusion": "结论",
        }
        
        for key, heading in section_map.items():
            content = sections.get(key, "")
            if content:
                doc.extend([
                    rf"\section{{{heading}}}",
                    content,
                    "",
                ])
                # Insert figures belonging to this section
                if figures:
                    for fig_key, fig_data in figures.items():
                        if isinstance(fig_data, dict) and fig_data.get("position") == key:
                            doc.extend([self._generate_figure_latex(fig_key, fig_data), ""])
        
        doc.extend([
            r"\bibliographystyle{plain}",
            r"\bibliography{references}",
            "",
            r"\end{document}",
        ])
        
        return "\n".join(doc)

    def evaluate_paper_quality(
        self,
        sections: dict[str, str],
        results: dict,
        plan: dict,
        idea: Any,
    ) -> dict[str, Any]:
        """
        Evaluate paper quality and determine if additional experiments are needed.
        
        Checks for:
        - Sufficient baseline comparisons (at least 3-4 baselines)
        - Complete ablation studies (all key components covered)
        - Statistical significance of results
        - Missing experimental conditions
        
        Args:
            sections: Current paper sections
            results: Parsed experiment results
            plan: Experiment plan
            idea: Research idea
            
        Returns:
            Dict with evaluation results:
            - needs_additional_experiments: bool
            - feedback: str (what's missing)
            - score: float (quality score 0-5)
            - missing_baselines: list
            - missing_ablations: list
        """
        # Build context for evaluation
        idea_text = self._build_idea_text(idea)
        
        metrics_summary = ""
        if results and isinstance(results, dict):
            metrics = results.get("metrics", {})
            ablation = results.get("ablation_results", {})
            metrics_summary = f"Methods compared: {list(metrics.keys())}\n"
            if ablation:
                metrics_summary += f"Ablation variants: {list(ablation.keys())}\n"
        
        baselines_planned = plan.get("baselines", []) if plan else []
        ablations_planned = plan.get("ablation_studies", []) if plan else []
        
        user_prompt = (
            f"## Task\n"
            f"Evaluate the following paper draft and determine if additional experiments are needed.\n\n"
            f"## Research Idea\n{idea_text}\n\n"
            f"## Planned Baselines\n{baselines_planned}\n\n"
            f"## Planned Ablation Studies\n{ablations_planned}\n\n"
            f"## Current Results\n{metrics_summary}\n\n"
            f"## Paper Sections\n"
        )
        
        for name, content in sections.items():
            if content:
                user_prompt += f"### {name}\n{content[:500]}...\n\n"
        
        user_prompt += (
            f"## Evaluation Criteria\n"
            f"1. Baseline Sufficiency: Are there enough baseline comparisons (recommend 4+)?\n"
            f"2. Ablation Completeness: Are all key components tested in ablation studies?\n"
            f"3. Result Significance: Are the improvements statistically meaningful?\n"
            f"4. Dataset Coverage: Are results shown on multiple datasets if applicable?\n\n"
            f"## Output Format (JSON)\n"
            f"```json\n"
            f'{{\n'
            f'  "needs_additional_experiments": true/false,\n'
            f'  "score": 0-5,\n'
            f'  "feedback": "detailed feedback on what is missing",\n'
            f'  "missing_baselines": ["baseline1", "baseline2"],\n'
            f'  "missing_ablations": ["ablation1", "ablation2"],\n'
            f'  "suggestions": ["suggestion1", "suggestion2"]\n'
            f'}}\n'
            f"```"
        )
        
        logger.info(f"[{self.name}] Evaluating paper quality")
        response = self._call_llm(user_prompt)
        
        # Parse JSON response
        try:
            json_match = re.search(r'```json\s*([\s\S]*?)\s*```', response)
            if json_match:
                result = json.loads(json_match.group(1))
            else:
                json_match = re.search(r'\{[\s\S]*\}', response)
                if json_match:
                    result = json.loads(json_match.group())
                else:
                    result = {"needs_additional_experiments": False, "score": 3.5, "feedback": ""}
        except json.JSONDecodeError:
            result = {"needs_additional_experiments": False, "score": 3.5, "feedback": ""}
        
        return result
    
    def _build_idea_text(self, idea: Any) -> str:
        """Build text representation of idea for prompts."""
        if isinstance(idea, IdeaProposal):
            return (
                f"Title: {idea.title}\n"
                f"Painpoint: {idea.painpoint}\n"
                f"Method: {idea.transferred_method}\n"
                f"Key Components: {', '.join(idea.key_components)}"
            )
        elif isinstance(idea, dict):
            return (
                f"Title: {idea.get('title', 'N/A')}\n"
                f"Painpoint: {idea.get('painpoint', 'N/A')}\n"
                f"Method: {idea.get('transferred_method', 'N/A')}\n"
                f"Key Components: {', '.join(idea.get('key_components', []))}"
            )
        return str(idea) if idea else "N/A"

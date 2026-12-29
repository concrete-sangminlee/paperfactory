"""PaperFactory utilities — public API facade.

Import from the individual modules (``from utils.word_generator import
generate_word``) or from this package (``from utils import generate_word``).
A module is loaded when one of its names is first used, so light CLI commands
do not wait for scipy, pandas and matplotlib.
"""

from importlib import import_module

_MODULE_EXPORTS = {
    "abstract_generator": ("generate_abstract", "improve_abstract"),
    "ai_reviewer": ("review_paper",),
    "bibtex_import": ("import_bib", "import_bib_records", "parse_bib_string"),
    "citation_check": ("check_citations",),
    "citation_converter": ("convert_style", "format_references"),
    "data_sources": ("get_source", "list_sources", "suggest_sources"),
    "equation_utils": (
        "equations_to_text",
        "extract_equations",
        "number_equations",
        "render_equation_image",
        "save_equation_image",
    ),
    "figure_utils": ("get_colors", "get_figsize", "save_figure", "setup_style"),
    "guidelines": (
        "GuidelineError",
        "UnknownJournalError",
        "available_journal_keys",
        "list_journals",
        "load_guideline",
        "resolve_journal_key",
        "validate_guideline",
    ),
    "journal_abbrev": ("abbreviate_journal",),
    "latex_generator": ("generate_latex",),
    "literature_search": ("find_references", "missing_references"),
    "paper_analytics": ("analyze_paper",),
    "paper_io": ("PaperFileError", "load_paper_json", "parse_paper_json"),
    "pdf_generator": ("generate_pdf",),
    "quality_checker": ("check_paper",),
    "reference_model": ("Reference", "parse_reference"),
    "reference_repair": ("repair_references",),
    "reference_utils": ("check_duplicates", "detect_citation_style", "validate_references"),
    "reference_verifier": ("reference_from_doi", "verify_reference", "verify_references"),
    "research_advisor": ("recommend_figure_type", "recommend_statistical_tests"),
    "revision_tracker": (
        "address_comment",
        "create_revision",
        "generate_response_letter",
        "track_changes",
    ),
    "stats_utils": (
        "bootstrap_ci",
        "compare_groups",
        "corrected_resampled_ttest",
        "format_apa",
        "friedman_test",
        "mcnemar_test",
        "p_adjust",
        "paired_5x2cv_ttest",
        "wilcoxon_test",
    ),
    "submission_utils": ("generate_cover_letter", "reformat_paper", "submission_checklist"),
    "table_utils": ("create_table_figure", "format_mean_std", "format_number", "save_table_csv"),
    "template_system": ("generate_skeleton", "get_template", "list_templates"),
    "word_generator": ("generate_word",),
}
_MODULE_OF = {name: module for module, names in _MODULE_EXPORTS.items() for name in names}
_RENAMED = {"abbreviate_journal": "abbreviate"}

__all__ = list(_MODULE_OF)


def __getattr__(name: str):
    if name in _MODULE_EXPORTS:
        return import_module(f"utils.{name}")
    if name not in _MODULE_OF:
        raise AttributeError(f"module 'utils' has no attribute {name!r}")
    value = getattr(import_module(f"utils.{_MODULE_OF[name]}"), _RENAMED.get(name, name))
    globals()[name] = value
    return value

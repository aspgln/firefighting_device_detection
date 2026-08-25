# %% [markdown]
# # make_report_pdf — export Report_final.md to a print-ready Report_final.pdf
#
# Last modified: 260824
#
# Input : Report_final.md (same editable source as make_report_html.py)
# Output: Report_final.pdf (A4, embedded figures, page numbers)
# Steps : markdown -> HTML body -> LaTeX math replaced with plain-text equivalents
#         (no JavaScript runs in PDF rendering, so MathJax is unavailable) ->
#         print stylesheet (page size/margins, no floating TOC, keep figures whole)
#         -> weasyprint renders the PDF.
# Rerun after every markdown edit: python make_report_pdf.py

# %%
import pathlib
import re
import markdown
import weasyprint

BASE = pathlib.Path(__file__).resolve().parent
SOURCE = BASE.parent / "Report_final.md"
OUTPUT = BASE.parent / "Report_final.pdf"

text = SOURCE.read_text()

# --- replace math with plain-text equivalents (PDF has no MathJax) ---
CASES_TEXT = (
    "```\n"
    "y_hat(x) = argmax_c p_c(x)   if max_c p_c(x) >= tau\n"
    "           UNKNOWN           otherwise\n"
    "```\n"
)
text = re.sub(r"\$\$.*?\\begin\{cases\}.*?\$\$", CASES_TEXT, text, flags=re.S)

def latex_to_text(match):
    s = match.group(1)
    replacements = [
        (r"\\mathrm\{([^}]*)\}", r"\1"), (r"\\frac\{([^}]*)\}\{([^}]*)\}", r"\1 / \2"),
        (r"\\cap", "∩"), (r"\\cup", "∪"), (r"\\ge", "≥"), (r"\\le", "≤"),
        (r"\\tau", "τ"), (r"\s*=\s*", " = "), (r"\\,", " "), (r"\\;", " "), (r"\\ ", " "),
    ]
    for pattern, repl in replacements:
        s = re.sub(pattern, repl, s)
    return f"`{s.strip()}`"
text = re.sub(r"\\\((.*?)\\\)", latex_to_text, text)

converter = markdown.Markdown(extensions=["tables", "fenced_code", "toc", "attr_list"],
                              extension_configs={"toc": {"toc_depth": "1-2"}})
body = converter.convert(text)

STYLE = """
@page { size: A4; margin: 18mm 15mm;
        @bottom-center { content: counter(page) " / " counter(pages);
                         font: 9px "Helvetica Neue", Arial, sans-serif; color: #888; } }
body { color: #1a1f2b; font: 10.5px/1.55 Georgia, "Times New Roman", serif; }
h1, h2, h3 { font-family: "Helvetica Neue", Arial, sans-serif; line-height: 1.25;
             page-break-after: avoid; }
h1 { font-size: 1.7em; border-bottom: 2.5px solid #1a1f2b; padding-bottom: .25em;
     margin-top: 1.6em; }
h2 { font-size: 1.25em; margin-top: 1.5em; border-bottom: 1px solid #e3e6ea;
     padding-bottom: .2em; }
h3 { font-size: 1.05em; margin-top: 1.2em; color: #5b6472; }
img { max-width: 100%; max-height: 200mm; display: block; margin: .8em auto;
      border: 1px solid #e3e6ea; page-break-inside: avoid; }
table { border-collapse: collapse; width: 100%; margin: .9em 0; font-size: .92em;
        font-family: "Helvetica Neue", Arial, sans-serif; page-break-inside: avoid; }
th, td { border: 1px solid #e3e6ea; padding: 4px 8px; text-align: left;
         vertical-align: top; }
th { background: #f6f7f9; }
code { background: #f2f4f6; padding: 0 3px; border-radius: 3px; font-size: .88em;
       font-family: Menlo, Consolas, monospace; }
pre { background: #f2f4f6; padding: 9px 12px; border-radius: 5px;
      border: 1px solid #e3e6ea; page-break-inside: avoid; font-size: .9em; }
pre code { background: none; padding: 0; }
blockquote { margin: .9em 0; padding: 7px 14px; border-left: 3.5px solid #0b6e4f;
             background: #f2f8f5; page-break-inside: avoid; }
blockquote p { margin: .25em 0; }
hr { border: none; border-top: 1.5px solid #e3e6ea; margin: 1.6em 0; }
a { color: #0b6e4f; text-decoration: none; }
"""

html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Construction Drawing Symbol Detection and Recognition</title>
<style>{STYLE}</style></head>
<body>{body}</body></html>"""

weasyprint.HTML(string=html, base_url=str(BASE.parent)).write_pdf(OUTPUT)
print(f"wrote {OUTPUT} ({OUTPUT.stat().st_size:,} bytes)")

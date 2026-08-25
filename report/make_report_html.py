# %% [markdown]
# # make_report_html — convert Report_final.md to a styled standalone Report_final.html
#
# Last modified: 260826
#
# Input : Report_final.md (the editable source — edit the markdown, never the HTML)
# Output: Report_final.html — fully SELF-CONTAINED: every image is embedded into the
#         file as a base64 data URI, so the single .html can be sent/submitted alone
#         and opens with all figures on any machine.
# Steps : markdown -> HTML body (tables/fenced-code/TOC extensions) -> embed images
#         -> wrap in a template with typography, callouts, and a floating contents panel.
# Rerun after every markdown edit: python make_report_html.py

# %%
import pathlib
import re
import markdown

BASE = pathlib.Path(__file__).resolve().parent
SOURCE = BASE.parent / "Report_final.md"
OUTPUT = BASE.parent / "Report_final.html"

text = SOURCE.read_text()

# LaTeX math ($$...$$ display, \(...\) inline) must be hidden from the markdown
# parser, which would otherwise eat the backslashes (\{ -> {, \\ -> \) and
# italicize underscores. Stash each block behind a plain-word placeholder and
# restore it after conversion; MathJax then renders it in the browser.
math_blocks = []
def _stash_math(match):
    math_blocks.append(match.group(0))
    return f"MATHBLOCK{len(math_blocks) - 1}PLACEHOLDER"
text = re.sub(r"\$\$.*?\$\$", _stash_math, text, flags=re.S)
text = re.sub(r"\\\(.*?\\\)", _stash_math, text, flags=re.S)

converter = markdown.Markdown(extensions=["tables", "fenced_code", "toc", "attr_list"],
                              extension_configs={"toc": {"toc_depth": "1-2"}})
body = converter.convert(text)
toc = converter.toc

for i, block in enumerate(math_blocks):
    body = body.replace(f"MATHBLOCK{i}PLACEHOLDER", block)

# embed every referenced image as a base64 data URI, so the output HTML is a single
# self-contained file (no attached image folder needed to view it). Fail loudly on
# a missing image rather than shipping a report with a broken figure.
import base64
def _embed_image(match):
    src = match.group(1)
    path = BASE.parent / src
    if not path.is_file():
        raise FileNotFoundError(f"image referenced in the report not found: {src}")
    encoded = base64.b64encode(path.read_bytes()).decode()
    return f'src="data:image/png;base64,{encoded}"'
body = re.sub(r'src="([^"]+\.png)"', _embed_image, body)

STYLE = """
:root {
  --ink: #1a1f2b; --muted: #5b6472; --line: #e3e6ea; --accent: #0b6e4f;
  --paper: #ffffff; --wash: #f6f7f9; --code: #f2f4f6; --todo: #b7791f;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--wash); color: var(--ink);
       font: 16px/1.65 Georgia, "Times New Roman", serif; }
.page { max-width: 880px; margin: 0 auto; padding: 48px 56px 96px;
        background: var(--paper); box-shadow: 0 0 24px rgba(0,0,0,.06); }
h1, h2, h3 { font-family: "Helvetica Neue", Arial, sans-serif; line-height: 1.25; }
h1 { font-size: 1.9em; border-bottom: 3px solid var(--ink); padding-bottom: .3em;
     margin-top: 2.2em; }
h1:first-child { margin-top: 0; }
h2 { font-size: 1.35em; margin-top: 2em; border-bottom: 1px solid var(--line);
     padding-bottom: .25em; }
h3 { font-size: 1.1em; margin-top: 1.6em; color: var(--muted); }
img { max-width: 100%; height: auto; display: block; margin: 1.2em auto;
      border: 1px solid var(--line); border-radius: 4px; }
table { border-collapse: collapse; width: 100%; margin: 1.2em 0; font-size: .93em;
        font-family: "Helvetica Neue", Arial, sans-serif; }
th, td { border: 1px solid var(--line); padding: 7px 11px; text-align: left;
         vertical-align: top; }
th { background: var(--wash); }
tr:nth-child(even) td { background: #fbfcfd; }
code { background: var(--code); padding: 1px 5px; border-radius: 3px;
       font-size: .88em; font-family: Menlo, Consolas, monospace; }
pre { background: var(--code); padding: 14px 16px; border-radius: 6px;
      overflow-x: auto; border: 1px solid var(--line); }
pre code { background: none; padding: 0; }
blockquote { margin: 1.2em 0; padding: 10px 18px; border-left: 4px solid var(--accent);
             background: #f2f8f5; border-radius: 0 6px 6px 0; }
blockquote p { margin: .3em 0; }
hr { border: none; border-top: 2px solid var(--line); margin: 2.5em 0; }
a { color: var(--accent); }
.toc-panel { position: fixed; top: 24px; left: max(12px, calc(50% - 440px - 250px));
             width: 230px; font: 12.5px/1.5 "Helvetica Neue", Arial, sans-serif;
             background: var(--paper); border: 1px solid var(--line); border-radius: 8px;
             padding: 12px 16px; max-height: calc(100vh - 60px); overflow-y: auto; }
.toc-panel .toc-title { font-weight: 700; margin-bottom: 6px; }
.toc-panel ul { list-style: none; margin: 0; padding-left: 0; }
.toc-panel ul ul { padding-left: 14px; }
.toc-panel li { margin: 3px 0; }
.toc-panel a { text-decoration: none; color: var(--muted); }
.toc-panel a:hover { color: var(--accent); }
@media (max-width: 1420px) { .toc-panel { display: none; } }
"""

# blockquotes carrying a TODO checkbox get amber styling instead of green
body = body.replace("<blockquote>\n<p>🔲",
                    '<blockquote style="border-left-color:#b7791f;background:#fdf6ec">\n<p>🔲')

html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Construction Drawing Symbol Detection and Recognition</title>
<style>{STYLE}</style>
<script>
MathJax = {{ tex: {{ inlineMath: [["\\\\(", "\\\\)"]] }} }};
</script>
<script src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js" async></script>
</head>
<body>
<nav class="toc-panel"><div class="toc-title">Contents</div>{toc}</nav>
<main class="page">
{body}
</main>
</body>
</html>
"""
OUTPUT.write_text(html)
print(f"wrote {OUTPUT} ({len(html):,} bytes)")

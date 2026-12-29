# Paper

`paper.html` is the manuscript; `ieee.css` is the stylesheet shared with the
companion repositories. Figures are copied into `figs/` by
`scripts/make_figures.py`.

To rebuild the PDF:

    pip install weasyprint
    python -c "import weasyprint; weasyprint.HTML('paper/paper.html').write_pdf('paper/Ozagho - CYBINT v1.0.pdf')"

`Ozagho - CYBINT v1.0.docx` is a Word rendering for journal submission systems
that require one. The HTML is the source of record; the Word file is generated
from it and is not edited by hand.

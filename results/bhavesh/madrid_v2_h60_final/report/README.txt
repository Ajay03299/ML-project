Compile bhavesh_final_report.tex with pdfLaTeX, or upload the complete report
folder/ZIP to Overleaf and select that file as the main document.

Keep the assets folder beside the .tex file. It contains the measured efficiency
plots and fresh Streamlit screenshots used by the report.

Typography: 10 pt Computer Modern Roman, black text, small-cap section headings
with a horizontal rule. These follow the earlier supplied font reference.

bhavesh_sections.tex contains only the body for insertion into the team report.
Copy the required packages, titleformat settings and evidencefigure macro from
the standalone source into the team report preamble, then use:

\input{bhavesh_sections}

The fragment assumes that the assets folder is relative to the main .tex file.

The report plots use larger labels for A4 pages. To regenerate these figures
from the completed CSV observations, run this optional command from the full
repository root (the LaTeX compilation itself only needs the included assets):

python results/bhavesh/madrid_v2_h60_final/report/plot_report_assets.py .

This script fits no models and changes no numerical observations. The original
Analysis C plots remain in the parent evidence folder.

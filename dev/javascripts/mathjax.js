// MathJax configuration for formulas written as $...$ / $$...$$ in the docs.
// pymdownx.arithmatex (generic mode) wraps them in elements with the class
// "arithmatex"; only those are typeset. See
// https://squidfunk.github.io/mkdocs-material/reference/math/#mathjax
window.MathJax = {
  tex: {
    inlineMath: [["\\(", "\\)"]],
    displayMath: [["\\[", "\\]"]],
    processEscapes: true,
    processEnvironments: true
  },
  options: {
    ignoreHtmlClass: ".*|",
    processHtmlClass: "arithmatex"
  }
};

// Typeset whenever Material for MkDocs reports a (new) page.
document$.subscribe(() => {
  MathJax.startup.output.clearCache();
  MathJax.typesetClear();
  MathJax.texReset();
  MathJax.typesetPromise();
});

// pymdownx.arithmatex wraps inline and block expressions in two-character delimiters.
if (window.katex) {
  for (const expression of document.querySelectorAll('.story .arithmatex')) {
    const tex = expression.textContent.trim().slice(2, -2);
    katex.render(tex, expression, {
      displayMode: expression.tagName === 'DIV',
      throwOnError: false,
      trust: false,
    });
  }
}

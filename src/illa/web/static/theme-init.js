(function () {
  try {
    var saved = localStorage.getItem('theme-mode') || localStorage.getItem('theme');
    if (saved === 'light' || saved === 'dark') {
      document.documentElement.dataset.theme = saved;
    }
  } catch (e) {}
})();

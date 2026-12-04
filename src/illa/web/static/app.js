(function () {
  var root = document.documentElement;
  var announcer;

  function announce(message) {
    if (!announcer) return;
    announcer.textContent = '';
    window.setTimeout(function () { announcer.textContent = message; }, 20);
  }

  function updateUnreadCount() {
    document.querySelectorAll('a[href="/unread"] .count, .mobile-nav a[href="/unread"] span').forEach(function (el) {
      var count = parseInt(el.textContent, 10);
      if (!isNaN(count)) el.textContent = Math.max(0, count - 1);
    });
  }

  function addUnreadEmptyState(stream) {
    if (!stream || stream.querySelector('.entry')) return;
    var unreadBadge = document.querySelector('a[href="/unread"] .count');
    var left = unreadBadge ? parseInt(unreadBadge.textContent, 10) : 0;
    if (!isNaN(left) && left > 0) {
      window.location.reload();
      return;
    }
    stream.innerHTML = '<div class="empty-state" data-empty-state><h2>目前还没有远方传来的消息。</h2></div>';
  }

  document.addEventListener('click', function (event) {
    var button = event.target.closest('.entry__read-btn');
    if (!button || button.disabled) return;
    button.disabled = true;
    button.setAttribute('aria-busy', 'true');
    var entry = button.closest('.entry');
    var stream = button.closest('[data-stream]');

    fetch('/article/' + button.dataset.articleId + '/read', { method: 'POST' })
      .then(function (response) {
        if (!response.ok) throw new Error('request failed');
        updateUnreadCount();
        announce('已标为已读');
        if (!entry) return;
        if (document.body.dataset.view === 'unread') {
          entry.classList.add('is-fading');
          var delay = window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 0 : 190;
          window.setTimeout(function () { entry.remove(); addUnreadEmptyState(stream); }, delay);
        } else {
          entry.classList.add('is-read');
          entry.classList.remove('is-unread');
          button.remove();
        }
      })
      .catch(function () {
        button.disabled = false;
        button.removeAttribute('aria-busy');
        announce('未能标为已读，请稍后再试');
      });
  });

  function preferredTheme() {
    var saved = null;
    try { saved = localStorage.getItem('theme-mode') || localStorage.getItem('theme'); } catch (error) {}
    if (saved === 'light' || saved === 'dark') return saved;
    return window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
  }

  function setTheme(mode, persist) {
    if (mode !== 'light' && mode !== 'dark') mode = preferredTheme();
    root.dataset.theme = mode;
    var dark = mode === 'dark';
    document.querySelectorAll('[data-theme-toggle]').forEach(function (button) {
      button.setAttribute('aria-pressed', dark ? 'true' : 'false');
      button.setAttribute('aria-label', dark ? '切到浅色' : '切到深色');
      var label = button.querySelector('[data-theme-label]');
      if (label) label.textContent = dark ? '深色' : '浅色';
    });
    if (persist) {
      try {
        localStorage.setItem('theme-mode', mode);
        localStorage.removeItem('theme');
      } catch (error) {}
    }
  }

  function relativeTime(value) {
    if (!value) return '';
    var date = new Date(value.endsWith('Z') || /[+-]\d\d:\d\d$/.test(value) ? value : value + 'Z');
    if (isNaN(date.getTime())) return '';
    var seconds = Math.max(0, Math.floor((Date.now() - date.getTime()) / 1000));
    if (seconds < 90) return '刚刚';
    if (seconds < 3600) return Math.floor(seconds / 60) + ' 分钟前';
    if (seconds < 86400) return Math.floor(seconds / 3600) + ' 小时前';
    if (seconds < 172800) return '昨天';
    return Math.floor(seconds / 86400) + ' 天前';
  }

  function renderSync(data) {
    var bar = document.querySelector('[data-sync]');
    if (!bar) return;
    var label = bar.querySelector('[data-sync-label]');
    var meta = bar.querySelector('[data-sync-meta]');
    var text;
    if (!data.feed_count) text = '等待同步信源';
    else if (data.ai && data.ai.failed) text = '翻译/速览待重试 ' + data.ai.failed + ' 篇';
    else if (data.ai && data.ai.pending) text = '等待整理 ' + data.ai.pending + ' 篇速览';
    else if (data.last_fetched_at) text = relativeTime(data.last_fetched_at) + '已同步';
    else text = '就绪';
    if (label) label.textContent = text;
    if (meta) meta.textContent = data.feed_count + ' 个信源 · ' + (data.event_count || 0) + ' 个热点事件';
  }

  var pollTimer = null;
  function pollSync() {
    if (document.hidden) return;
    fetch('/api/refresh-status', { cache: 'no-store' })
      .then(function (response) {
        if (response.status === 401 && pollTimer) {
          window.clearInterval(pollTimer);
          pollTimer = null;
          throw new Error('unauthorized');
        }
        if (!response.ok) throw new Error();
        return response.json();
      })
      .then(renderSync)
      .catch(function () {});
  }

  document.addEventListener('keydown', function (event) {
    if (event.key !== '/' || event.ctrlKey || event.metaKey || event.altKey) return;
    var tag = event.target && event.target.tagName ? event.target.tagName.toLowerCase() : '';
    if (tag === 'input' || tag === 'textarea' || tag === 'select' || (event.target && event.target.isContentEditable)) return;
    var input = document.getElementById('desktop-search');
    if (input && input.offsetParent !== null) {
      event.preventDefault();
      input.focus();
      input.select();
    }
  });

  document.addEventListener('DOMContentLoaded', function () {
    announcer = document.getElementById('action-announcer');
    setTheme(preferredTheme(), false);
    document.querySelectorAll('[data-theme-toggle]').forEach(function (button) {
      button.addEventListener('click', function () {
        setTheme(root.dataset.theme === 'dark' ? 'light' : 'dark', true);
      });
    });

    var langToggle = document.querySelector('.lang-toggle');
    if (langToggle) {
      var buttons = langToggle.querySelectorAll('button');
      buttons.forEach(function (button) {
        button.addEventListener('click', function () {
          buttons.forEach(function (item) {
            var active = item === button;
            item.classList.toggle('is-active', active);
            item.setAttribute('aria-pressed', active ? 'true' : 'false');
          });
          document.querySelectorAll('[data-body]').forEach(function (body) {
            body.hidden = body.dataset.body !== button.dataset.lang;
          });
        });
      });
    }

    pollTimer = window.setInterval(pollSync, 20000);
  });
})();

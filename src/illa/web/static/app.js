(function () {
  var root = document.documentElement;
  var announcer;
  var isEn = (root.dataset.lang || 'zh') === 'en';

  function announce(message) {
    if (!announcer) return;
    announcer.textContent = '';
    window.setTimeout(function () { announcer.textContent = message; }, 20);
  }

  function updateUnreadCount() {
    document.querySelectorAll('a[href="/unread"] .count, .mobile-dock a[href="/unread"] .mobile-dock__badge').forEach(function (el) {
      var raw = el.textContent.trim();
      if (raw === '99+') return;
      var count = parseInt(raw, 10);
      if (!isNaN(count)) {
        var next = Math.max(0, count - 1);
        el.textContent = next;
        if (next === 0 && el.classList.contains('mobile-dock__badge')) {
          el.remove();
        }
      }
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
    stream.innerHTML = isEn
      ? '<div class="empty-state" data-empty-state><span class="empty-state__signal" aria-hidden="true"></span><h2>No unread articles.</h2><p>All incoming articles have been read.</p></div>'
      : '<div class="empty-state" data-empty-state><span class="empty-state__signal" aria-hidden="true"></span><h2>目前还没有远方传来的消息。</h2><p>所有新文章已阅毕，保持静默观测。</p></div>';
  }

  document.addEventListener('click', function (event) {
    var segThemeBtn = event.target.closest('[data-theme-set]');
    if (segThemeBtn) {
      setTheme(segThemeBtn.dataset.themeSet, true);
      return;
    }

    var themeBtn = event.target.closest('[data-theme-toggle]');
    if (themeBtn) {
      setTheme(root.dataset.theme === 'dark' ? 'light' : 'dark', true);
      return;
    }

    var button = event.target.closest('.entry__read-btn');
    if (button && !button.disabled) {
      button.disabled = true;
      button.setAttribute('aria-busy', 'true');
      var entry = button.closest('.entry');
      var stream = button.closest('[data-stream]');

      fetch('/article/' + button.dataset.articleId + '/read', { method: 'POST' })
        .then(function (response) {
          if (!response.ok) throw new Error('request failed');
          updateUnreadCount();
          announce(isEn ? 'Marked as read' : '已标为已读');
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
          announce(isEn ? 'Failed to mark as read' : '未能标为已读，请稍后再试');
        });
      return;
    }

    var mobileMenu = document.querySelector('.mobile-tools[open]');
    if (mobileMenu && !mobileMenu.contains(event.target)) {
      mobileMenu.removeAttribute('open');
    }
  });

  function savedThemePref() {
    var saved = null;
    try { saved = localStorage.getItem('theme-mode') || localStorage.getItem('theme'); } catch (error) {}
    if (saved === 'light' || saved === 'dark') return saved;
    return 'system';
  }

  function setTheme(mode, persist) {
    if (mode !== 'light' && mode !== 'dark' && mode !== 'system') mode = savedThemePref();
    if (mode === 'system') {
      delete root.dataset.theme;
    } else {
      root.dataset.theme = mode;
    }
    document.querySelectorAll('[data-theme-set]').forEach(function (button) {
      var active = button.dataset.themeSet === mode;
      button.classList.toggle('is-active', active);
      button.setAttribute('aria-pressed', active ? 'true' : 'false');
    });
    if (persist) {
      try {
        if (mode === 'system') {
          localStorage.removeItem('theme-mode');
        } else {
          localStorage.setItem('theme-mode', mode);
        }
        localStorage.removeItem('theme');
      } catch (error) {}
    }
  }

  function relativeTime(value) {
    if (!value) return '';
    var date = new Date(value.endsWith('Z') || /[+-]\d\d:\d\d$/.test(value) ? value : value + 'Z');
    if (isNaN(date.getTime())) return '';
    var seconds = Math.max(0, Math.floor((Date.now() - date.getTime()) / 1000));
    if (isEn) {
      if (seconds < 90) return 'Just now';
      if (seconds < 3600) return Math.floor(seconds / 60) + 'm ago';
      if (seconds < 86400) return Math.floor(seconds / 3600) + 'h ago';
      if (seconds < 172800) return 'Yesterday';
      return Math.floor(seconds / 86400) + 'd ago';
    }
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
    if (isEn) {
      if (!data.feed_count) text = 'Waiting for sources';
      else if (data.ai && data.ai.failed) text = 'Retry pending: ' + data.ai.failed;
      else if (data.ai && data.ai.pending) text = 'Processing: ' + data.ai.pending;
      else if (data.last_fetched_at) text = relativeTime(data.last_fetched_at) + ' synced';
      else text = 'Ready';
      if (meta) meta.textContent = data.feed_count + ' sources · ' + (data.event_count || 0) + ' events';
    } else {
      if (!data.feed_count) text = '等待同步信源';
      else if (data.ai && data.ai.failed) text = '翻译/速览待重试 ' + data.ai.failed + ' 篇';
      else if (data.ai && data.ai.pending) text = '等待整理 ' + data.ai.pending + ' 篇速览';
      else if (data.last_fetched_at) text = relativeTime(data.last_fetched_at) + '已同步';
      else text = '就绪';
      if (meta) meta.textContent = data.feed_count + ' 源 · ' + (data.event_count || 0) + ' 热点';
    }
    if (label) label.textContent = text;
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
    if (event.key === 'Escape') {
      var mobileMenu = document.querySelector('.mobile-tools[open]');
      if (mobileMenu) mobileMenu.removeAttribute('open');
      return;
    }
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
    setTheme(savedThemePref(), false);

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

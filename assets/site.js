const themeButton = document.querySelector('.theme-toggle');
const systemTheme = window.matchMedia('(prefers-color-scheme: dark)');
function isDark() {
  return document.documentElement.dataset.theme
    ? document.documentElement.dataset.theme === 'dark'
    : systemTheme.matches;
}
function updateThemeLabel() {
  themeButton.setAttribute('aria-label', `Switch to ${isDark() ? 'light' : 'dark'} theme`);
}
if (themeButton) {
  themeButton.hidden = false;
  updateThemeLabel();
  themeButton.addEventListener('click', () => {
    const theme = isDark() ? 'light' : 'dark';
    document.documentElement.dataset.theme = theme;
    try { localStorage.setItem('theme', theme); } catch (_) { /* The toggle still works. */ }
    updateThemeLabel();
  });
  systemTheme.addEventListener('change', updateThemeLabel);
}
// Ordinary anchor links continue to work without JavaScript.
if ('IntersectionObserver' in window) {
  const links = [...document.querySelectorAll('nav a')];
  const observer = new IntersectionObserver(entries => {
    for (const entry of entries) {
      if (!entry.isIntersecting) continue;
      for (const link of links) {
        if (link.hash === `#${entry.target.id}`) link.setAttribute('aria-current', 'location');
        else link.removeAttribute('aria-current');
      }
    }
  }, { rootMargin: '-15% 0px -65% 0px', threshold: 0 });
  document.querySelectorAll('main section[id]').forEach(section => observer.observe(section));
}

// ---- Video players: autoplay muted clips only while visible; respect reduced motion and data saving. ----
const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
const saveData = navigator.connection && navigator.connection.saveData;
const autoplayAllowed = () => !reducedMotion.matches && !saveData;

function enterFullscreen(video) {
  if (video.requestFullscreen) {
    video.controls = true;
    video.requestFullscreen().catch(() => { video.controls = false; });
  } else if (video.webkitEnterFullscreen) {
    video.webkitEnterFullscreen(); // iOS Safari shows its own controls.
  }
}
document.addEventListener('fullscreenchange', () => {
  if (!document.fullscreenElement) {
    document.querySelectorAll('[data-player] video').forEach(v => { v.controls = false; });
  }
});

const players = [...document.querySelectorAll('[data-player]')];
players.forEach(player => {
  const video = player.querySelector('video');
  const ui = player.querySelector('.player-ui');
  const toggle = player.querySelector('.player-toggle');
  const expand = player.querySelector('.player-expand');
  const caption = player.querySelector('.player-caption');
  const tabs = [...player.querySelectorAll('.clip-tabs [data-src]')];
  player.userPaused = !autoplayAllowed();

  // Custom controls replace the native ones once JavaScript is running.
  video.controls = false;
  ui.hidden = false;
  const sync = () => {
    const paused = video.paused;
    player.classList.toggle('is-paused', paused);
    toggle.setAttribute('aria-label', paused ? 'Play video' : 'Pause video');
  };
  video.addEventListener('play', sync);
  video.addEventListener('pause', sync);
  sync();

  const play = () => { const p = video.play(); if (p) p.catch(() => sync()); };
  toggle.addEventListener('click', () => {
    if (video.paused) { player.userPaused = false; play(); }
    else { player.userPaused = true; video.pause(); }
  });
  video.addEventListener('click', () => toggle.click());
  expand.addEventListener('click', () => enterFullscreen(video));

  tabs.forEach(tab => tab.addEventListener('click', event => {
    event.preventDefault();
    if (tab.getAttribute('aria-current') === 'true') return;
    tabs.forEach(t => t.removeAttribute('aria-current'));
    tab.setAttribute('aria-current', 'true');
    video.poster = tab.dataset.poster;
    video.src = tab.dataset.src;
    caption.textContent = tab.dataset.caption;
    player.userPaused = false;
    play();
  }));
});

if ('IntersectionObserver' in window) {
  const videoObserver = new IntersectionObserver(entries => {
    for (const entry of entries) {
      const player = entry.target.closest('[data-player]');
      const video = player ? player.querySelector('video') : entry.target;
      const userPaused = player ? player.userPaused : !autoplayAllowed();
      if (entry.isIntersecting && entry.intersectionRatio >= 0.35 && !userPaused) {
        video.preload = 'auto';
        const p = video.play(); if (p) p.catch(() => {});
      } else if (!entry.isIntersecting || entry.intersectionRatio < 0.35) {
        video.pause();
      }
    }
  }, { threshold: [0, 0.35, 0.7] });
  players.forEach(p => videoObserver.observe(p.querySelector('.player-frame')));
  document.querySelectorAll('.autoplay-clip').forEach(v => videoObserver.observe(v));

  // Gentle entrance for feature rows and cards.
  if (!reducedMotion.matches) {
    const revealObserver = new IntersectionObserver(entries => {
      for (const entry of entries) {
        if (entry.isIntersecting) { entry.target.classList.add('is-visible'); revealObserver.unobserve(entry.target); }
      }
    }, { rootMargin: '0px 0px -8% 0px' });
    document.querySelectorAll('.feature, .project-card, .news-item, .publication, .experience').forEach(el => {
      const rect = el.getBoundingClientRect();
      if (rect.top > window.innerHeight) { el.classList.add('reveal'); revealObserver.observe(el); }
    });
  }
}
// Hero clip: without JS it simply shows its poster; play when allowed.
document.querySelectorAll('.autoplay-clip').forEach(v => {
  if (!autoplayAllowed()) v.controls = true;
});

// ---- Publication filters (all publications stay visible without JavaScript). ----
const filterBar = document.querySelector('.pub-filters');
if (filterBar) {
  const buttons = [...filterBar.querySelectorAll('button')];
  const pubs = [...document.querySelectorAll('.publication-list .publication')];
  filterBar.hidden = false;
  buttons.forEach(button => button.addEventListener('click', () => {
    const filter = button.dataset.filter;
    buttons.forEach(b => b.setAttribute('aria-pressed', String(b === button)));
    let first = true;
    pubs.forEach(pub => {
      const show = filter === 'all' || (pub.dataset.tags || '').split(' ').includes(filter);
      pub.hidden = !show;
      pub.classList.toggle('is-first-visible', show && first);
      if (show) { first = false; pub.classList.add('is-visible'); }
    });
  }));
}

// ---- News: show the latest five, with a button for the rest (all visible without JavaScript). ----
const newsList = document.querySelector('.news-list');
const newsMore = document.querySelector('.news-more');
if (newsList && newsMore) {
  const items = [...newsList.children];
  const shown = 5;
  if (items.length > shown) {
    items.forEach((item, i) => {
      item.classList.toggle('is-extra', i >= shown);
      item.classList.toggle('is-last-shown', i === shown - 1);
    });
    newsList.classList.add('is-collapsed');
    newsMore.hidden = false;
    newsMore.textContent = `Show all ${items.length} updates`;
    newsMore.addEventListener('click', () => {
      const collapsed = newsList.classList.toggle('is-collapsed');
      newsMore.setAttribute('aria-expanded', String(!collapsed));
      newsMore.textContent = collapsed ? `Show all ${items.length} updates` : 'Show fewer updates';
      if (collapsed) newsList.closest('section').scrollIntoView({ block: 'start' });
    });
  }
}

/**
 * module-2.js — Reacher-v5 simulation stream
 *
 * Manages the SSE stream to /api/simulation/stream, torque sliders,
 * auto-retry on error, and the fullscreen expand overlay.
 */
'use strict';

(() => {
  const startBtn    = document.getElementById('m2-start-btn');
  const stopBtn     = document.getElementById('m2-stop-btn');
  const expandBtn   = document.getElementById('m2-expand-btn');
  const frameImg    = document.getElementById('m2-frame');
  const status      = document.getElementById('m2-status');
  const sliders     = document.getElementById('m2-sliders');
  const legend      = document.getElementById('m2-legend');
  const t0Input     = document.getElementById('m2-torque0');
  const t1Input     = document.getElementById('m2-torque1');
  const t0Val       = document.getElementById('m2-torque0-val');
  const t1Val       = document.getElementById('m2-torque1-val');
  const overlay     = document.getElementById('m2-overlay');
  const overlayImg  = document.getElementById('m2-overlay-img');
  const overlayClose = document.getElementById('m2-overlay-close');

  let es = null;
  let reconnectTimer = null;
  let isRunning = false;

  function currentAction() {
    return `${parseFloat(t0Input.value).toFixed(3)},${parseFloat(t1Input.value).toFixed(3)}`;
  }

  function openStream() {
    if (es) { es.close(); es = null; }
    clearTimeout(reconnectTimer);
    status.textContent = 'Connecting\u2026';
    // Stop any existing worker first so the lock is free before we connect
    fetch('/api/simulation/stop', { method: 'POST', signal: AbortSignal.timeout(1000) })
      .catch(() => {})
      .finally(() => {
        es = new EventSource(`/api/simulation/stream?action=${currentAction()}`);
        _bindEs();
      });
  }

  function _bindEs() {
    es.onmessage = (e) => {
      // Frames are tagged "gpu|<b64>" or "software|<b64>" by the server.
      const pipeIdx = e.data.indexOf('|');
      const renderMode = pipeIdx > -1 ? e.data.substring(0, pipeIdx) : 'gpu';
      const b64 = pipeIdx > -1 ? e.data.substring(pipeIdx + 1) : e.data;

      const src = 'data:image/jpeg;base64,' + b64;
      frameImg.src = src;
      if (overlay.open) overlayImg.src = src;   // keep dialog fresh while open

      // Detect the "Simulation busy" sentinel frame — tagged "software|" with
      // a specific small size. Use both the tag and size to avoid false positives.
      if (renderMode === 'software' && b64.length < 8000) {
        // Small frame = busy sentinel — stop the retry loop immediately
        isRunning = false;
        startBtn.disabled  = false;
        stopBtn.disabled   = true;
        expandBtn.disabled = true;
        sliders.style.display = 'none';
        legend.style.display  = 'none';
        frameImg.src = src;
        status.textContent = 'Simulation busy \u2014 another stream is running. Stop any active simulation, then click Start again.';
        if (es) { es.close(); es = null; }
        return;
      }

      const renderBadge = renderMode === 'software'
        ? '  \u00b7  \u26a0\ufe0f software render (no GPU)'
        : '';
      // First real frame arrived — re-enable Start so the user can restart if needed
      startBtn.disabled = false;
      status.textContent =
        `Streaming at ~20 fps  |  \u03c4\u2081=${t0Input.value}  \u03c4\u2082=${t1Input.value}${renderBadge}`;
    };

    es.onerror = () => {
      status.textContent = 'Stream error \u2014 is the server running?';
      if (es) { es.close(); es = null; }
      if (isRunning) {
        reconnectTimer = setTimeout(openStream, 2000);
      } else {
        startBtn.disabled  = false;
        stopBtn.disabled   = true;
        expandBtn.disabled = true;
        sliders.style.display = 'none';
        legend.style.display  = 'none';
      }
    };
  }

  startBtn.addEventListener('click', () => {
    isRunning = true;
    startBtn.disabled  = true;     // prevent double-click while connecting
    stopBtn.disabled   = false;
    expandBtn.disabled = false;
    sliders.style.display = 'flex';
    legend.style.display  = 'flex';
    openStream();
  });

  stopBtn.addEventListener('click', async () => {
    isRunning = false;
    clearTimeout(reconnectTimer);
    // Signal server worker to stop before closing SSE — ensures lock releases promptly
    try {
      await fetch('/api/simulation/stop', { method: 'POST', signal: AbortSignal.timeout(2000) });
    } catch (_) {}
    if (es) { es.close(); es = null; }
    frameImg.src = '';
    if (overlay.open) {
      overlay.close();
      overlayImg.src = '';
    }
    status.textContent = 'Simulation stopped.';
    startBtn.disabled  = false;
    stopBtn.disabled   = true;
    expandBtn.disabled = true;
    sliders.style.display = 'none';
    legend.style.display  = 'none';
    t0Input.value = '0'; t0Val.textContent = '0.00';
    t1Input.value = '0'; t1Val.textContent = '0.00';
  });

  // Sliders — send action update directly without reconnecting
  function onSliderChange() {
    t0Val.textContent = parseFloat(t0Input.value).toFixed(2);
    t1Val.textContent = parseFloat(t1Input.value).toFixed(2);
    if (!isRunning) return;
    fetch('/api/simulation/action', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ action: [parseFloat(t0Input.value), parseFloat(t1Input.value)] }),
      signal: AbortSignal.timeout(300),
    }).catch(() => {});
  }
  t0Input.addEventListener('input', onSliderChange);
  t1Input.addEventListener('input', onSliderChange);

  // Expand overlay — native <dialog> for focus-trap, Esc, and backdrop
  function showOverlay() {
    if (frameImg.src && frameImg.src !== window.location.href) {
      overlayImg.src = frameImg.src;
      overlay.showModal();
    }
  }
  function closeOverlay() {
    overlay.close();
    overlayImg.src = '';
  }

  expandBtn.addEventListener('click', showOverlay);
  frameImg.addEventListener('click', () => { if (isRunning) showOverlay(); });
  overlayClose.addEventListener('click', closeOverlay);
  // Clicking the backdrop (outside the dialog content) also closes
  overlay.addEventListener('click', (e) => { if (e.target === overlay) closeOverlay(); });
  // Esc is handled automatically by the browser for <dialog>; sync our state:
  overlay.addEventListener('close', () => { overlayImg.src = ''; });
})();

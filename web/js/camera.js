// ===== The table camera, in the bar app: which recording it watches, whether the table is calibrated, start and stop,
// and what it is doing now. =====
// A camera belongs to a table and runs on the server: it watches a recording ball by ball and scores every shot (the
// shots then reach every screen as part of the game). This panel only sets it up and shows how it is doing; it keeps
// nothing of its own. It uses the page helpers (S, toast, pinned) inside functions, so it can load before app.js.
//
//   const cam = CameraView.mount(el, { table: 'T1' });   cam.running() -> ['T1']   cam.stopAll()   cam.destroy()
var CameraView = (function () {
  const STATES = {   // what the server says -> the label and the colour of the pill (the same pills the table cards use)
    off: ['free', 'Off'], running: ['play', 'Watching'], finished: ['wait', 'Finished the recording'],
    stopped: ['wait', 'Stopped'], failed: ['alert', 'Stopped by an error'],
  };
  const mmss2 = s => Math.floor(s / 60) + ':' + String(Math.floor(s % 60)).padStart(2, '0');
  const e = s => String(s == null ? '' : s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

  // One request. A staff PIN is asked for if the server wants it (pinned is in app.js). Resolves {ok, status, body}.
  async function call(url, method, payload) {
    const r = await pinned(h => fetch(url, { method: method || 'GET', cache: 'no-store', headers: Object.assign(payload ? { 'Content-Type': 'application/json' } : {}, h), body: payload ? JSON.stringify(payload) : undefined }), pinRefusedByStatus);
    let body = null; try { body = await r.json(); } catch (err) { /* no body */ }
    return { ok: r.ok, status: r.status, body };
  }
  const why = r => (r.body && (typeof r.body.detail === 'string' ? r.body.detail : Array.isArray(r.body.detail) ? r.body.detail.map(d => d.msg).join('; ') : '')) || 'The server said no (' + r.status + ').';
  const tablesNow = () => ((S.state && S.state.tables) || []);
  const running = () => tablesNow().filter(t => t.camLive).map(t => t.id);

  function mount(el, opts) {
    opts = opts || {};
    let table = opts.table || 'T1', timer = null, detections = null, busy = false;
    el.innerHTML = `<section class="biz-card camsetup" aria-label="Camera">
      <div class="biz-hd"><span class="sign">Table camera</span><span class="st free" data-cstate role="status">Off</span></div>
      <p class="dim" style="font-size:14px">The camera watches a recording of the table from above, follows every ball and scores each shot. Mount it, calibrate the table once, then start it.</p>
      <div class="biz-f"><label for="camTable">Table</label><select id="camTable"></select></div>
      <div class="biz-f"><label for="camPath">Recording to watch</label>
        <div class="biz-row"><input id="camPath" maxlength="300" placeholder="test_videos/demo.mp4" autocomplete="off" spellcheck="false" style="flex:1;min-width:200px"><button class="b" type="button" data-cam="save">Save</button></div>
        <small data-csrc>No recording chosen yet.</small></div>
      <div class="biz-f"><label>Table calibration</label>
        <div class="biz-row"><span data-ccal style="flex:1;min-width:160px">Checking…</span><button class="b" type="button" data-cam="calibrate">Calibrate this table</button></div>
        <small>Opens in a new tab: click the four corners of the cloth once.</small></div>
      <div class="biz-f"><label for="camSpeed">How fast to watch</label><select id="camSpeed"><option value="1">As recorded</option><option value="4">4 times faster</option><option value="">As fast as possible</option></select></div>
      <label class="biz-chk" data-cdetwrap hidden><input type="checkbox" id="camDet"> Use the saved ball detections for this recording (much faster)</label>
      <div class="biz-row"><button class="b go big" type="button" data-cam="start">Start the camera</button><button class="b big" type="button" data-cam="stop">Stop</button></div>
      <p class="dim" data-cerr role="status" style="font-size:13.5px"></p>
      <img data-cimg alt="The table from above, as the camera saw it after the last shot" hidden style="width:100%;border-radius:10px">
    </section>`;
    const q = s => el.querySelector(s);
    const sel = q('#camTable');
    const fillTables = () => {
      const ts = tablesNow(); if (!ts.length) return;
      const sig = ts.map(t => t.id + t.name).join('|'); if (sel.dataset.sig === sig) return; sel.dataset.sig = sig;
      sel.innerHTML = ts.map(t => `<option value="${e(t.id)}"${t.id === table ? ' selected' : ''}>${e(t.name)}${t.ref ? ' (camera, rated)' : ''}</option>`).join('');
    };
    const err = msg => { q('[data-cerr]').textContent = msg || ''; };

    async function refresh() {
      if (!el.isConnected || document.hidden || busy) return;
      fillTables();
      const [src, cal, cam] = await Promise.all([call(`/api/tables/${table}/source`), call(`/api/tables/${table}/calibration`), call(`/api/tables/${table}/camera`)]);
      if (!el.isConnected) return;
      const s = src.body && src.body.source, info = src.body && src.body.info;
      if (document.activeElement !== q('#camPath')) q('#camPath').value = s ? s.path.replace(/^.*\/(test_videos\/|data\/)/, '$1') : '';
      q('[data-csrc]').textContent = s ? (info ? `${info.width}×${info.height}, ${info.fps.toFixed(0)} frames a second, ${mmss2(info.duration_s)} long.` : 'That file can’t be read right now.') : 'No recording chosen yet.';
      detections = src.body && src.body.detections || null;
      q('[data-cdetwrap]').hidden = !detections;
      const c = cal.body || {};
      q('[data-ccal]').textContent = c.calibrated ? 'Calibrated' + (c.table_size ? ' (' + c.table_size.replace('ft', ' ft') + ' table)' : '') + (c.problems && c.problems.length ? ' · check: ' + c.problems.join('; ') : '') : 'Not calibrated yet';
      const st = (cam.body && cam.body.state) || 'off', [cls, label] = STATES[st] || STATES.off;
      const pill = q('[data-cstate]'); pill.className = 'st ' + cls;
      pill.textContent = label + (st === 'running' || st === 'finished' ? ' · ' + (cam.body.shots || 0) + ' shot' + (cam.body.shots === 1 ? '' : 's') + (st === 'running' ? ' · ' + mmss2(cam.body.videoTime || 0) : '') : '');
      if (st === 'failed' && cam.body.error) err(cam.body.error);
      q('[data-cam="start"]').disabled = st === 'running';
      q('[data-cam="stop"]').disabled = st !== 'running';
      const t = tablesNow().find(x => x.id === table), img = q('[data-cimg]');
      if (t && t.frameAt) { const u = `/api/tables/${table}/frame.jpg?at=${t.frameAt}`; if (img.getAttribute('src') !== u) img.src = u; img.hidden = false; } else img.hidden = true;
    }

    sel.addEventListener('change', () => { table = sel.value; err(''); refresh(); });
    el.addEventListener('click', async ev => {
      const b = ev.target.closest('[data-cam]'); if (!b || b.disabled) return;
      const what = b.dataset.cam; err(''); busy = true;
      try {
        if (what === 'save') {
          const path = q('#camPath').value.trim(); if (!path) { err('Type the path of a recording first.'); return; }
          const r = await call(`/api/tables/${table}/source`, 'PUT', { kind: 'file', path });
          if (!r.ok) err(why(r)); else toast('Recording saved.');
        } else if (what === 'calibrate') window.open('/calibrate?table=' + encodeURIComponent(table), '_blank', 'noopener');
        else if (what === 'start') {
          const speed = q('#camSpeed').value, payload = { action: 'start' };
          if (speed) payload.speed = Number(speed);
          if (detections && q('#camDet').checked) payload.detections = detections;
          const r = await call(`/api/tables/${table}/camera`, 'POST', payload);
          if (!r.ok) err(why(r)); else toast('The camera is on.');
        } else if (what === 'stop') { const r = await call(`/api/tables/${table}/camera`, 'POST', { action: 'stop' }); if (!r.ok) err(why(r)); else toast('Camera stopped. Games go on without the camera referee.'); }
      } finally { busy = false; refresh(); }
    });
    timer = setInterval(refresh, 2000); refresh();
    return {
      running,
      stopAll() { running().forEach(id => call(`/api/tables/${id}/camera`, 'POST', { action: 'stop' })); },
      destroy() { clearInterval(timer); el.innerHTML = ''; },
    };
  }
  return { mount, running };
})();

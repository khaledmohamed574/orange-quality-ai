document.addEventListener('DOMContentLoaded', () => {
  const createBtn = document.getElementById('createSessionBtn');
  const sessionInfo = document.getElementById('sessionInfo');
  const sessionIdSpan = document.getElementById('sessionId');
  const uploadForm = document.getElementById('uploadForm');
  const startBtn = document.getElementById('startBtn');
  const stopBtn = document.getElementById('stopBtn');
  const statusLog = document.getElementById('statusLog');
  const liveLog = document.getElementById('liveLog');
  let ws = null;
  let currentSession = null;

  const log = (msg) => {
    const ts = new Date().toLocaleTimeString();
    liveLog.textContent += `[${ts}] ${msg}\n`;
    liveLog.scrollTop = liveLog.scrollHeight;
  };

  createBtn.addEventListener('click', async () => {
    const resp = await fetch('/api/sessions', {method: 'POST'});
    const data = await resp.json();
    currentSession = data.session_id;
    sessionIdSpan.textContent = currentSession;
    sessionInfo.classList.remove('d-none');
    log(`Created session ${currentSession}`);
  });

  uploadForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    const fileInput = uploadForm.querySelector('input[name="file"]');
    const file = fileInput.files[0];
    const formData = new FormData();
    formData.append('file', file);
    const resp = await fetch(`/api/sessions/${currentSession}/upload`, {
      method: 'POST',
      body: formData,
    });
    const data = await resp.json();
    log(`Uploaded ${data.filename}`);
    startBtn.disabled = false;
  });

  startBtn.addEventListener('click', async () => {
    // Determine source filename from previously uploaded file (stored on server side)
    const resp = await fetch(`/api/sessions/${currentSession}/start`, {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({source: ''}), // empty means webcam or previously uploaded file; server picks uploaded file name if exists
    });
    await resp.json();
    log('Inference started');
    startBtn.disabled = true;
    stopBtn.disabled = false;
    // Open WebSocket for live updates
    ws = new WebSocket(`ws://${location.host}/ws/${currentSession}`);
    ws.onmessage = (event) => {
      const payload = JSON.parse(event.data);
      log(`Update: ${JSON.stringify(payload)}`);
    };
    ws.onclose = () => log('WebSocket closed');
  });

  stopBtn.addEventListener('click', async () => {
    await fetch(`/api/sessions/${currentSession}/stop`, {method: 'POST'});
    log('Stop requested');
    stopBtn.disabled = true;
    if (ws) ws.close();
  });
});

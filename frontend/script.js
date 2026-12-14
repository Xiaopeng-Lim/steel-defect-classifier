/* 前端逻辑：选图 → 校验 → 预览 → 调用 /predict → 渲染结果。所有类别与置信度均来自后端模型输出。 */
const MAX_BYTES = 10 * 1024 * 1024;
const ALLOWED = ['image/jpeg', 'image/png', 'image/bmp', 'image/webp'];

const el = (id) => document.getElementById(id);
const dropzone = el('dropzone');
const fileInput = el('file-input');
const preview = el('preview');
const dropzoneEmpty = el('dropzone-empty');
const loadingMask = el('loading-mask');
const btnPick = el('btn-pick');
const btnPredict = el('btn-predict');
const btnReset = el('btn-reset');
const msg = el('msg');

let currentFile = null;

/* ------------------------------ 服务状态 ------------------------------ */
async function boot() {
  try {
    const res = await fetch('/model-info');
    if (!res.ok) throw new Error('模型信息接口不可用');
    const info = await res.json();
    el('status-dot').className = 'dot dot-ok';
    el('status-text').textContent = '推理服务在线';
    el('model-version').textContent = `模型版本 ${info.model_version}`;
    el('mi-arch').textContent = info.model_name;
    el('mi-params').textContent = `${info.params_million} M`;
    el('mi-size').textContent = `3 × ${info.img_size} × ${info.img_size}`;
    el('mi-device').textContent = info.device;
    el('mi-epoch').textContent = `Epoch ${info.best_epoch}`;
    el('class-list').innerHTML = info.classes
      .map((c) => `<li><code>${c.en}</code><span>${c.cn}</span></li>`)
      .join('');
  } catch (err) {
    el('status-dot').className = 'dot dot-err';
    el('status-text').textContent = '推理服务未连接';
  }
  loadSamples();
}

async function loadSamples() {
  try {
    const res = await fetch('/samples');
    const data = await res.json();
    el('sample-list').innerHTML = data.samples.slice(0, 6).map((s) => `
      <div class="sample-item" data-url="${s.url}" data-name="${s.name}" title="${s.class_cn}">
        <img src="${s.url}" alt="${s.class_cn}" />
        <span>${s.class_cn}</span>
      </div>`).join('');
    el('sample-list').querySelectorAll('.sample-item').forEach((node) => {
      node.addEventListener('click', () => pickSample(node.dataset.url, node.dataset.name));
    });
    // 支持 ?sample=文件名 直链，便于演示与截图时一键复现同一次推理
    const wanted = new URLSearchParams(location.search).get('sample');
    if (wanted) pickSample(`/sample/${encodeURIComponent(wanted)}`, wanted);
    else if (new URLSearchParams(location.search).get('demo')) {
      const first = data.samples[0];
      if (first) pickSample(first.url, first.name);
    }
  } catch (err) {
    /* 样例图失败不阻塞主流程 */
  }
}

async function pickSample(url, name) {
  try {
    const res = await fetch(url);
    const blob = await res.blob();
    const file = new File([blob], name, { type: blob.type || 'image/jpeg' });
    acceptFile(file);
    predict();
  } catch (err) {
    showMsg('示例图片加载失败，请手动选择本地图片');
  }
}

/* ------------------------------ 文件处理 ------------------------------ */
function showMsg(text, ok = false) {
  msg.textContent = text;
  msg.className = ok ? 'msg ok' : 'msg';
  msg.classList.remove('hidden');
}
function hideMsg() { msg.classList.add('hidden'); }

function acceptFile(file) {
  hideMsg();
  if (!ALLOWED.includes(file.type) && !/\.(jpe?g|png|bmp|webp)$/i.test(file.name)) {
    showMsg('不支持的文件类型，请选择 JPG / PNG / BMP / WEBP 图片');
    return false;
  }
  if (file.size > MAX_BYTES) {
    showMsg(`图片大小 ${(file.size / 1048576).toFixed(1)} MB，超过 10 MB 限制`);
    return false;
  }
  if (file.size === 0) {
    showMsg('文件内容为空，请重新选择');
    return false;
  }
  currentFile = file;
  preview.src = URL.createObjectURL(file);
  preview.classList.remove('hidden');
  dropzoneEmpty.classList.add('hidden');
  el('file-name').textContent = file.name;
  el('file-size').textContent = `${(file.size / 1024).toFixed(0)} KB`;
  btnPredict.disabled = false;
  btnReset.disabled = false;
  resetResult();
  return true;
}

function resetResult() {
  el('result').classList.add('hidden');
  el('result-empty').classList.remove('hidden');
  el('latency-badge').classList.add('hidden');
  el('low-conf-warn').classList.add('hidden');
}

/* ------------------------------ 推理请求 ------------------------------ */
async function predict() {
  if (!currentFile) {
    showMsg('请先选择一张图片');
    return;
  }
  btnPredict.disabled = true;
  loadingMask.classList.remove('hidden');
  hideMsg();

  const form = new FormData();
  form.append('file', currentFile);

  try {
    const res = await fetch('/predict', { method: 'POST', body: form });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `请求失败（HTTP ${res.status}）`);
    renderResult(data);
    showMsg(`预测完成：${data.class_cn}，置信度 ${(data.confidence * 100).toFixed(2)}%`, true);
  } catch (err) {
    showMsg(err.message || '预测失败，请检查后端服务日志');
  } finally {
    loadingMask.classList.add('hidden');
    btnPredict.disabled = false;
  }
}

function renderResult(data) {
  el('result-empty').classList.add('hidden');
  el('result').classList.remove('hidden');

  el('class-cn').textContent = data.class_cn;
  el('class-en').textContent = data.prediction;
  el('confidence').textContent = `${(data.confidence * 100).toFixed(2)}%`;
  const confFill = el('conf-fill');
  confFill.style.width = '0%';
  requestAnimationFrame(() => { confFill.style.width = `${(data.confidence * 100).toFixed(1)}%`; });

  el('top3-list').innerHTML = data.top3.map((item) => `
    <li>
      <span>${item.class_cn} <code>${item.class}</code></span>
      <span class="bar"><i style="width:${(item.prob * 100).toFixed(1)}%"></i></span>
      <span class="num">${(item.prob * 100).toFixed(1)}%</span>
    </li>`).join('');

  el('advice-text').textContent = data.advice || '—';
  el('latency-badge').textContent = `耗时 ${data.latency_ms} ms`;
  el('latency-badge').classList.remove('hidden');

  const warn = el('low-conf-warn');
  if (data.low_confidence) {
    warn.textContent = data.warning;
    warn.classList.remove('hidden');
  } else {
    warn.classList.add('hidden');
  }
}

/* ------------------------------ 事件绑定 ------------------------------ */
btnPick.addEventListener('click', () => fileInput.click());
dropzone.addEventListener('click', (e) => {
  if (e.target.closest('.sample-item')) return;
  fileInput.click();
});
dropzone.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' || e.key === ' ') fileInput.click();
});
fileInput.addEventListener('change', () => {
  if (fileInput.files.length) acceptFile(fileInput.files[0]);
});
btnPredict.addEventListener('click', predict);
btnReset.addEventListener('click', () => {
  currentFile = null;
  fileInput.value = '';
  preview.src = '';
  preview.classList.add('hidden');
  dropzoneEmpty.classList.remove('hidden');
  el('file-name').textContent = '未选择文件';
  el('file-size').textContent = '';
  btnPredict.disabled = true;
  btnReset.disabled = true;
  hideMsg();
  resetResult();
});

['dragenter', 'dragover'].forEach((evt) =>
  dropzone.addEventListener(evt, (e) => { e.preventDefault(); dropzone.classList.add('dragover'); }));
['dragleave', 'drop'].forEach((evt) =>
  dropzone.addEventListener(evt, (e) => { e.preventDefault(); dropzone.classList.remove('dragover'); }));
dropzone.addEventListener('drop', (e) => {
  const files = e.dataTransfer.files;
  if (files && files.length) acceptFile(files[0]);
});

boot();

(() => {
  'use strict';

  const REGIME_LABELS = {
    clean: 'Clean (Baseline)',
    speckle_mild: 'Speckle Mild (σ=0.05)',
    speckle_moderate: 'Speckle Moderate (σ=0.10)',
    speckle_severe: 'Speckle Severe (σ=0.20)',
    acoustic_shadow: 'Acoustic Shadow (75%)',
    frame_drop_25: 'Frame Drop (25%)',
    frame_drop_50: 'Frame Drop (50%)',
    compound_pocus: 'Compound POCUS',
  };

  const state = {
    view: 'opening',
    filename: '',
    uploadId: '',
    source: '', // 'upload' | 'sample'
    regime: 'clean',
    predictPayload: null,
    explainPayload: null,
    benchmarksLoaded: false,
  };

  const $ = (id) => document.getElementById(id);

  function showView(name) {
    state.view = name;
    const views = ['opening', 'intake', 'analysis', 'explain'];
    views.forEach((v) => {
      const el = $(`view-${v}`);
      if (el) el.hidden = v !== name;
    });

    const backBtn = $('header-back-btn');
    if (backBtn) {
      backBtn.hidden = name === 'opening' || name === 'intake';
    }

    const benchmarksSection = $('section-benchmarks');
    if (benchmarksSection) {
      benchmarksSection.hidden = name === 'opening';
    }

    window.scrollTo({ top: 0, behavior: 'smooth' });
  }

  function showError(containerId, textId, message) {
    const box = $(containerId);
    const txt = $(textId);
    if (txt) txt.textContent = message;
    if (box) box.hidden = false;
  }

  function hideError(containerId) {
    const box = $(containerId);
    if (box) box.hidden = true;
  }

  function setIntakeLoading(active, message = 'Processing...', tag = 'R(2+1)D-18') {
    const box = $('intake-loading');
    const txt = $('intake-loading-text');
    const tagEl = $('intake-loading-tag');
    if (txt) txt.textContent = message;
    if (tagEl) tagEl.textContent = tag;
    if (box) box.hidden = !active;
  }

  function updateAnalyzeEnabled() {
    const btn = $('btn-analyze');
    if (!btn) return;
    btn.disabled = !(state.filename || state.uploadId);
  }

  function setSelectedStudy({ filename, uploadId = '', source = 'sample', badge = 'Ready' }) {
    state.filename = filename || '';
    state.uploadId = uploadId || '';
    state.source = source;

    const row = $('selected-file-row');
    const nameEl = $('selected-file-name');
    const badgeEl = $('selected-source-badge');

    if (nameEl) nameEl.textContent = state.filename || '--';
    if (badgeEl) badgeEl.textContent = badge;
    if (row) row.hidden = !(state.filename || state.uploadId);
    updateAnalyzeEnabled();
  }

  function clearSelectedStudy() {
    state.filename = '';
    state.uploadId = '';
    state.source = '';
    const input = $('video-upload-input');
    if (input) input.value = '';
    const picker = $('sample-picker');
    if (picker) picker.value = '';
    const row = $('selected-file-row');
    if (row) row.hidden = true;
    updateAnalyzeEnabled();
  }

  function flashButtonLabel(btn, tempText) {
    const target = btn.querySelector('span') || btn;
    const orig = target.textContent;
    target.textContent = tempText;
    window.setTimeout(() => {
      target.textContent = orig;
    }, 1300);
  }

  function applyRiskBadgeStyles(severity, riskLevel, badgeColor) {
    const badge = $('out-risk-badge');
    const dot = $('out-risk-dot');
    const text = $('out-risk-text');
    if (!badge || !dot || !text) return;

    text.textContent = riskLevel ? `${riskLevel} · rules-based` : 'Undetermined';

    badge.className = 'inline-flex items-center gap-1.5 px-gutter-md py-gutter-xs rounded-full border';
    dot.className = 'w-1.5 h-1.5 rounded-full';

    const sev = (severity || '').toLowerCase();
    if (sev === 'normal') {
      badge.classList.add('bg-risk-normal-container', 'text-on-risk-normal-container', 'border-risk-normal/30');
      dot.classList.add('bg-risk-normal');
      badge.style.color = '';
      badge.style.borderColor = '';
      badge.style.backgroundColor = '';
      dot.style.backgroundColor = '';
    } else if (sev === 'mild' || sev === 'moderate') {
      badge.classList.add('bg-risk-moderate-container', 'text-on-risk-moderate-container', 'border-risk-moderate/35');
      dot.classList.add('bg-risk-moderate');
      badge.style.color = '';
      badge.style.borderColor = '';
      badge.style.backgroundColor = '';
      dot.style.backgroundColor = '';
    } else if (sev === 'severe') {
      badge.classList.add('bg-risk-high-container', 'text-on-risk-high-container', 'border-risk-high/35');
      dot.classList.add('bg-risk-high');
      badge.style.color = '';
      badge.style.borderColor = '';
      badge.style.backgroundColor = '';
      dot.style.backgroundColor = '';
    } else if (badgeColor) {
      badge.style.color = badgeColor;
      badge.style.borderColor = badgeColor;
      badge.style.backgroundColor = `${badgeColor}1a`;
      dot.style.backgroundColor = badgeColor;
    } else {
      badge.classList.add('bg-surface-container-high', 'text-on-surface-variant', 'border-outline-variant');
      dot.classList.add('bg-outline');
    }
  }

  function renderPrediction(data) {
    state.predictPayload = data;
    const ef = Number(data.predicted_lvef);
    const activeRegime = data.degradation_regime || state.regime || 'clean';
    state.regime = activeRegime;

    $('analysis-filename').textContent = state.filename || 'Uploaded study';
    $('analysis-regime-chip').textContent = activeRegime;
    $('analysis-regime-select').value = activeRegime;
    $('intake-regime-select').value = activeRegime;

    $('out-ef-value').textContent = Number.isFinite(ef) ? `${ef.toFixed(1)}%` : '--%';
    $('out-ase-label').textContent = data.ase_classification || '--';
    $('out-phenotype-sub').textContent = data.clinical_category
      ? `${data.clinical_category} · Rule-engine label derived from estimated LVEF; not a standalone diagnosis.`
      : 'Rule-engine label derived from estimated LVEF; not a standalone diagnosis.';

    const report = data.report || {};
    const cls = report.classification || {};
    applyRiskBadgeStyles(cls.severity, data.heart_risk_level, data.badge_color);

    // Map LVEF [10, 80] onto the [0%, 100%] gauge track matching <30 / 30-40 / 41-49 / >=50
    const pin = $('out-gauge-pin');
    if (pin && Number.isFinite(ef)) {
      const pct = Math.max(0, Math.min(100, ef));
      pin.style.left = `${pct.toFixed(1)}%`;
    }

    const rawOut = data.raw_output !== undefined ? Number(data.raw_output).toFixed(2) : '--';
    $('out-model-details-mono').textContent =
      `raw_output: ${rawOut} · clamped: 10–85% · regime: ${activeRegime}`;

    // Raw cineloop GIF
    const rawImg = $('analysis-raw-img');
    if (data.raw_gif) {
      rawImg.src = `data:image/gif;base64,${data.raw_gif}`;
    } else {
      rawImg.removeAttribute('src');
    }

    // Fidelity pill
    const fidelity = report.fidelity || {};
    $('out-fidelity-text').textContent = `Fidelity: ${fidelity.fidelity_level || 'Unassessed'}`;

    // Clinical narrative
    $('out-clinical-narrative').textContent = data.summary || '--';

    // Why This Was Flagged block (uses live spatial_focus when explain ran for same regime)
    const expMatches =
      state.explainPayload &&
      state.explainPayload.spatial_focus &&
      (state.explainPayload.degradation_regime || 'clean') === activeRegime;
    if (expMatches) {
      $('out-flagged-reason').textContent = state.explainPayload.spatial_focus.flag_reason;
    } else {
      const parts = [];
      if (cls.prognosis) parts.push(cls.prognosis);
      if (activeRegime !== 'clean') {
        parts.push(`Evaluated under ${REGIME_LABELS[activeRegime] || activeRegime} stress condition.`);
      }
      parts.push('Run "Inspect model attention" to attach layer3+abs 3D Grad-CAM spatial focus reasoning.');
      $('out-flagged-reason').textContent = parts.join(' ');
    }

    $('out-recommendation').textContent = cls.recommendation
      ? `Guideline action: ${cls.recommendation}`
      : '';

    // Clinical alerts
    const alertsBox = $('out-alerts-container');
    alertsBox.replaceChildren();
    const alerts = Array.isArray(report.clinical_alerts) ? report.clinical_alerts : [];
    if (alerts.length > 0) {
      alerts.forEach((msg) => {
        const div = document.createElement('div');
        div.className = 'rounded-sm bg-risk-high-container border border-risk-high/30 border-l-4 border-l-risk-high px-gutter-lg py-gutter-sm font-body text-body-sm text-on-risk-high-container';
        div.textContent = msg;
        alertsBox.appendChild(div);
      });
      alertsBox.hidden = false;
    } else {
      alertsBox.hidden = true;
    }
  }

  function createSvgEl(tag, attrs = {}) {
    const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
    Object.entries(attrs).forEach(([k, v]) => el.setAttribute(k, String(v)));
    return el;
  }

  function renderSvgPointer(spatialFocus) {
    const svg = $('xai-svg-overlay');
    if (!svg) return;
    svg.replaceChildren();

    const toggle = $('toggle-svg-pointer');
    if (toggle && !toggle.checked) return;
    if (!spatialFocus) return;

    const px = Number(spatialFocus.peak_x_pct);
    const py = Number(spatialFocus.peak_y_pct);
    if (!Number.isFinite(px) || !Number.isFinite(py)) return;

    const region = String(spatialFocus.anatomical_region || 'Focus Region');
    const areaPct = Number(spatialFocus.highlighted_area_pct);
    const labelText = Number.isFinite(areaPct)
      ? `${region} · ${areaPct.toFixed(1)}%`
      : region;

    // Edge-aware callout placement so pill never clips outside 0..100 viewBox
    const goRight = px < 52;
    const goDown = py < 30;
    const pillW = Math.min(46, Math.max(26, labelText.length * 1.68 + 6));
    const pillH = 7.4;

    let lx = goRight ? Math.min(96 - pillW, px + 11) : Math.max(4, px - 11 - pillW);
    let ly = goDown ? Math.min(92 - pillH, py + 10) : Math.max(4, py - 14);
    const anchorX = goRight ? lx : lx + pillW;
    const anchorY = ly + pillH / 2;

    // Thin leader line
    svg.appendChild(createSvgEl('line', {
      x1: px.toFixed(1),
      y1: py.toFixed(1),
      x2: anchorX.toFixed(1),
      y2: anchorY.toFixed(1),
      stroke: 'rgba(255,255,255,0.85)',
      'stroke-width': '0.45',
      'stroke-dasharray': '1.2 1',
    }));

    // Pulsing outer ring
    svg.appendChild(createSvgEl('circle', {
      cx: px.toFixed(1),
      cy: py.toFixed(1),
      r: '3.2',
      fill: 'none',
      stroke: '#FCA50A',
      'stroke-width': '0.65',
      class: 'svg-pulse-ring',
    }));

    // Inner precision target ring + dot
    svg.appendChild(createSvgEl('circle', {
      cx: px.toFixed(1),
      cy: py.toFixed(1),
      r: '2.2',
      fill: 'rgba(252,165,10,0.18)',
      stroke: '#FFFFFF',
      'stroke-width': '0.6',
    }));
    svg.appendChild(createSvgEl('circle', {
      cx: px.toFixed(1),
      cy: py.toFixed(1),
      r: '0.8',
      fill: '#FCFFA4',
    }));

    // Floating glassmorphic callout pill via foreignObject for crisp Inter typography
    const fo = createSvgEl('foreignObject', {
      x: lx.toFixed(1),
      y: ly.toFixed(1),
      width: pillW.toFixed(1),
      height: (pillH + 1.5).toFixed(1),
    });
    const pill = document.createElement('div');
    pill.setAttribute('xmlns', 'http://www.w3.org/1999/xhtml');
    pill.className = 'glass-callout';
    pill.style.cssText = [
      'display:inline-flex',
      'align-items:center',
      'gap:1.2px',
      'padding:0.9px 2.2px',
      'border-radius:999px',
      'font-family:Inter,system-ui,sans-serif',
      'font-size:2.4px',
      'font-weight:600',
      'line-height:1.1',
      'color:#172033',
      'white-space:nowrap',
      'max-width:100%',
      'overflow:hidden',
      'text-overflow:ellipsis',
    ].join(';');
    const dot = document.createElement('span');
    dot.style.cssText = 'width:1.4px;height:1.4px;border-radius:50%;background:#DD513A;flex-shrink:0;';
    const txt = document.createElement('span');
    txt.textContent = labelText;
    pill.appendChild(dot);
    pill.appendChild(txt);
    fo.appendChild(pill);
    svg.appendChild(fo);
  }

  function renderExplain(data) {
    state.explainPayload = data;
    const multiEf = state.predictPayload ? Number(state.predictPayload.predicted_lvef) : NaN;
    const clipEf = Number(data.predicted_lvef);
    const activeRegime = data.degradation_regime || state.regime || 'clean';

    $('xai-multiclip-ef').textContent = Number.isFinite(multiEf) ? `${multiEf.toFixed(1)}%` : '--%';
    $('xai-clip-ef').textContent = Number.isFinite(clipEf) ? `${clipEf.toFixed(1)}%` : '--%';
    $('xai-regime-pill').textContent = activeRegime;

    if (data.raw_gif) {
      $('xai-raw-img').src = `data:image/gif;base64,${data.raw_gif}`;
    } else {
      $('xai-raw-img').removeAttribute('src');
    }
    if (data.xai_gif) {
      $('xai-overlay-img').src = `data:image/gif;base64,${data.xai_gif}`;
    } else {
      $('xai-overlay-img').removeAttribute('src');
    }

    const sf = data.spatial_focus || {};
    $('xai-flag-reason').textContent = sf.flag_reason || data.summary || '--';
    $('xai-region-val').textContent = sf.anatomical_region || '--';
    $('xai-peak-val').textContent =
      sf.peak_x_pct !== undefined && sf.peak_y_pct !== undefined
        ? `${Number(sf.peak_x_pct).toFixed(1)}%, ${Number(sf.peak_y_pct).toFixed(1)}%`
        : '--';
    $('xai-area-val').textContent =
      sf.highlighted_area_pct !== undefined
        ? `${Number(sf.highlighted_area_pct).toFixed(1)}%`
        : '--';

    // Keep analysis view "Why This Was Flagged" synced too
    if (sf.flag_reason) {
      $('out-flagged-reason').textContent = sf.flag_reason;
    }

    renderSvgPointer(sf);
  }

  function makeMetricTile(label, value, sub = '') {
    const tile = document.createElement('div');
    tile.className = 'rounded-sm bg-surface-container-high border border-outline-variant p-gutter-md flex flex-col gap-0.5';
    const lbl = document.createElement('span');
    lbl.className = 'font-label text-label-sm text-on-surface-variant';
    lbl.textContent = label;
    const val = document.createElement('span');
    val.className = 'font-mono text-title-md text-on-surface tabular-nums';
    val.textContent = value;
    tile.appendChild(lbl);
    tile.appendChild(val);
    if (sub) {
      const s = document.createElement('span');
      s.className = 'font-mono text-mono-sm text-on-surface-variant';
      s.textContent = sub;
      tile.appendChild(s);
    }
    return tile;
  }

  function fmt(val, digits = 2, suffix = '') {
    const n = Number(val);
    return Number.isFinite(n) ? `${n.toFixed(digits)}${suffix}` : '--';
  }

  function fmtPct(val, digits = 1) {
    const n = Number(val);
    return Number.isFinite(n) ? `${(n * 100).toFixed(digits)}%` : '--';
  }

  async function loadBenchmarks() {
    try {
      const res = await fetch('/api/benchmarks');
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      state.benchmarksLoaded = true;

      const available = Object.keys(data).length;
      $('benchmarks-status').textContent = `${available} artifact(s) loaded`;

      // 1. Test Metrics
      const testGrid = $('bm-test-grid');
      testGrid.replaceChildren();
      const tm = data.test_metrics;
      if (tm) {
        $('bm-test-n').textContent = `N = ${tm.sample_count ?? '--'}`;
        testGrid.appendChild(makeMetricTile('MAE', fmt(tm.mae, 2, '%')));
        testGrid.appendChild(makeMetricTile('RMSE', fmt(tm.rmse, 2, '%')));
        testGrid.appendChild(makeMetricTile('Pearson r', fmt(tm.pearson_r, 3)));
        testGrid.appendChild(makeMetricTile('R²', fmt(tm.r2, 3)));
        testGrid.appendChild(makeMetricTile('Low-EF Acc', fmtPct(tm.binary_low_ef_accuracy, 1)));
        testGrid.appendChild(makeMetricTile('BA Bias', fmt(tm.bland_altman_bias, 2, '%')));
      } else {
        $('bm-test-n').textContent = 'Unavailable';
      }

      // 2. XAI Metrics
      const xaiGrid = $('bm-xai-grid');
      xaiGrid.replaceChildren();
      const xm = data.xai_metrics;
      if (xm) {
        const layerLabel = xm.target_layer && xm.cam_mode
          ? `${xm.target_layer} + ${xm.cam_mode}`
          : 'baseline';
        $('bm-xai-meta').textContent = `${layerLabel} · N = ${xm.evaluated_samples ?? '--'}`;
        const ov = xm.overall_fidelity || {};
        const wallOv = (xm.myocardial_wall_metrics || {}).overall_fidelity || {};
        const redOv = ((xm.reduced_ef_metrics || {}).cavity_metrics || {}).overall_fidelity || {};

        xaiGrid.appendChild(makeMetricTile('Cavity IoU', fmt(ov.iou_mean, 3)));
        xaiGrid.appendChild(makeMetricTile('Cavity Dice', fmt(ov.dice_mean, 3)));
        xaiGrid.appendChild(makeMetricTile('Pointing Game', fmtPct(ov.pointing_game_accuracy, 1)));
        xaiGrid.appendChild(makeMetricTile('Wall IoU', fmt(wallOv.iou_mean, 3)));
        xaiGrid.appendChild(makeMetricTile('Wall Pointing', fmtPct(wallOv.pointing_game_accuracy, 1)));
        xaiGrid.appendChild(makeMetricTile('Reduced-EF Hit', fmtPct(redOv.pointing_game_accuracy, 1)));
      } else {
        $('bm-xai-meta').textContent = 'Unavailable';
      }

      // 3. Degradation Metrics
      const tbody = $('bm-deg-tbody');
      tbody.replaceChildren();
      const dm = data.degradation_metrics;
      if (dm && dm.regimes) {
        $('bm-deg-meta').textContent = `${dm.split || 'TEST'} · N = ${dm.n_samples ?? '--'} · Pre-norm: ${dm.pre_normalization_degradation ? 'Yes' : 'No'}`;
        Object.entries(dm.regimes).forEach(([key, r]) => {
          const tr = document.createElement('tr');
          tr.className = 'border-b border-outline-variant/60 last:border-b-0 hover:bg-surface-container-high/60';

          const tdLabel = document.createElement('td');
          tdLabel.className = 'py-gutter-sm pr-gutter-md font-body text-body-sm text-on-surface';
          tdLabel.textContent = r.label || REGIME_LABELS[key] || key;

          const tdMae = document.createElement('td');
          tdMae.className = 'py-gutter-sm px-gutter-sm text-right tabular-nums';
          tdMae.textContent = fmt(r.mae, 2);

          const tdDelta = document.createElement('td');
          tdDelta.className = 'py-gutter-sm px-gutter-sm text-right tabular-nums';
          const dVal = Number(r.delta_mae);
          tdDelta.textContent = Number.isFinite(dVal) ? `${dVal > 0 ? '+' : ''}${dVal.toFixed(2)}` : '--';
          if (dVal >= 1.0) tdDelta.classList.add('text-on-risk-high-container');
          else if (dVal >= 0.3) tdDelta.classList.add('text-on-risk-moderate-container');
          else tdDelta.classList.add('text-on-risk-normal-container');

          const tdRmse = document.createElement('td');
          tdRmse.className = 'py-gutter-sm px-gutter-sm text-right tabular-nums';
          tdRmse.textContent = fmt(r.rmse, 2);

          const tdCorr = document.createElement('td');
          tdCorr.className = 'py-gutter-sm px-gutter-sm text-right tabular-nums';
          tdCorr.textContent = fmt(r.pearson_r, 3);

          const tdP = document.createElement('td');
          tdP.className = 'py-gutter-sm pl-gutter-sm text-right tabular-nums text-on-surface-variant';
          const pVal = Number(r.wilcoxon_p_value);
          tdP.textContent = key === 'clean' ? 'ref' : (Number.isFinite(pVal) ? (pVal < 0.001 ? '<0.001' : pVal.toFixed(3)) : '--');

          tr.append(tdLabel, tdMae, tdDelta, tdRmse, tdCorr, tdP);
          tbody.appendChild(tr);
        });
      } else {
        $('bm-deg-meta').textContent = 'Unavailable';
      }
    } catch (err) {
      $('benchmarks-status').textContent = 'Failed to load benchmarks';
    }
  }

  async function loadSamples() {
    const picker = $('sample-picker');
    if (!picker) return;
    try {
      const res = await fetch('/api/samples');
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      picker.replaceChildren();

      const placeholder = document.createElement('option');
      placeholder.value = '';
      placeholder.textContent = data.samples && data.samples.length > 0
        ? `Select a sample (${data.count})...`
        : 'No local test videos found';
      picker.appendChild(placeholder);

      (data.samples || []).forEach((fname) => {
        const opt = document.createElement('option');
        opt.value = fname;
        opt.textContent = fname;
        picker.appendChild(opt);
      });
    } catch {
      picker.replaceChildren();
      const opt = document.createElement('option');
      opt.value = '';
      opt.textContent = 'Could not load samples';
      picker.appendChild(opt);
    }
  }

  async function handleFileUpload(file) {
    if (!file) return;
    hideError('intake-error');
    setIntakeLoading(true, 'Uploading study to local workspace...', 'Step 1 of 2');
    $('btn-analyze').disabled = true;

    const fd = new FormData();
    fd.append('video', file);

    try {
      const res = await fetch('/api/upload', { method: 'POST', body: fd });
      const data = await res.json();
      if (!res.ok || data.error) throw new Error(data.error || `Upload failed (${res.status})`);
      setSelectedStudy({
        filename: data.filename || file.name,
        uploadId: data.upload_id || '',
        source: 'upload',
        badge: 'Uploaded',
      });
    } catch (err) {
      showError('intake-error', 'intake-error-text', err.message || 'Upload failed.');
    } finally {
      setIntakeLoading(false);
    }
  }

  async function handleRandomSample() {
    hideError('intake-error');
    setIntakeLoading(true, 'Selecting random sample...', 'Sample pool');
    try {
      const res = await fetch('/api/random_sample');
      const data = await res.json();
      if (!res.ok || data.error) throw new Error(data.error || `Sample error (${res.status})`);
      setSelectedStudy({
        filename: data.filename,
        uploadId: '',
        source: 'sample',
        badge: 'Sample',
      });
      const picker = $('sample-picker');
      if (picker) picker.value = data.filename;
    } catch (err) {
      showError('intake-error', 'intake-error-text', err.message || 'Could not pick random sample.');
    } finally {
      setIntakeLoading(false);
    }
  }

  async function runPredict(regimeOverride = null, fromAnalysis = false) {
    const regime = regimeOverride || $('intake-regime-select').value || 'clean';
    const body = { degradation_regime: regime };
    if (state.uploadId) body.upload_id = state.uploadId;
    if (state.filename) body.filename = state.filename;

    if (fromAnalysis) {
      hideError('analysis-error');
      $('analysis-cineloop-loading').hidden = false;
      $('btn-rerun-regime').disabled = true;
    } else {
      hideError('intake-error');
      setIntakeLoading(true, `Estimating LVEF (${REGIME_LABELS[regime] || regime})...`, '4-clip R(2+1)D-18');
      $('btn-analyze').disabled = true;
    }

    try {
      const res = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      const data = await res.json();
      if (!res.ok || data.error) throw new Error(data.error || `Prediction failed (${res.status})`);

      state.explainPayload = null;
      renderPrediction(data);
      if (!fromAnalysis) showView('analysis');
    } catch (err) {
      if (fromAnalysis) {
        showError('analysis-error', 'analysis-error-text', err.message || 'Re-inference failed.');
      } else {
        showError('intake-error', 'intake-error-text', err.message || 'Prediction failed.');
      }
    } finally {
      if (fromAnalysis) {
        $('analysis-cineloop-loading').hidden = true;
        $('btn-rerun-regime').disabled = false;
      } else {
        setIntakeLoading(false);
        updateAnalyzeEnabled();
      }
    }
  }

  async function runExplain() {
    hideError('analysis-error');
    const btn = $('btn-inspect-xai');
    const span = btn.querySelector('span');
    const orig = span.textContent;
    btn.disabled = true;
    span.textContent = 'Computing 3D Grad-CAM (layer3+abs)...';

    const body = { degradation_regime: state.regime || 'clean' };
    if (state.uploadId) body.upload_id = state.uploadId;
    if (state.filename) body.filename = state.filename;

    try {
      const res = await fetch('/api/explain', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      const data = await res.json();
      if (!res.ok || data.error) throw new Error(data.error || `Explainability failed (${res.status})`);
      renderExplain(data);
      showView('explain');
    } catch (err) {
      showError('analysis-error', 'analysis-error-text', err.message || 'Could not generate Grad-CAM overlay.');
    } finally {
      btn.disabled = false;
      span.textContent = orig;
    }
  }

  function buildTextReport() {
    const p = state.predictPayload;
    if (!p) return '';
    const sf = state.explainPayload && state.explainPayload.spatial_focus;
    const lines = [
      'CardioAI Echocardiography Diagnostic Report',
      `Study: ${state.filename || 'Uploaded study'}`,
      `Degradation Regime: ${p.degradation_regime || state.regime}`,
      `Estimated LVEF: ${Number(p.predicted_lvef).toFixed(1)}% (raw: ${p.raw_output})`,
      `Risk Tier: ${p.heart_risk_level}`,
      `Classification: ${p.ase_classification} (${p.clinical_category})`,
      '',
      'Clinical Summary:',
      p.summary || '',
    ];
    if (sf) {
      lines.push(
        '',
        '3D Grad-CAM Spatial Focus (layer3 + abs):',
        `Region: ${sf.anatomical_region}`,
        `Peak (x, y): ${sf.peak_x_pct}%, ${sf.peak_y_pct}%`,
        `Highlighted Area: ${sf.highlighted_area_pct}%`,
        `Flag Reason: ${sf.flag_reason}`
      );
    }
    return lines.join('\n');
  }

  function triggerDownload(filename, content, mimeType) {
    const blob = new Blob([content], { type: mimeType });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  function resetToIntake() {
    state.predictPayload = null;
    state.explainPayload = null;
    clearSelectedStudy();
    hideError('intake-error');
    hideError('analysis-error');
    showView('intake');
  }

  function bindEvents() {
    // Navigation
    $('header-home-btn').addEventListener('click', () => showView('opening'));
    $('header-back-btn').addEventListener('click', () => {
      if (state.view === 'explain') showView('analysis');
      else showView('intake');
    });
    $('btn-launch').addEventListener('click', () => showView('intake'));
    $('nav-intake-btn').addEventListener('click', () => showView('intake'));
    const jumpBenchmarks = () => {
      if (state.view === 'opening') showView('intake');
      $('section-benchmarks').scrollIntoView({ behavior: 'smooth', block: 'start' });
    };
    $('btn-opening-benchmarks').addEventListener('click', jumpBenchmarks);
    $('nav-benchmarks-btn').addEventListener('click', jumpBenchmarks);
    $('btn-analysis-benchmarks').addEventListener('click', () => {
      $('section-benchmarks').scrollIntoView({ behavior: 'smooth', block: 'start' });
    });

    // Dropzone & file input
    const dropzone = $('intake-dropzone');
    const fileInput = $('video-upload-input');
    dropzone.addEventListener('click', (e) => {
      if (e.target.id !== 'btn-browse-study') fileInput.click();
    });
    $('btn-browse-study').addEventListener('click', (e) => {
      e.stopPropagation();
      fileInput.click();
    });
    fileInput.addEventListener('change', () => {
      if (fileInput.files && fileInput.files[0]) handleFileUpload(fileInput.files[0]);
    });
    ['dragenter', 'dragover'].forEach((evt) => {
      dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        dropzone.classList.add('dropzone-active');
      });
    });
    ['dragleave', 'drop'].forEach((evt) => {
      dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        dropzone.classList.remove('dropzone-active');
      });
    });
    dropzone.addEventListener('drop', (e) => {
      const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
      if (f) handleFileUpload(f);
    });

    // Sample picker & random sample
    $('sample-picker').addEventListener('change', (e) => {
      const val = e.target.value;
      if (val) {
        hideError('intake-error');
        setSelectedStudy({ filename: val, uploadId: '', source: 'sample', badge: 'Sample' });
      }
    });
    $('btn-random-sample').addEventListener('click', handleRandomSample);
    $('btn-clear-file').addEventListener('click', clearSelectedStudy);
    $('btn-dismiss-intake-error').addEventListener('click', () => hideError('intake-error'));
    $('btn-dismiss-analysis-error').addEventListener('click', () => hideError('analysis-error'));

    // Analysis actions
    $('btn-analyze').addEventListener('click', () => runPredict($('intake-regime-select').value, false));
    $('btn-rerun-regime').addEventListener('click', () => runPredict($('analysis-regime-select').value, true));
    $('analysis-regime-select').addEventListener('change', (e) => {
      if (state.predictPayload) runPredict(e.target.value, true);
    });
    $('btn-inspect-xai').addEventListener('click', runExplain);
    $('toggle-svg-pointer').addEventListener('change', () => {
      renderSvgPointer(state.explainPayload && state.explainPayload.spatial_focus);
    });

    // Back / reset
    $('btn-back-to-analysis').addEventListener('click', () => showView('analysis'));
    $('btn-new-study').addEventListener('click', resetToIntake);
    $('btn-explain-new-study').addEventListener('click', resetToIntake);

    // Export actions
    $('btn-copy-report').addEventListener('click', async (e) => {
      const txt = buildTextReport();
      if (!txt) return;
      try {
        await navigator.clipboard.writeText(txt);
        flashButtonLabel(e.currentTarget, 'Copied');
      } catch {
        flashButtonLabel(e.currentTarget, 'Copy failed');
      }
    });
    $('btn-download-txt').addEventListener('click', (e) => {
      const txt = buildTextReport();
      if (!txt) return;
      triggerDownload(`CardioAI_${state.filename || 'study'}.txt`, txt, 'text/plain;charset=utf-8');
      flashButtonLabel(e.currentTarget, 'TXT saved');
    });
    $('btn-download-json').addEventListener('click', (e) => {
      if (!state.predictPayload) return;
      const exportObj = {
        study: state.filename || 'uploaded_study',
        prediction: state.predictPayload,
        explainability: state.explainPayload
          ? {
              predicted_lvef: state.explainPayload.predicted_lvef,
              degradation_regime: state.explainPayload.degradation_regime,
              spatial_focus: state.explainPayload.spatial_focus,
            }
          : null,
      };
      triggerDownload(
        `CardioAI_${state.filename || 'study'}.json`,
        JSON.stringify(exportObj, null, 2),
        'application/json;charset=utf-8'
      );
      flashButtonLabel(e.currentTarget, 'JSON saved');
    });
  }

  document.addEventListener('DOMContentLoaded', () => {
    bindEvents();
    showView('opening');
    loadSamples();
    loadBenchmarks();
  });
})();


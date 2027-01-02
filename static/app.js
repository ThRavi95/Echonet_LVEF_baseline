(() => {
  'use strict';

  const REGIME_LABELS = {
    clean: 'Clean',
    speckle_mild: 'Speckle Mild',
    speckle_moderate: 'Speckle Moderate',
    speckle_severe: 'Speckle Severe',
    acoustic_shadow: 'Acoustic Shadow',
    frame_drop_25: 'Frame Drop 25%',
    frame_drop_50: 'Frame Drop 50%',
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
    benchmarksOpen: false,
    benchmarksLoaded: false,
  };

  const $ = (id) => document.getElementById(id);

  function getPlainEnglishReason(ef) {
    const val = Number(ef);
    if (!Number.isFinite(val)) return '--';
    if (val >= 50.0) {
      return 'Normal, steady pumping strength with healthy chamber contraction.';
    }
    if (val >= 41.0) {
      return 'Slightly reduced pumping squeeze in the highlighted heart wall.';
    }
    if (val >= 30.0) {
      return 'Noticeably weakened pumping motion and reduced wall contraction.';
    }
    return 'Severely weak pumping motion with poor chamber contraction — high heart-failure risk.';
  }

  function closeBenchmarks() {
    state.benchmarksOpen = false;
    const section = $('section-benchmarks');
    if (section) section.hidden = true;
  }

  function openBenchmarks() {
    state.benchmarksOpen = true;
    const section = $('section-benchmarks');
    if (!section) return;
    section.hidden = false;
    if (!state.benchmarksLoaded) {
      loadBenchmarks();
    }
    section.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }

  function showView(name) {
    state.view = name;
    closeBenchmarks();

    const views = ['opening', 'intake', 'analysis', 'explain'];
    views.forEach((v) => {
      const el = $(`view-${v}`);
      if (el) el.hidden = v !== name;
    });

    const backBtn = $('header-back-btn');
    if (backBtn) {
      backBtn.hidden = name === 'opening' || name === 'intake';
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

  function setIntakeLoading(active, message = 'Processing...', tag = 'Automated LVEF Analysis') {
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

    text.textContent = riskLevel || 'Undetermined';

    badge.className = 'inline-flex items-center gap-1.5 px-gutter-md py-gutter-xs rounded-full border';
    dot.className = 'w-1.5 h-1.5 rounded-full';
    badge.style.color = '';
    badge.style.borderColor = '';
    badge.style.backgroundColor = '';
    dot.style.backgroundColor = '';

    const sev = (severity || '').toLowerCase();
    if (sev === 'normal') {
      badge.classList.add('bg-risk-normal-container', 'text-on-risk-normal-container', 'border-risk-normal/30');
      dot.classList.add('bg-risk-normal');
    } else if (sev === 'mild' || sev === 'moderate') {
      badge.classList.add('bg-risk-moderate-container', 'text-on-risk-moderate-container', 'border-risk-moderate/35');
      dot.classList.add('bg-risk-moderate');
    } else if (sev === 'severe') {
      badge.classList.add('bg-risk-high-container', 'text-on-risk-high-container', 'border-risk-high/35');
      dot.classList.add('bg-risk-high');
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

  function formatScreeningStatus(flags) {
    if (!flags) return '';
    const hits = [];
    if (flags.ef_lt_35 && flags.ef_lt_35.screen_positive_calibrated) hits.push('<35%');
    else if (flags.ef_lt_40 && flags.ef_lt_40.screen_positive_calibrated) hits.push('<40%');
    else if (flags.ef_lt_50 && flags.ef_lt_50.screen_positive_calibrated) hits.push('<50%');
    return hits.length > 0 ? `Screen+ (${hits.join(', ')})` : 'Screen−';
  }

  function renderPrediction(data) {
    state.predictPayload = data;
    const ef = Number(data.overall_lvef ?? data.predicted_lvef);
    const activeRegime = data.degradation_regime || state.regime || 'clean';
    state.regime = activeRegime;

    $('analysis-filename').textContent = state.filename || 'Uploaded study';
    $('analysis-regime-chip').textContent = REGIME_LABELS[activeRegime] || activeRegime;
    $('analysis-regime-select').value = activeRegime;
    $('intake-regime-select').value = activeRegime;

    $('out-ef-value').textContent = Number.isFinite(ef) ? `${ef.toFixed(1)}%` : '--%';
    $('out-ase-label').textContent = data.ase_classification || '--';

    // Show VAL-calibrated LVEF & screening flag ONLY when calibration_available=true
    const calRow = $('out-calibration-row');
    if (calRow) {
      if (data.calibration_available && data.calibrated_lvef !== null && data.calibrated_lvef !== undefined) {
        $('out-cal-ef-value').textContent = `${Number(data.calibrated_lvef).toFixed(1)}%`;
        $('out-screening-status').textContent = formatScreeningStatus(data.screening_flags);
        calRow.hidden = false;
      } else {
        calRow.hidden = true;
      }
    }

    // Quality Gate warning banner
    const qcBox = $('out-quality-warning');
    const qcReason = $('out-quality-reason');
    if (qcBox && qcReason) {
      if (data.quality_warning) {
        qcReason.textContent = data.quality_reason || 'Low-quality or non-sector input detected.';
        qcBox.hidden = false;
      } else {
        qcBox.hidden = true;
      }
    }

    const report = data.report || {};
    const cls = report.classification || {};
    applyRiskBadgeStyles(cls.severity, data.heart_risk_level, data.badge_color);

    // Short, plain-English clinical reason (zero deep-learning jargon)
    const expMatches =
      state.explainPayload &&
      state.explainPayload.spatial_focus &&
      (state.explainPayload.degradation_regime || 'clean') === activeRegime;
    $('out-simple-reason').textContent = data.quality_warning
      ? (data.quality_reason || 'Quality gate abstained due to low-quality input.')
      : (expMatches
          ? state.explainPayload.spatial_focus.flag_reason
          : getPlainEnglishReason(ef));

    // Smooth gauge pin position
    const pin = $('out-gauge-pin');
    if (pin && Number.isFinite(ef)) {
      const pct = Math.max(0, Math.min(100, ef));
      pin.style.left = `${pct.toFixed(1)}%`;
    }

    // Raw cineloop GIF
    const rawImg = $('analysis-raw-img');
    if (data.raw_gif) {
      rawImg.src = `data:image/gif;base64,${data.raw_gif}`;
    } else {
      rawImg.removeAttribute('src');
    }

    // Show key research-screening alert when triggered
    const alertsBox = $('out-alerts-container');
    alertsBox.replaceChildren();
    const alerts = Array.isArray(report.clinical_alerts) ? report.clinical_alerts : [];
    const primaryAlert = alerts.find((m) => /SCREENING FLAG|PRIORITY REVIEW|CRITICAL|URGENT/i.test(m))
      || (ef < 35.0 ? alerts.find((m) => !/ABSTENTION/i.test(m)) : null);
    if (primaryAlert) {
      const div = document.createElement('div');
      div.className = 'rounded-sm bg-risk-high-container border border-risk-high/30 border-l-4 border-l-risk-high px-gutter-lg py-gutter-sm font-body text-body-sm text-on-risk-high-container';
      div.textContent = primaryAlert;
      alertsBox.appendChild(div);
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

  function renderSvgDot(spatialFocus) {
    const svg = $('xai-svg-overlay');
    if (!svg) return;
    svg.replaceChildren();

    const toggle = $('toggle-svg-pointer');
    if (toggle && !toggle.checked) return;
    if (!spatialFocus) return;

    const px = Number(spatialFocus.peak_x_pct);
    const py = Number(spatialFocus.peak_y_pct);
    if (!Number.isFinite(px) || !Number.isFinite(py)) return;

    // Minimal pulsing dot ONLY — no leader line, no floating label on top of image
    svg.appendChild(createSvgEl('circle', {
      cx: px.toFixed(1),
      cy: py.toFixed(1),
      r: '2.6',
      fill: 'rgba(252, 165, 10, 0.35)',
      stroke: '#FCA50A',
      'stroke-width': '0.55',
      class: 'svg-pulse-dot',
    }));
    svg.appendChild(createSvgEl('circle', {
      cx: px.toFixed(1),
      cy: py.toFixed(1),
      r: '1.6',
      fill: '#FCFFA4',
      stroke: '#172033',
      'stroke-width': '0.5',
    }));
  }

  function renderExplain(data) {
    state.explainPayload = data;
    const overallEf = Number(
      data.overall_lvef ?? (state.predictPayload ? state.predictPayload.overall_lvef ?? state.predictPayload.predicted_lvef : NaN)
    );
    const clipEf = Number(data.explained_clip_lvef);
    const activeRegime = data.degradation_regime || state.regime || 'clean';

    // Always display 4-clip overall LVEF separately from single explained-clip LVEF
    $('xai-multiclip-ef').textContent = Number.isFinite(overallEf) ? `${overallEf.toFixed(1)}%` : '--%';
    const clipLabelEl = $('xai-clip-label');
    if (clipLabelEl) {
      const idxPart = data.clip_index !== null && data.clip_index !== undefined ? ` #${Number(data.clip_index) + 1}` : '';
      const framePart = data.start_frame !== null && data.start_frame !== undefined ? ` (f${data.start_frame})` : '';
      clipLabelEl.textContent = `Explained Clip${idxPart}${framePart}:`;
    }
    const clipEfEl = $('xai-clip-ef');
    if (clipEfEl) {
      clipEfEl.textContent = Number.isFinite(clipEf) ? `${clipEf.toFixed(1)}%` : '--%';
    }
    $('xai-regime-pill').textContent = REGIME_LABELS[activeRegime] || activeRegime;

    // Quality Gate warning banner on Explain view
    const qcBox = $('xai-quality-warning');
    const qcReason = $('xai-quality-reason');
    if (qcBox && qcReason) {
      if (data.quality_warning) {
        qcReason.textContent = data.quality_reason || 'Low-quality or non-sector input detected.';
        qcBox.hidden = false;
      } else {
        qcBox.hidden = true;
      }
    }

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
    const region = sf.anatomical_region || 'Heart Wall';
    const areaPct = Number(sf.highlighted_area_pct);
    $('xai-caption-text').textContent = Number.isFinite(areaPct)
      ? `${region} · ${areaPct.toFixed(1)}% highlighted`
      : region;

    const reason = sf.flag_reason || getPlainEnglishReason(overallEf || clipEf);
    $('xai-flag-reason').textContent = reason;
    $('out-simple-reason').textContent = reason;

    renderSvgDot(sf);
  }

  function makeMetricTile(label, value) {
    const tile = document.createElement('div');
    tile.className = 'rounded-sm bg-surface-container border border-outline-variant p-gutter-md flex flex-col gap-0.5';
    const lbl = document.createElement('span');
    lbl.className = 'font-label text-label-sm text-on-surface-variant';
    lbl.textContent = label;
    const val = document.createElement('span');
    val.className = 'font-mono text-title-md text-on-surface tabular-nums';
    val.textContent = value;
    tile.appendChild(lbl);
    tile.appendChild(val);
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

      const available = Object.entries(data).filter(([k, v]) => k !== 'xai_status' && v !== null).length;
      $('benchmarks-status').textContent = `${available} artifact(s) loaded`;

      const testGrid = $('bm-test-grid');
      testGrid.replaceChildren();
      const tm = data.test_metrics;
      const vm = data.val_metrics;
      if (tm) {
        $('bm-test-n').textContent = `TEST · N = ${tm.sample_count ?? '--'}`;
        const protoEl = $('bm-test-protocol');
        if (protoEl) {
          protoEl.textContent = vm
            ? `Split: TEST (N=${tm.sample_count ?? '--'}) · VAL MAE: ${fmt(vm.mae, 2, '%')} (N=${vm.sample_count ?? '--'}) · 4-clip`
            : `Split: TEST (N=${tm.sample_count ?? '--'}) · 4-clip average`;
        }
        testGrid.appendChild(makeMetricTile('MAE', fmt(tm.mae, 2, '%')));
        testGrid.appendChild(makeMetricTile('RMSE', fmt(tm.rmse, 2, '%')));
        testGrid.appendChild(makeMetricTile('Pearson r', fmt(tm.pearson_r, 3)));
        testGrid.appendChild(makeMetricTile('R²', fmt(tm.r2, 3)));
        testGrid.appendChild(makeMetricTile('Low-EF Acc', fmtPct(tm.binary_low_ef_accuracy, 1)));
        testGrid.appendChild(makeMetricTile('Bias', fmt(tm.bland_altman_bias, 2, '%')));
      } else {
        $('bm-test-n').textContent = 'Unavailable';
      }

      const xaiGrid = $('bm-xai-grid');
      xaiGrid.replaceChildren();
      const xm = data.xai_metrics;
      const xaiProtoEl = $('bm-xai-protocol');
      if (xm) {
        $('bm-xai-meta').textContent = `TEST · N = ${xm.evaluated_samples ?? '--'}`;
        if (xaiProtoEl) {
          xaiProtoEl.textContent = `Split: TEST · Layer: ${xm.target_layer || 'layer3'} · Mode: ${xm.cam_mode || 'dir_layercam'} · ${xm.clip_protocol || 'single phase-aligned clip'}`;
        }
        const ov = xm.overall_fidelity || {};
        const wallOv = (xm.myocardial_wall_metrics || {}).overall_fidelity || {};

        xaiGrid.appendChild(makeMetricTile('Cavity IoU', fmt(ov.iou_mean, 3)));
        xaiGrid.appendChild(makeMetricTile('Cavity Dice', fmt(ov.dice_mean, 3)));
        xaiGrid.appendChild(makeMetricTile('Pointing Hit', fmtPct(ov.pointing_game_accuracy, 1)));
        xaiGrid.appendChild(makeMetricTile('Wall IoU', fmt(wallOv.iou_mean, 3)));
        xaiGrid.appendChild(makeMetricTile('Edge ≤4px', fmtPct(xm.border_peak_rate, 1)));
        xaiGrid.appendChild(makeMetricTile('Out-of-Fan', fmtPct(xm.out_of_fan_peak_rate, 1)));
      } else {
        $('bm-xai-meta').textContent = data.xai_status === 'pending_dir_layercam' ? 'Pending' : 'Unavailable';
        if (xaiProtoEl) {
          xaiProtoEl.textContent = 'Layer: layer3 · Mode: dir_layercam · Legacy layer3+abs JSON intentionally withheld';
        }
        const note = document.createElement('div');
        note.className = 'col-span-full rounded-sm bg-surface-container border border-outline-variant p-gutter-md font-body text-body-sm text-on-surface-variant';
        note.textContent = 'Pending dir_layercam evaluation (outputs/xai_metrics_dir_layercam.json not yet generated).';
        xaiGrid.appendChild(note);
      }

      const tbody = $('bm-deg-tbody');
      tbody.replaceChildren();
      const dm = data.degradation_metrics;
      if (dm && dm.regimes) {
        $('bm-deg-meta').textContent = `${dm.split || 'TEST'} · N = ${dm.n_samples ?? '--'}`;
        const degProtoEl = $('bm-deg-protocol');
        if (degProtoEl) {
          degProtoEl.textContent = `Split: ${dm.split || 'TEST'} · Clip mode: ${dm.num_clips || 4}-clip (${dm.num_frames || 32}f, stride ${dm.stride || 2}) · Pre-norm [0,1]`;
        }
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

      // Dynamic Card D: Matched 4-Clip Calibration & ROC Screening
      const calCard = $('bm-cal-card');
      const calGrid = $('bm-cal-grid');
      if (calCard && calGrid) {
        calGrid.replaceChildren();
        const cal = data.calibration_4clip;
        if (cal) {
          const params = cal.calibration_params || {};
          const tmCal = (cal.test_metrics || {}).calibrated || {};
          const s50 = (cal.screening || {}).ef_lt_50 || {};
          const s40 = (cal.screening || {}).ef_lt_40 || {};
          $('bm-cal-meta').textContent = `VAL N=${cal.n_val ?? '--'} · TEST N=${cal.n_test ?? '--'}`;
          calGrid.appendChild(makeMetricTile('OLS Slope', fmt(params.slope, 4)));
          calGrid.appendChild(makeMetricTile('OLS Intercept', fmt(params.intercept, 3)));
          calGrid.appendChild(makeMetricTile('TEST Cal MAE', fmt(tmCal.mae, 2, '%')));
          calGrid.appendChild(makeMetricTile('TEST AUC <50% / <40%', `${fmt(s50.test_roc_auc_raw, 3)} / ${fmt(s40.test_roc_auc_raw, 3)}`));
          calCard.hidden = false;
        } else {
          calCard.hidden = true;
        }
      }

      // Dynamic Card E: CAMUS External Validation (N=500)
      const camusCard = $('bm-camus-card');
      const camusGrid = $('bm-camus-grid');
      if (camusCard && camusGrid) {
        camusGrid.replaceChildren();
        const camus = data.camus_external_validation;
        if (camus) {
          const raw = camus.raw_metrics || {};
          const calM = camus.calibrated_metrics || {};
          const auc = camus.screening_auc || {};
          const extXai = camus.external_xai_dir_layercam || {};
          $('bm-camus-meta').textContent = `External · N = ${raw.n ?? 500}`;
          const camProto = $('bm-camus-protocol');
          if (camProto) {
            camProto.textContent = `${camus.dataset || 'CAMUS zero-shot'} · Cal source: ${camus.calibration_source || 'EchoNet VAL'}`;
          }
          camusGrid.appendChild(makeMetricTile('Raw MAE / Cal MAE', `${fmt(raw.mae, 2, '%')} / ${fmt(calM.mae, 2, '%')}`));
          camusGrid.appendChild(makeMetricTile('Pearson r / Bias', `${fmt(raw.r, 3)} / ${fmt(raw.bias, 2, '%')}`));
          camusGrid.appendChild(makeMetricTile('AUC <50% / <40% / <35%', `${fmt((auc.ef_lt_50 || {}).roc_auc, 3)} / ${fmt((auc.ef_lt_40 || {}).roc_auc, 3)} / ${fmt((auc.ef_lt_35 || {}).roc_auc, 3)}`));
          camusGrid.appendChild(makeMetricTile('Wall IoU / Hit (dir_layercam)', `${fmt(extXai.lv_cavity_plus_myo_iou, 3)} / ${fmtPct(extXai.lv_cavity_plus_myo_pointing_acc, 1)}`));
          camusCard.hidden = false;
        } else {
          camusCard.hidden = true;
        }
      }

      // Dynamic Card F: Joint Degradation + Faithful XAI
      const jointCard = $('bm-joint-card');
      const jointBody = $('bm-joint-tbody');
      if (jointCard && jointBody) {
        jointBody.replaceChildren();
        const jd = data.joint_degradation_xai;
        if (jd && jd.regimes) {
          $('bm-joint-meta').textContent = `${jd.split || 'TEST'} · N = ${jd.evaluated_samples ?? '--'}`;
          const jProto = $('bm-joint-protocol');
          if (jProto) {
            jProto.textContent = `Split: ${jd.split || 'TEST'} · Layer: ${jd.target_layer || 'layer3'} · Mode: ${jd.cam_mode || 'dir_layercam'} · Protocol: ${jd.clip_protocol || 'single phase-aligned clip'}`;
          }
          Object.entries(jd.regimes).forEach(([key, r]) => {
            const tr = document.createElement('tr');
            tr.className = 'border-b border-outline-variant/60 last:border-b-0 hover:bg-surface-container-high/60';
            const cells = [
              { text: r.label || REGIME_LABELS[key] || key, cls: 'py-gutter-sm pr-gutter-md font-body text-body-sm text-on-surface' },
              { text: fmt(r.mae, 2), cls: 'py-gutter-sm px-gutter-sm text-right tabular-nums' },
              { text: fmt(r.cavity_iou, 4), cls: 'py-gutter-sm px-gutter-sm text-right tabular-nums' },
              { text: fmt(r.wall_iou, 4), cls: 'py-gutter-sm px-gutter-sm text-right tabular-nums' },
              { text: fmtPct(r.wall_pointing_game, 1), cls: 'py-gutter-sm px-gutter-sm text-right tabular-nums' },
              { text: fmtPct(r.border_peak_rate, 1), cls: 'py-gutter-sm px-gutter-sm text-right tabular-nums' },
              { text: fmtPct(r.out_of_fan_peak_rate, 1), cls: 'py-gutter-sm pl-gutter-sm text-right tabular-nums' },
            ];
            cells.forEach((c) => {
              const td = document.createElement('td');
              td.className = c.cls;
              td.textContent = c.text;
              tr.appendChild(td);
            });
            jointBody.appendChild(tr);
          });
          jointCard.hidden = false;
        } else {
          jointCard.hidden = true;
        }
      }
    } catch {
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
    setIntakeLoading(true, 'Uploading echocardiogram...', 'Step 1 of 2');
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
      setIntakeLoading(true, 'Estimating pumping strength...', 'Automated LVEF Analysis');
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
        showError('analysis-error', 'analysis-error-text', err.message || 'Could not update assessment.');
      } else {
        showError('intake-error', 'intake-error-text', err.message || 'Assessment failed.');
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
    span.textContent = 'Generating focus map...';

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
      if (!res.ok || data.error) throw new Error(data.error || `Could not generate focus map (${res.status})`);
      renderExplain(data);
      showView('explain');
    } catch (err) {
      showError('analysis-error', 'analysis-error-text', err.message || 'Could not generate focus map.');
    } finally {
      btn.disabled = false;
      span.textContent = orig;
    }
  }

  function buildTextReport() {
    const p = state.predictPayload;
    if (!p) return '';
    const sf = state.explainPayload && state.explainPayload.spatial_focus;
    const ef = Number(p.predicted_lvef);
    const reason = (sf && sf.flag_reason) || getPlainEnglishReason(ef);
    const lines = [
      'CardioAI Automated LVEF Report',
      `Study: ${state.filename || 'Uploaded study'}`,
      `Image Condition: ${REGIME_LABELS[p.degradation_regime || state.regime] || state.regime}`,
      `Estimated LVEF: ${ef.toFixed(1)}%`,
      `Risk Level: ${p.heart_risk_level}`,
      `Classification: ${p.ase_classification}`,
      '',
      `Clinical Summary: ${reason}`,
    ];
    if (sf) {
      lines.push(
        `Focus Region: ${sf.anatomical_region} (${sf.highlighted_area_pct}% highlighted)`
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

    // Explicit Benchmarks toggle only
    $('btn-opening-benchmarks').addEventListener('click', openBenchmarks);
    $('btn-analysis-benchmarks').addEventListener('click', openBenchmarks);
    $('btn-close-benchmarks').addEventListener('click', closeBenchmarks);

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
      renderSvgDot(state.explainPayload && state.explainPayload.spatial_focus);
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
        focus_map: state.explainPayload
          ? {
              overall_lvef: state.explainPayload.overall_lvef,
              explained_clip_lvef: state.explainPayload.explained_clip_lvef,
              clip_index: state.explainPayload.clip_index,
              start_frame: state.explainPayload.start_frame,
              target_layer: state.explainPayload.target_layer,
              cam_mode: state.explainPayload.cam_mode,
              degradation_regime: state.explainPayload.degradation_regime,
              quality_warning: state.explainPayload.quality_warning,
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
  });
})();

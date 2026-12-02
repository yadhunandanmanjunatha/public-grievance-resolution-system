/**
 * Public Grievance Redressal Portal — Client Application
 */
(function () {
  "use strict";

  const state = {
    grievances: [],
    selectedId: null,
    selectedDetail: null,
    analytics: null,
    charter: null,
    uiLang: "en",
    uploadedAttachments: [],
    gps: null, // { lat, lon, accuracy, source }
    fontScalePx: 14,
    lastChatRefId: null,
    selectedBatchIds: new Set(),
    mapMode: "both", // "both" | "heat" | "pins"
    mapUrgencyFilter: "all", // "all" | "urgent" | "active" | "overdue"
    mapRegionFilter: "ALL",
    selectedZoneKey: null,
  };

  let grievanceMap = null;
  let grievanceHeatLayer = null;
  let grievancePinLayer = null;
  let grievanceZoneLayer = null;
  let mapHasInitialBounds = false;

  const LOCALIZED_QUICK_QUERIES = {
    en: {
      status: "Status of GRV-2026-0001",
      sla: "What are the SLA timelines?",
      helplines: "List department helplines",
      guide: "How do I attach photos and GPS location?",
    },
    hi: {
      status: "GRV-2026-0001 की स्थिति बताएं",
      sla: "SLA समय-सीमा क्या है?",
      helplines: "विभाग हेल्पलाइन नंबर दिखाएं",
      guide: "फोटो और GPS लोकेशन कैसे जोड़ें?",
    },
    kn: {
      status: "GRV-2026-0001 ಸ್ಥಿತಿ ತಿಳಿಸಿ",
      sla: "SLA ಕಾಲಮಿತಿ ಏನು?",
      helplines: "ಇಲಾಖೆ ಸಹಾಯವಾಣಿ ಸಂಖ್ಯೆಗಳು",
      guide: "ಫೋಟೋ ಮತ್ತು GPS ಸ್ಥಳ ಹೇಗೆ ಸೇರಿಸುವುದು?",
    },
    ta: {
      status: "GRV-2026-0001 நிலை என்ன?",
      sla: "SLA கால அளவு என்ன?",
      helplines: "துறை உதவி எண்கள்",
      guide: "புகைப்படம் மற்றும் GPS இடம் எப்படி இணைப்பது?",
    },
    te: {
      status: "GRV-2026-0001 స్థితి చెప్పండి",
      sla: "SLA గడువులు ఏమిటి?",
      helplines: "విభాగాల హెల్ప్‌లైన్ నంబర్లు",
      guide: "ఫోటోలు మరియు GPS లొకేషన్ ఎలా జోడించాలి?",
    },
    mr: {
      status: "GRV-2026-0001 स्थिती सांगा",
      sla: "SLA कालमर्यादा काय आहे?",
      helplines: "विभाग हेल्पलाइन क्रमांक",
      guide: "फोटो आणि GPS लोकेशन कसे जोडावे?",
    },
    bn: {
      status: "GRV-2026-0001 অবস্থা জানান",
      sla: "SLA সময়সীমা কী?",
      helplines: "দপ্তর হেল্পলাইন নম্বর",
      guide: "ছবি ও GPS অবস্থান কীভাবে যুক্ত করব?",
    },
  };

  function escapeHtml(str) {
    if (str === null || str === undefined) return "";
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function urgencyBadgeClass(level) {
    if (level === "Critical") return "badge-critical";
    if (level === "High") return "badge-high";
    if (level === "Medium") return "badge-medium";
    return "badge-low";
  }

  function statusBadgeClass(status) {
    if (status === "Resolved") return "badge-low";
    if (status === "In Progress") return "badge-medium";
    if (status === "Assigned") return "badge-high";
    return "badge-neutral";
  }

  function formatRelativeTime(iso) {
    if (!iso) return "";
    const diffMs = Date.now() - new Date(iso).getTime();
    const hours = Math.max(0, Math.round(diffMs / 3600000));
    if (hours < 1) return "Just now";
    if (hours < 24) return `${hours}h ago`;
    const days = Math.floor(hours / 24);
    return `${days}d ${hours % 24}h ago`;
  }

  function formatSlaText(item) {
    if (item.status === "Resolved") return `${item.sla_hours}h SLA (Closed)`;
    if (item.is_sla_breached) return `Overdue by ${Math.abs(item.sla_remaining_hours)}h`;
    return `${item.sla_remaining_hours}h left (${item.sla_hours}h SLA)`;
  }

  function formatBytes(bytes) {
    if (!bytes) return "0 KB";
    if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  }

  async function apiJson(url, options) {
    const res = await fetch(url, {
      headers: { "Content-Type": "application/json" },
      ...options,
    });
    if (!res.ok) {
      const errText = await res.text();
      throw new Error(errText || `Request failed (${res.status})`);
    }
    return res.json();
  }

  /* ---------------- Accessibility & UI Localization ---------------- */
  function adjustFontSize(delta) {
    state.fontScalePx = delta === 0 ? 14 : Math.min(18, Math.max(12, state.fontScalePx + delta));
    document.documentElement.style.fontSize = `${state.fontScalePx}px`;
  }

  function speakPortalSummary() {
    if (!("speechSynthesis" in window)) return;
    const s = state.analytics?.summary;
    const text = s
      ? `Public Grievance Redressal Portal. Total grievances tracked: ${s.total}. Resolved: ${s.resolved_count}. Active pending: ${s.open_active}. SLA overdue: ${s.sla_breached_count}. Call 1902 or 1533 for helpline support.`
      : "Public Grievance Redressal Portal. Call 1902 or 1533 for helpline support.";
    window.speechSynthesis.cancel();
    setTimeout(() => {
      const utter = new SpeechSynthesisUtterance(text);
      utter.lang = VOICE_LOCALE_MAP[state.uiLang] || "en-IN";
      window.speechSynthesis.speak(utter);
    }, 60);
  }

  const VOICE_LOCALE_MAP = {
    en: "en-IN",
    hi: "hi-IN",
    kn: "kn-IN",
    ta: "ta-IN",
    te: "te-IN",
    mr: "mr-IN",
    bn: "bn-IN",
  };

  let activeSpeechSession = null; // { target, recognition }

  function applyUiLanguage(lang) {
    state.uiLang = lang;
    const dict = (window.CIVIC_I18N && window.CIVIC_I18N[lang]) || window.CIVIC_I18N.en;
    document.querySelectorAll("[data-i18n]").forEach((el) => {
      const key = el.getAttribute("data-i18n");
      if (dict[key]) el.textContent = dict[key];
    });
    const phMap = [
      ["inp-name", "phName"],
      ["inp-contact", "phContact"],
      ["inp-location", "phLocation"],
      ["inp-title", "phTitle"],
      ["inp-description", "phDescription"],
      ["helpdesk-input", "helpdeskPlaceholder"],
    ];
    phMap.forEach(([id, key]) => {
      const el = document.getElementById(id);
      if (el && dict[key]) el.setAttribute("placeholder", dict[key]);
    });
    const locale = VOICE_LOCALE_MAP[lang] || "en-IN";
    const descVoiceSel = document.getElementById("voice-lang-desc");
    const chatVoiceSel = document.getElementById("voice-lang-chat");
    if (descVoiceSel) descVoiceSel.value = locale;
    if (chatVoiceSel) chatVoiceSel.value = locale;
  }

  /* ---------------- Speech-to-Text (Web Speech API with Resilient Error & Locale Handling) ---------------- */
  function setVoiceStatus(target, text, mode) {
    if (target === "desc") {
      const el = document.getElementById("voice-desc-status");
      if (!el) return;
      el.className = "voice-status" + (mode ? ` ${mode}` : "");
      el.textContent = text || "";
    } else {
      const el = document.getElementById("voice-chat-status");
      if (!el) return;
      el.className = "voice-chat-status" + (text ? " active" : "");
      el.textContent = text || "";
    }
  }

  function formatSpeechError(errCode) {
    if (errCode === "not-allowed" || errCode === "permission-denied") {
      return "Microphone permission denied. Allow microphone access in your browser address bar, then try again.";
    }
    if (errCode === "service-not-allowed") {
      return "Browser speech service is disabled. Enable Dictation / Speech Recognition in browser/macOS settings (or press Fn twice to use macOS Dictation).";
    }
    if (errCode === "network") {
      return "Browser speech service unreachable (network/privacy blocker). In Brave/offline mode, use Chrome/Safari or press Fn twice for built-in macOS Dictation.";
    }
    if (errCode === "no-speech") {
      return "No speech detected. Please speak clearly into your microphone and try again.";
    }
    if (errCode === "audio-capture") {
      return "No active microphone detected. Please check your input device.";
    }
    return `Voice input error (${errCode}). You can also press Fn twice on macOS to dictate directly.`;
  }

  function stopActiveSpeech(preserveStatus) {
    if (!activeSpeechSession) return;
    const prev = activeSpeechSession;
    activeSpeechSession = null;
    try {
      prev.recognition.stop();
    } catch (_) {}

    const descBtn = document.getElementById("btn-voice-desc");
    const descLbl = document.getElementById("btn-voice-desc-lbl");
    const chatBtn = document.getElementById("btn-voice-chat");

    if (descBtn) {
      descBtn.classList.remove("recording");
      descBtn.setAttribute("aria-pressed", "false");
    }
    if (descLbl) {
      const dict = (window.CIVIC_I18N && window.CIVIC_I18N[state.uiLang]) || window.CIVIC_I18N.en;
      descLbl.textContent = dict.btnVoiceInput || "Speak Complaint";
    }
    if (chatBtn) {
      chatBtn.classList.remove("recording");
      chatBtn.setAttribute("aria-pressed", "false");
    }
    if (!preserveStatus) {
      setVoiceStatus(prev.target, "", "");
    }
  }

  function startSpeechDictation(target, overrideLang) {
    if (!overrideLang && activeSpeechSession && activeSpeechSession.target === target) {
      stopActiveSpeech(false);
      return;
    }
    stopActiveSpeech(false);

    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRecognition) {
      setVoiceStatus(
        target,
        "Speech-to-Text API is unavailable in this browser. Open in Chrome/Edge/Safari, or press Fn twice on macOS to dictate.",
        "error"
      );
      return;
    }

    const isDesc = target === "desc";
    const langSel = document.getElementById(isDesc ? "voice-lang-desc" : "voice-lang-chat");
    const langCode = overrideLang || (langSel && langSel.value) || VOICE_LOCALE_MAP[state.uiLang] || navigator.language || "en-US";

    const recognition = new SpeechRecognition();
    recognition.lang = langCode;
    // Use single-utterance mode when fallback/retry or Safari to avoid premature continuous aborts
    const isSafari = /^((?!chrome|android).)*safari/i.test(navigator.userAgent);
    recognition.continuous = isDesc && !isSafari;
    recognition.interimResults = true;
    recognition.maxAlternatives = 1;

    let hadError = false;
    let retriedLocale = false;
    activeSpeechSession = { target, recognition };

    if (isDesc) {
      const btn = document.getElementById("btn-voice-desc");
      const lbl = document.getElementById("btn-voice-desc-lbl");
      const textarea = document.getElementById("inp-description");
      let committedBase = textarea.value.trim();

      btn.classList.add("recording");
      btn.setAttribute("aria-pressed", "true");
      lbl.textContent = "Stop Listening";
      setVoiceStatus("desc", `Listening (${langCode})... Speak your grievance clearly.`, "active");

      recognition.onresult = (event) => {
        let interim = "";
        for (let i = event.resultIndex; i < event.results.length; i++) {
          const textChunk = event.results[i][0].transcript.trim();
          if (event.results[i].isFinal) {
            committedBase = committedBase ? `${committedBase} ${textChunk}` : textChunk;
          } else {
            interim = interim ? `${interim} ${textChunk}` : textChunk;
          }
        }
        textarea.value = interim ? (committedBase ? `${committedBase} ${interim}` : interim) : committedBase;
        if (!interim) runIntakePreview();
      };

      recognition.onerror = (event) => {
        if (event.error === "language-not-supported" && langCode !== "en-US" && !overrideLang) {
          retriedLocale = true;
          stopActiveSpeech(false);
          startSpeechDictation("desc", "en-US");
          return;
        }
        hadError = true;
        stopActiveSpeech(true);
        setVoiceStatus("desc", formatSpeechError(event.error), "error");
      };

      recognition.onend = () => {
        if (retriedLocale) return;
        if (!hadError && activeSpeechSession && activeSpeechSession.recognition === recognition) {
          stopActiveSpeech(false);
          runIntakePreview();
        }
      };
    } else {
      const btn = document.getElementById("btn-voice-chat");
      const inputEl = document.getElementById("helpdesk-input");
      let finalTranscript = "";

      btn.classList.add("recording");
      btn.setAttribute("aria-pressed", "true");
      setVoiceStatus("chat", `Listening (${langCode})... Speak your question`, "active");

      recognition.onresult = (event) => {
        let interim = "";
        for (let i = event.resultIndex; i < event.results.length; i++) {
          const chunk = event.results[i][0].transcript.trim();
          if (event.results[i].isFinal) {
            finalTranscript = finalTranscript ? `${finalTranscript} ${chunk}` : chunk;
          } else {
            interim = interim ? `${interim} ${chunk}` : chunk;
          }
        }
        inputEl.value = finalTranscript || interim;
      };

      recognition.onerror = (event) => {
        if (event.error === "language-not-supported" && langCode !== "en-US" && !overrideLang) {
          retriedLocale = true;
          stopActiveSpeech(false);
          startSpeechDictation("chat", "en-US");
          return;
        }
        hadError = true;
        stopActiveSpeech(true);
        setVoiceStatus("chat", formatSpeechError(event.error), "error");
      };

      recognition.onend = () => {
        if (retriedLocale || hadError) return;
        const textToSend = finalTranscript.trim();
        if (activeSpeechSession && activeSpeechSession.recognition === recognition) {
          stopActiveSpeech(false);
        }
        if (textToSend) {
          inputEl.value = "";
          sendHelpdeskQuery(textToSend);
        } else {
          setVoiceStatus("chat", "No speech captured. Tap the microphone and speak clearly.", "error");
        }
      };
    }

    try {
      recognition.start();
    } catch (err) {
      stopActiveSpeech(true);
      setVoiceStatus(target, `Unable to start microphone: ${err.message || err}`, "error");
    }
  }

  /* ---------------- Navigation ---------------- */
  function switchTab(tabName) {
    document.querySelectorAll(".nav-tab").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.tab === tabName);
    });
    document.querySelectorAll(".view-section").forEach((sec) => {
      sec.classList.toggle("active", sec.id === `view-${tabName}`);
    });
    if (tabName === "analytics") {
      loadAnalytics();
      if (grievanceMap) {
        setTimeout(() => grievanceMap.invalidateSize(), 60);
      }
    }
    if (tabName === "charter") loadCharter();
    if (tabName === "queue") loadQueue();
    if (tabName === "updates") loadNotifications();
  }

  /* ---------------- Image Lightbox ---------------- */
  function openImageModal(url, title) {
    document.getElementById("image-modal-img").src = url;
    document.getElementById("image-modal-title").textContent = title || "Photographic Evidence";
    document.getElementById("image-modal").classList.add("open");
  }

  function closeImageModal() {
    document.getElementById("image-modal").classList.remove("open");
    document.getElementById("image-modal-img").src = "";
  }

  /* ---------------- GPS Capture ---------------- */
  function renderGpsStatus() {
    const statusEl = document.getElementById("gps-status-text");
    const clearBtn = document.getElementById("btn-clear-gps");
    if (!state.gps) {
      const dict = (window.CIVIC_I18N && window.CIVIC_I18N[state.uiLang]) || window.CIVIC_I18N.en;
      statusEl.className = "gps-status";
      statusEl.innerHTML = escapeHtml(dict.gpsOptionalHint);
      clearBtn.style.display = "none";
      return;
    }
    const latStr = state.gps.lat.toFixed(5);
    const lonStr = state.gps.lon.toFixed(5);
    const accStr = state.gps.accuracy ? ` (±${Math.round(state.gps.accuracy)}m)` : "";
    const srcNote = state.gps.source === "exif" ? " (from Photo EXIF)" : "";
    const mapUrl = `https://www.openstreetmap.org/?mlat=${latStr}&mlon=${lonStr}#map=17/${latStr}/${lonStr}`;
    statusEl.className = "gps-status captured";
    statusEl.innerHTML = `GPS Captured${escapeHtml(srcNote)}: <span class="tabular">${latStr}, ${lonStr}</span>${escapeHtml(accStr)} &mdash; <a class="map-link" href="${mapUrl}" target="_blank" rel="noopener noreferrer">View on Map</a>`;
    clearBtn.style.display = "inline-flex";
  }

  function captureGpsLocation() {
    const statusEl = document.getElementById("gps-status-text");
    if (!navigator.geolocation) {
      statusEl.className = "gps-status";
      statusEl.textContent = "Geolocation is not supported by this browser. Please enter Ward / Locality manually.";
      return;
    }
    statusEl.className = "gps-status";
    statusEl.textContent = "Acquiring device GPS location (please allow browser permission)...";
    navigator.geolocation.getCurrentPosition(
      (pos) => {
        state.gps = {
          lat: pos.coords.latitude,
          lon: pos.coords.longitude,
          accuracy: pos.coords.accuracy,
          source: "device",
        };
        renderGpsStatus();
        runIntakePreview();
      },
      (err) => {
        statusEl.className = "gps-status";
        statusEl.textContent = `Unable to access GPS (${err.message}). You may still enter your locality manually.`;
      },
      { enableHighAccuracy: true, timeout: 10000, maximumAge: 60000 }
    );
  }

  function clearGpsLocation() {
    state.gps = null;
    renderGpsStatus();
  }

  /* ---------------- Notifications & Citizen Updates ---------------- */
  async function loadNotifications() {
    const filterVal = document.getElementById("notif-filter-input")?.value.trim() || "";
    const params = new URLSearchParams();
    if (filterVal) params.set("contact", filterVal);

    const data = await apiJson(`/api/notifications?${params.toString()}`);
    const badge = document.getElementById("notif-badge-count");
    if (badge) badge.textContent = String(data.unread_count ?? 0);

    const container = document.getElementById("notifications-list-body");
    if (!container) return;
    const items = data.items || [];
    if (!items.length) {
      container.innerHTML = '<div class="empty-state">No citizen updates or alerts match your filter.</div>';
      return;
    }

    container.innerHTML = `
      <table class="data-table">
        <thead>
          <tr>
            <th>Reference ID</th>
            <th>Update Notice &amp; Action Taken</th>
            <th>Notification Channel</th>
            <th>Timestamp</th>
            <th>Action</th>
          </tr>
        </thead>
        <tbody>
          ${items
            .map(
              (n) => `
              <tr class="${n.is_read ? "" : "selected"}" style="cursor:default;">
                <td class="tabular">
                  <strong style="color:var(--gov-navy);">${escapeHtml(n.reference_id)}</strong>
                  ${!n.is_read ? '<div><span class="badge badge-medium" style="margin-top:3px;">New Notice</span></div>' : ""}
                </td>
                <td>
                  <div class="row-title">${escapeHtml(n.title)}</div>
                  <div style="font-size:12.5px;color:var(--text-secondary);">${escapeHtml(n.message)}</div>
                </td>
                <td>
                  <span class="badge badge-neutral">${escapeHtml(n.channel)}</span>
                  <div class="row-meta" style="margin-top:3px;">Dispatched to registered contact (Privacy Protected)</div>
                </td>
                <td class="tabular" style="font-size:12px;color:var(--text-muted);">${new Date(n.created_at).toLocaleString()}</td>
                <td>
                  <div style="display:flex;gap:6px;flex-wrap:wrap;">
                    <button type="button" class="btn btn-secondary btn-sm" data-notif-grievance="${n.grievance_id}">View Docket</button>
                    ${!n.is_read ? `<button type="button" class="btn btn-secondary btn-sm" data-notif-read="${n.id}">Acknowledge</button>` : ""}
                  </div>
                </td>
              </tr>
            `
            )
            .join("")}
        </tbody>
      </table>
    `;

    container.querySelectorAll("button[data-notif-grievance]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.selectedId = Number(btn.dataset.notifGrievance);
        switchTab("queue");
      });
    });

    container.querySelectorAll("button[data-notif-read]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        await apiJson(`/api/notifications/${btn.dataset.notifRead}/read`, { method: "POST" });
        loadNotifications();
      });
    });
  }

  /* ---------------- Queue & Filters ---------------- */
  function buildQueueParams() {
    const params = new URLSearchParams();
    const search = document.getElementById("filter-search").value.trim();
    const dept = document.getElementById("filter-dept").value;
    const urgency = document.getElementById("filter-urgency").value;
    const status = document.getElementById("filter-status").value;
    const lang = document.getElementById("filter-lang").value;
    const dups = document.getElementById("filter-dups").checked;
    const breached = document.getElementById("filter-breached").checked;

    if (search) params.set("search", search);
    if (dept && dept !== "All") params.set("category", dept);
    if (urgency && urgency !== "All") params.set("urgency_level", urgency);
    if (status && status !== "All") params.set("status", status);
    if (lang && lang !== "All") params.set("language_code", lang);
    if (dups) params.set("duplicates_only", "true");
    if (breached) params.set("sla_breached_only", "true");
    return params;
  }

  async function loadQueue() {
    const params = buildQueueParams();
    const exportBtn = document.getElementById("btn-export-queue-csv");
    if (exportBtn) exportBtn.href = `/api/grievances/export.csv?${params.toString()}`;

    const data = await apiJson(`/api/grievances?${params.toString()}`);
    state.grievances = data.items || [];
    renderQueueTable();

    if (state.grievances.length > 0) {
      const stillPresent = state.grievances.some((g) => g.id === state.selectedId);
      if (!stillPresent) state.selectedId = state.grievances[0].id;
      await selectAndRenderDetail(state.selectedId);
    } else {
      state.selectedId = null;
      state.selectedDetail = null;
      document.getElementById("detail-ref-badge").textContent = "No selection";
      document.getElementById("detail-body").innerHTML =
        '<div class="empty-state">No grievances match the current filter criteria.</div>';
    }
  }

  async function selectAndRenderDetail(grievanceId) {
    state.selectedId = grievanceId;
    renderQueueTable();
    const fullItem = await apiJson(`/api/grievances/${grievanceId}`);
    state.selectedDetail = fullItem;
    renderDetailPane();
  }

  function updateBatchBarUi() {
    const bar = document.getElementById("batch-bar");
    const hint = document.getElementById("queue-sort-hint");
    const cnt = state.selectedBatchIds.size;
    if (bar && hint) {
      bar.style.display = cnt > 0 ? "flex" : "none";
      hint.style.display = cnt > 0 ? "none" : "inline";
      const lbl = document.getElementById("batch-selected-cnt");
      if (lbl) lbl.textContent = `${cnt} selected`;
    }
  }

  function renderQueueTable() {
    const tbody = document.getElementById("queue-tbody");
    document.getElementById("queue-count").textContent = String(state.grievances.length);

    if (!state.grievances.length) {
      tbody.innerHTML =
        '<tr><td colspan="6" class="empty-state">No matching grievance records found.</td></tr>';
      return;
    }

    tbody.innerHTML = state.grievances
      .map((item) => {
        const isSelected = item.id === state.selectedId;
        const isChecked = state.selectedBatchIds.has(item.id);
        const dupTag =
          item.is_duplicate
            ? `<span class="badge badge-duplicate">Duplicate of ${escapeHtml(item.parent_reference_id || "Existing")}</span>`
            : item.match_status === "Related"
            ? `<span class="badge badge-duplicate">Related (${Math.round(item.best_similarity * 100)}%)</span>`
            : "";

        const linkedTag =
          item.linked_duplicates_count > 0
            ? `<span class="badge badge-neutral">${item.linked_duplicates_count + 1} Citizens Affected</span>`
            : "";

        const photoTag =
          item.attachments && item.attachments.length
            ? `<span class="badge badge-neutral">${item.attachments.length} Photo${item.attachments.length > 1 ? "s" : ""}</span>`
            : "";

        const gpsTag =
          item.gps_latitude !== null && item.gps_latitude !== undefined
            ? `<span class="badge badge-neutral">GPS Verified</span>`
            : "";

        const escTag = item.escalated
          ? `<span class="badge badge-critical">Level ${item.escalation_level || 1} Escalated</span>`
          : "";

        const locs = (item.entities && item.entities.locations) || [];
        const locLabel = locs[0] || item.submitted_location || "Unspecified locality";

        return `
          <tr data-id="${item.id}" class="${isSelected ? "selected" : ""}">
            <td>
              <input type="checkbox" class="batch-row-cb" data-cb-id="${item.id}" ${isChecked ? "checked" : ""} aria-label="Select ${escapeHtml(item.reference_id)}" />
            </td>
            <td>
              <div class="tabular" style="font-weight:700;color:var(--gov-navy);">${escapeHtml(item.reference_id)}</div>
              <div class="row-meta">${escapeHtml(item.language_name)}</div>
              <div class="row-meta">${formatRelativeTime(item.created_at)}</div>
            </td>
            <td>
              <div class="row-title">${escapeHtml(item.title || item.description.slice(0, 72))}</div>
              <div class="row-meta">${escapeHtml(locLabel)} &bull; ${escapeHtml(item.citizen_name)}</div>
              <div style="margin-top:4px;display:flex;gap:4px;flex-wrap:wrap;">${escTag}${dupTag}${linkedTag}${photoTag}${gpsTag}</div>
            </td>
            <td>
              <div style="font-weight:600;">${escapeHtml(item.category)}</div>
              <div class="row-meta tabular">${escapeHtml(item.department_code)}</div>
            </td>
            <td>
              <span class="badge ${urgencyBadgeClass(item.urgency_level)}">${escapeHtml(item.urgency_level)}</span>
              <div class="row-meta tabular" style="margin-top:3px;${item.is_sla_breached ? "color:var(--critical-text);font-weight:700;" : ""}">
                ${escapeHtml(formatSlaText(item))}
              </div>
            </td>
            <td>
              <span class="badge ${statusBadgeClass(item.status)}">${escapeHtml(item.status)}</span>
            </td>
          </tr>
        `;
      })
      .join("");

    tbody.querySelectorAll(".batch-row-cb").forEach((cb) => {
      cb.addEventListener("click", (e) => {
        e.stopPropagation();
        const gid = Number(cb.dataset.cbId);
        if (cb.checked) state.selectedBatchIds.add(gid);
        else state.selectedBatchIds.delete(gid);
        updateBatchBarUi();
      });
    });

    tbody.querySelectorAll("tr[data-id]").forEach((row) => {
      row.addEventListener("click", () => selectAndRenderDetail(Number(row.dataset.id)));
    });
    updateBatchBarUi();
  }

  function renderEntitiesTags(entities) {
    if (!entities) return '<span class="row-meta">None specified</span>';
    const groups = [];
    (entities.locations || []).forEach((v) => groups.push(`Locality: ${v}`));
    (entities.wards || []).forEach((v) => groups.push(`Ward / Zone: ${v}`));
    (entities.postal_codes || []).forEach((v) => groups.push(`PIN: ${v}`));
    (entities.duration_mentions || []).forEach((v) => groups.push(`Duration: ${v}`));
    (entities.infrastructure_assets || []).forEach((v) => groups.push(`Civic Asset: ${v}`));
    (entities.vulnerable_groups || []).forEach((v) => groups.push(`Affected Group: ${v}`));
    (entities.reference_ids || []).forEach((v) => groups.push(`Prior Ref: ${v}`));

    if (!groups.length) return '<span class="row-meta">No specific landmarks or durations detected</span>';
    return `<div class="tag-list">${groups.map((g) => `<span class="tag">${escapeHtml(g)}</span>`).join("")}</div>`;
  }

  function renderAttachmentsGallery(attachments) {
    if (!attachments || !attachments.length) return "";
    return `
      <div class="kv-section">
        <h4 class="kv-heading">Submitted Photographic Evidence (${attachments.length})</h4>
        <div class="attachment-grid">
          ${attachments
            .map(
              (att) => `
              <div class="attachment-thumb">
                <img src="${escapeHtml(att.url)}" alt="${escapeHtml(att.original_name)}" data-full-url="${escapeHtml(att.url)}" data-full-title="${escapeHtml(att.original_name)}" />
                <div class="attachment-meta" title="${escapeHtml(att.original_name)}">${escapeHtml(att.original_name)}</div>
                ${att.quality_status ? `<span class="attachment-badge" title="${escapeHtml(att.quality_status)}">${escapeHtml(att.quality_status)}</span>` : ""}
              </div>
            `
            )
            .join("")}
        </div>
      </div>
    `;
  }

  function renderAtrHistory(history) {
    if (!history || !history.length) return '<div class="row-meta">No action entries recorded yet.</div>';
    return `
      <div class="atr-timeline">
        ${history
          .map(
            (h) => `
            <div class="atr-step">
              <div class="atr-step-head">${escapeHtml(h.action)}</div>
              <div>${escapeHtml(h.details)}</div>
              <div class="atr-step-meta">${escapeHtml(h.actor)} &bull; ${new Date(h.created_at).toLocaleString()}</div>
            </div>
          `
          )
          .join("")}
      </div>
    `;
  }

  function renderDetailPane() {
    const item = state.selectedDetail;
    if (!item) return;

    document.getElementById("detail-ref-badge").textContent = item.reference_id;
    const deptOptions = (state.charter?.departments || [
      { name: "Water Supply & Sewerage" },
      { name: "Roads & Public Works" },
      { name: "Electricity & Street Lighting" },
      { name: "Sanitation & Solid Waste" },
      { name: "Public Health & Hospitals" },
      { name: "Public Transport & Traffic" },
      { name: "Public Safety & Enforcement" },
      { name: "Revenue, Ration & Civic Records" },
    ])
      .map(
        (d) =>
          `<option value="${escapeHtml(d.name)}" ${d.name === item.category ? "selected" : ""}>${escapeHtml(d.name)}</option>`
      )
      .join("");

    const langInfo = item.language_info || {};
    const conceptGloss = langInfo.english_concept_gloss || "";
    const dupMatches = item.duplicate_matches || [];

    const dupBlock = dupMatches.length
      ? `
        <div class="callout ${item.is_duplicate ? "callout-warn" : ""}">
          <strong>${item.is_duplicate ? "Duplicate Grievance Detected" : "Similar Active Report Found"}:</strong>
          Matches <strong class="tabular">${escapeHtml(dupMatches[0].reference_id)}</strong> (${Math.round(dupMatches[0].similarity * 100)}% match, ${escapeHtml(dupMatches[0].language_name)}).
          <div style="margin-top:4px;font-size:12px;">
            ${escapeHtml(dupMatches[0].title)}
            ${dupMatches[0].shared_locations?.length ? ` &mdash; Locality: ${escapeHtml(dupMatches[0].shared_locations.join(", "))}` : ""}
            ${dupMatches[0].distance_meters !== null && dupMatches[0].distance_meters !== undefined ? ` &mdash; GPS Distance: ${dupMatches[0].distance_meters}m` : ""}
          </div>
        </div>
      `
      : "";

    const escBanner = item.escalated
      ? `<div class="callout callout-critical"><strong>${escapeHtml(item.appellate_authority || "Appellate Authority")}:</strong> ${escapeHtml(item.escalation_reason || "Escalated for supervisory review.")}</div>`
      : item.is_sla_breached
      ? `<div class="callout callout-warn"><strong>SLA Exceeded:</strong> This grievance has exceeded its ${item.sla_hours}h resolution target by ${Math.abs(item.sla_remaining_hours)} hours.</div>`
      : "";

    const gpsHtml =
      item.gps_latitude !== null && item.gps_latitude !== undefined
        ? `<div class="kv-key">GPS Coordinates</div>
           <div class="kv-val tabular">${item.gps_latitude.toFixed(5)}, ${item.gps_longitude.toFixed(5)}
             &nbsp;<a class="map-link" href="https://www.openstreetmap.org/?mlat=${item.gps_latitude}&mlon=${item.gps_longitude}#map=17/${item.gps_latitude}/${item.gps_longitude}" target="_blank" rel="noopener noreferrer">Open Map</a>
           </div>`
        : "";

    const feedbackBlock =
      item.status === "Resolved"
        ? `
        <div class="kv-section">
          <h4 class="kv-heading">Citizen Satisfaction Feedback / Reopen Grievance</h4>
          ${
            item.citizen_rating
              ? `<div class="callout callout-success">Citizen Feedback Recorded: <strong>${item.citizen_rating}/5</strong> &mdash; ${escapeHtml(item.citizen_feedback)}</div>`
              : `
              <form id="citizen-feedback-form">
                <div class="form-row">
                  <div class="form-group">
                    <label class="form-label" for="fb-rating">Satisfaction Rating</label>
                    <select id="fb-rating" class="form-control">
                      <option value="5">5 - Fully Satisfied</option>
                      <option value="4">4 - Good</option>
                      <option value="3">3 - Acceptable</option>
                      <option value="2">2 - Unsatisfactory (Reopen)</option>
                      <option value="1">1 - Issue Unresolved (Reopen &amp; Escalate)</option>
                    </select>
                  </div>
                  <div class="form-group">
                    <label class="form-label" for="fb-comments">Citizen Remarks</label>
                    <input id="fb-comments" class="form-control" placeholder="Share closure verification remarks..." />
                  </div>
                </div>
                <button type="submit" class="btn btn-secondary btn-sm">Submit Feedback</button>
              </form>
            `
          }
        </div>
      `
        : "";

    document.getElementById("detail-body").innerHTML = `
      ${escBanner}
      ${dupBlock}

      <div class="kv-section">
        <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:10px;margin-bottom:8px;">
          <h3 style="margin:0;font-size:15.5px;color:var(--text-primary);">${escapeHtml(item.title || "Citizen Grievance Record")}</h3>
          <span class="badge ${urgencyBadgeClass(item.urgency_level)}">${escapeHtml(item.urgency_level)} Priority</span>
        </div>
        <p style="margin:0 0 10px 0;color:var(--text-secondary);white-space:pre-wrap;">${escapeHtml(item.description)}</p>
        ${
          item.language_code !== "en" && conceptGloss
            ? `<div style="background:var(--bg-subtle);border:1px solid var(--border);padding:8px 10px;border-radius:2px;font-size:12.5px;">
                <strong>English Key Terms (${escapeHtml(item.language_name)}):</strong> ${escapeHtml(conceptGloss)}
               </div>`
            : ""
        }
      </div>

      ${renderAttachmentsGallery(item.attachments)}

      <div class="kv-section">
        <h4 class="kv-heading">Department Routing &amp; Appellate Jurisdiction</h4>
        <div class="kv-grid">
          <div class="kv-key">Department</div>
          <div class="kv-val"><strong>${escapeHtml(item.category)}</strong> <span class="tabular" style="color:var(--text-muted);">(${escapeHtml(item.department_code)})</span></div>
          <div class="kv-key">Assigned Office</div>
          <div class="kv-val">${escapeHtml(item.department_office)} &mdash; ${escapeHtml(item.department_desk)}</div>
          <div class="kv-key">Handling Level</div>
          <div class="kv-val"><strong>${escapeHtml(item.appellate_authority || "Designated Officer (Level 0)")}</strong></div>
          <div class="kv-key">Issue Cluster</div>
          <div class="kv-val">${escapeHtml(item.topic_label)}</div>
          <div class="kv-key">Priority Basis</div>
          <div class="kv-val">${(item.urgency_drivers || []).map((d) => `&bull; ${escapeHtml(d)}`).join("<br/>")}</div>
        </div>
      </div>

      <div class="kv-section">
        <h4 class="kv-heading">Identified Location, Assets &amp; Complainant</h4>
        <div style="margin-bottom:8px;">${renderEntitiesTags(item.entities)}</div>
        <div class="kv-grid">
          <div class="kv-key">Complainant</div>
          <div class="kv-val">${escapeHtml(item.citizen_name)} ${item.citizen_contact ? `<span class="badge badge-neutral" style="margin-left:6px;">Contact Verified (Protected)</span>` : ""}</div>
          ${gpsHtml}
          <div class="kv-key">SLA Target</div>
          <div class="kv-val tabular">${escapeHtml(formatSlaText(item))} &bull; Due ${new Date(item.sla_due_at).toLocaleString()}</div>
        </div>
      </div>

      <div class="kv-section">
        <h4 class="kv-heading">Action Taken History (ATR Audit Trail)</h4>
        ${renderAtrHistory(item.history || [])}
      </div>

      ${feedbackBlock}

      <div class="kv-section">
        <h4 class="kv-heading">Officer Triage &amp; Resolution Update</h4>
        <form id="triage-update-form">
          <div class="form-row">
            <div class="form-group">
              <label class="form-label" for="edit-status">Status</label>
              <select id="edit-status" class="form-control">
                ${["Open", "Assigned", "In Progress", "Resolved"]
                  .map((s) => `<option value="${s}" ${s === item.status ? "selected" : ""}>${s}</option>`)
                  .join("")}
              </select>
            </div>
            <div class="form-group">
              <label class="form-label" for="edit-urgency">Priority Override</label>
              <select id="edit-urgency" class="form-control">
                ${["Critical", "High", "Medium", "Low"]
                  .map((u) => `<option value="${u}" ${u === item.urgency_level ? "selected" : ""}>${u}</option>`)
                  .join("")}
              </select>
            </div>
          </div>
          <div class="form-row">
            <div class="form-group">
              <label class="form-label" for="edit-dept">Department Routing</label>
              <select id="edit-dept" class="form-control">${deptOptions}</select>
            </div>
            <div class="form-group">
              <label class="form-label" for="edit-officer">Assigned Field Officer</label>
              <input id="edit-officer" class="form-control" value="${escapeHtml(item.assigned_officer || "")}" placeholder="e.g., K. Venkatesh (AE)" />
            </div>
          </div>
          <div class="form-group">
            <label class="form-label" for="edit-notes">Official Action Taken Report (ATR) Remarks</label>
            <textarea id="edit-notes" class="form-control" style="min-height:68px;" placeholder="Enter field inspection findings, dispatch order, or closure remarks...">${escapeHtml(item.resolution_notes || "")}</textarea>
          </div>
          <div class="btn-row">
            <button type="submit" class="btn btn-primary btn-sm">Save ATR &amp; Notify Citizen</button>
            ${
              item.linked_duplicates_count > 0 && item.status !== "Resolved"
                ? `<button type="button" id="btn-resolve-cluster" class="btn btn-secondary btn-sm">Resolve Primary + ${item.linked_duplicates_count} Linked Duplicate${item.linked_duplicates_count > 1 ? "s" : ""}</button>`
                : ""
            }
            ${
              dupMatches.length && !item.is_duplicate
                ? `<button type="button" id="btn-link-dup" class="btn btn-secondary btn-sm">Link Duplicate (${escapeHtml(dupMatches[0].reference_id)})</button>`
                : ""
            }
            ${
              item.status !== "Resolved" && (item.escalation_level || 0) < 2
                ? `<button type="button" id="btn-escalate-rec" class="btn btn-danger-outline btn-sm">Escalate to Appellate Authority</button>`
                : ""
            }
          </div>
          <div id="triage-save-msg" style="margin-top:8px;font-size:12.5px;color:var(--low-text);"></div>
        </form>
      </div>
    `;

    document.querySelectorAll("#detail-body img[data-full-url]").forEach((img) => {
      img.addEventListener("click", () => openImageModal(img.dataset.fullUrl, img.dataset.fullTitle));
    });

    document.getElementById("triage-update-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      await apiJson(`/api/grievances/${item.id}`, {
        method: "PATCH",
        body: JSON.stringify({
          status: document.getElementById("edit-status").value,
          urgency_level: document.getElementById("edit-urgency").value,
          category: document.getElementById("edit-dept").value,
          assigned_officer: document.getElementById("edit-officer").value.trim(),
          resolution_notes: document.getElementById("edit-notes").value.trim(),
        }),
      });
      await Promise.all([loadQueue(), loadAnalytics(), loadNotifications()]);
      const msgEl = document.getElementById("triage-save-msg");
      if (msgEl) msgEl.textContent = "ATR update saved and citizen update notification sent.";
    });

    const fbForm = document.getElementById("citizen-feedback-form");
    if (fbForm) {
      fbForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        const rating = Number(document.getElementById("fb-rating").value);
        const comments = document.getElementById("fb-comments").value.trim();
        await apiJson(`/api/grievances/${item.id}/feedback`, {
          method: "POST",
          body: JSON.stringify({ rating, satisfied: rating >= 3, comments }),
        });
        await Promise.all([loadQueue(), loadAnalytics(), loadNotifications()]);
      });
    }

    const linkBtn = document.getElementById("btn-link-dup");
    if (linkBtn && dupMatches.length) {
      linkBtn.addEventListener("click", async () => {
        await apiJson(`/api/grievances/${item.id}`, {
          method: "PATCH",
          body: JSON.stringify({ parent_grievance_id: dupMatches[0].id }),
        });
        await Promise.all([loadQueue(), loadAnalytics(), loadNotifications()]);
      });
    }

    const escBtn = document.getElementById("btn-escalate-rec");
    if (escBtn) {
      escBtn.addEventListener("click", async () => {
        await apiJson(`/api/grievances/${item.id}/escalate`, {
          method: "POST",
          body: JSON.stringify({ reason: "Escalated to next Appellate Authority for immediate resolution." }),
        });
        await Promise.all([loadQueue(), loadAnalytics(), loadNotifications()]);
      });
    }

    const clusterBtn = document.getElementById("btn-resolve-cluster");
    if (clusterBtn) {
      clusterBtn.addEventListener("click", async () => {
        await apiJson(`/api/grievances/${item.id}/resolve-cluster`, {
          method: "POST",
          body: JSON.stringify({
            assigned_officer: document.getElementById("edit-officer").value.trim(),
            resolution_notes: document.getElementById("edit-notes").value.trim() || "Resolved and closed across consolidated citizen reports.",
          }),
        });
        await Promise.all([loadQueue(), loadAnalytics(), loadNotifications()]);
      });
    }
  }

  /* ---------------- Image Upload Handling (With CV Quality + EXIF GPS + Category Hint) ---------------- */
  function renderUploadedAttachmentPreviews() {
    const container = document.getElementById("intake-attachments-preview");
    if (!state.uploadedAttachments.length) {
      container.innerHTML = "";
      return;
    }
    container.innerHTML = state.uploadedAttachments
      .map(
        (att, idx) => `
        <div class="attachment-thumb">
          <button type="button" class="attachment-remove" data-rm-idx="${idx}" title="Remove photo">&times;</button>
          <img src="${escapeHtml(att.url)}" alt="${escapeHtml(att.original_name)}" data-full-url="${escapeHtml(att.url)}" data-full-title="${escapeHtml(att.original_name)}" />
          <div class="attachment-meta" title="${escapeHtml(att.original_name)}">${escapeHtml(att.original_name)} (${formatBytes(att.size_bytes)})</div>
          ${att.quality_status ? `<span class="attachment-badge" title="${escapeHtml(att.quality_status)}">${escapeHtml(att.quality_status)}</span>` : ""}
          ${att.suggested_category ? `<span class="attachment-badge" title="Visual category cue">${escapeHtml(att.suggested_category)}</span>` : ""}
        </div>
      `
      )
      .join("");

    container.querySelectorAll(".attachment-remove").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.uploadedAttachments.splice(Number(btn.dataset.rmIdx), 1);
        renderUploadedAttachmentPreviews();
        runIntakePreview();
      });
    });

    container.querySelectorAll("img[data-full-url]").forEach((img) => {
      img.addEventListener("click", () => openImageModal(img.dataset.fullUrl, img.dataset.fullTitle));
    });
  }

  async function handleImageSelection(e) {
    const files = Array.from(e.target.files || []);
    const alertBox = document.getElementById("intake-alert");
    alertBox.innerHTML = "";
    if (!files.length) return;

    if (state.uploadedAttachments.length + files.length > 4) {
      alertBox.innerHTML = '<div class="callout callout-warn">Maximum 4 photographic attachments are allowed per grievance.</div>';
      e.target.value = "";
      return;
    }

    const formData = new FormData();
    files.forEach((f) => formData.append("files", f));

    try {
      const res = await fetch("/api/attachments", { method: "POST", body: formData });
      if (!res.ok) {
        const msg = await res.text();
        throw new Error(msg || "Image upload failed");
      }
      const data = await res.json();
      const added = data.attachments || [];
      state.uploadedAttachments.push(...added);

      // Auto-populate GPS if EXIF GPS metadata found in uploaded photo and device GPS not yet set
      for (const att of added) {
        if (!state.gps && att.exif_gps && att.exif_gps.lat && att.exif_gps.lon) {
          state.gps = { lat: att.exif_gps.lat, lon: att.exif_gps.lon, accuracy: null, source: "exif" };
          renderGpsStatus();
        }
        if (att.duplicate_photo_match) {
          alertBox.innerHTML += `<div class="callout callout-warn"><strong>Duplicate Photo Alert:</strong> '${escapeHtml(att.original_name)}' matches photo already submitted on <strong class="tabular">${escapeHtml(att.duplicate_photo_match.reference_id)}</strong>.</div>`;
        }
        if (att.quality_warnings && att.quality_warnings.length) {
          alertBox.innerHTML += `<div class="callout callout-warn"><strong>Photo Quality Note (${escapeHtml(att.original_name)}):</strong> ${escapeHtml(att.quality_warnings.join(" "))}</div>`;
        }
      }

      renderUploadedAttachmentPreviews();
      runIntakePreview();
    } catch (err) {
      alertBox.innerHTML = `<div class="callout callout-critical">Photo upload error: ${escapeHtml(err.message)}</div>`;
    } finally {
      e.target.value = "";
    }
  }

  /* ---------------- Citizen Intake (Real-Time Classification + Photo Check) ---------------- */
  function renderSampleChips() {
    const container = document.getElementById("sample-chips");
    if (!container || !window.SAMPLE_COMPLAINTS) return;
    container.innerHTML = window.SAMPLE_COMPLAINTS.map(
      (s, idx) => `<button type="button" class="sample-chip" data-idx="${idx}">${escapeHtml(s.label)}</button>`
    ).join("");
    container.querySelectorAll(".sample-chip").forEach((btn) => {
      btn.addEventListener("click", () => {
        const sample = window.SAMPLE_COMPLAINTS[Number(btn.dataset.idx)];
        document.getElementById("inp-name").value = sample.citizen_name;
        document.getElementById("inp-contact").value = sample.citizen_contact;
        document.getElementById("inp-location").value = sample.submitted_location;
        document.getElementById("inp-title").value = sample.title;
        document.getElementById("inp-description").value = sample.description;
        runIntakePreview();
      });
    });
  }

  function renderIntakePreviewHtml(analysis, createdRefId, attachments, createdObj) {
    const lang = analysis.language;
    const cls = analysis.classification;
    const sent = analysis.sentiment_urgency;
    const dups = analysis.duplicates;
    const imgVer = analysis.image_verification;

    const headerBanner = createdRefId
      ? `<div class="callout callout-success">
           <strong>Acknowledgement Receipt Issued:</strong> Reference ID <strong class="tabular">${escapeHtml(createdRefId)}</strong> registered, auto-dispatched to <strong>${escapeHtml(createdObj?.assigned_officer || cls.department_office)}</strong> (${escapeHtml(createdObj?.status || "Assigned")}).
           <div style="margin-top:8px;">
             <button type="button" class="btn btn-secondary btn-sm" id="btn-view-created-docket">Open Docket &amp; Print Receipt</button>
           </div>
         </div>`
      : "";

    const dupBanner =
      dups && dups.matches && dups.matches.length
        ? `<div class="callout ${dups.is_duplicate ? "callout-warn" : ""}">
            <strong>${dups.is_duplicate ? "Existing Similar Complaint Found" : "Related Active Report Found"}:</strong>
            Matches <strong class="tabular">${escapeHtml(dups.matches[0].reference_id)}</strong> (${Math.round(dups.matches[0].similarity * 100)}% match, ${escapeHtml(dups.matches[0].status)}).
            <div style="margin-top:4px;font-size:12px;">${escapeHtml(dups.matches[0].title)}</div>
           </div>`
        : `<div class="callout"><strong>Duplicate Check:</strong> No active duplicate report found in this area. Your submission will open a new primary record.</div>`;

    const imgCheckBanner =
      imgVer && imgVer.photo_count > 0
        ? `<div class="callout ${imgVer.consistency_note.startsWith("Note:") ? "callout-warn" : "callout-success"}">
             <strong>Photo Evidence Verification (${imgVer.photo_count}):</strong> ${escapeHtml(imgVer.consistency_note)}
           </div>`
        : "";

    const gpsLine = state.gps
      ? `<div class="kv-key">GPS Location</div><div class="kv-val tabular">${state.gps.lat.toFixed(5)}, ${state.gps.lon.toFixed(5)}</div>`
      : "";

    return `
      ${headerBanner}
      ${imgCheckBanner}
      ${dupBanner}
      <div class="kv-section">
        <h4 class="kv-heading">Submission Language &amp; Summary</h4>
        <div class="kv-grid">
          <div class="kv-key">Detected Language</div>
          <div class="kv-val"><strong>${escapeHtml(lang.name)}</strong></div>
          <div class="kv-key">English Summary</div>
          <div class="kv-val">${escapeHtml(lang.english_concept_gloss || "Standard English civic description")}</div>
        </div>
      </div>

      <div class="kv-section">
        <h4 class="kv-heading">Concerned Municipal Department</h4>
        <div class="kv-grid">
          <div class="kv-key">Department</div>
          <div class="kv-val"><strong>${escapeHtml(cls.category)}</strong></div>
          <div class="kv-key">Responsible Office</div>
          <div class="kv-val">${escapeHtml(cls.department_office)} &mdash; ${escapeHtml(cls.department_desk)} (Helpline: <span class="tabular">${escapeHtml(cls.helpline)}</span>)</div>
          <div class="kv-key">Issue Group</div>
          <div class="kv-val">${escapeHtml(analysis.topic.topic_label)}</div>
        </div>
      </div>

      <div class="kv-section">
        <h4 class="kv-heading">Priority Tier &amp; SLA Deadline</h4>
        <div class="kv-grid">
          <div class="kv-key">Priority Level</div>
          <div class="kv-val"><span class="badge ${urgencyBadgeClass(sent.urgency_level)}">${escapeHtml(sent.urgency_level)}</span> &nbsp;Target Resolution: <span class="tabular">${sent.sla_hours} hours</span></div>
          <div class="kv-key">Priority Basis</div>
          <div class="kv-val">${sent.urgency_drivers.map((d) => `&bull; ${escapeHtml(d)}`).join("<br/>")}</div>
          ${gpsLine}
        </div>
      </div>

      <div class="kv-section">
        <h4 class="kv-heading">Identified Location, Assets &amp; Duration</h4>
        ${renderEntitiesTags(analysis.entities)}
      </div>

      ${renderAttachmentsGallery(attachments || [])}
    `;
  }

  async function runIntakePreview() {
    const desc = document.getElementById("inp-description").value.trim();
    const title = document.getElementById("inp-title").value.trim();
    const effectiveDesc = desc || title || (state.uploadedAttachments.length ? "Site photo attached for inspection" : "");
    if (effectiveDesc.length < 3) return;

    const analysis = await apiJson("/api/grievances/preview", {
      method: "POST",
      body: JSON.stringify({
        title,
        description: effectiveDesc,
        submitted_location: document.getElementById("inp-location").value.trim(),
        gps_latitude: state.gps ? state.gps.lat : null,
        gps_longitude: state.gps ? state.gps.lon : null,
        attachments: state.uploadedAttachments,
      }),
    });
    document.getElementById("intake-preview-body").innerHTML = renderIntakePreviewHtml(
      analysis,
      null,
      state.uploadedAttachments,
      null
    );
  }

  async function handleIntakeSubmit(e) {
    e.preventDefault();
    const alertBox = document.getElementById("intake-alert");
    alertBox.innerHTML = "";
    try {
      const created = await apiJson("/api/grievances", {
        method: "POST",
        body: JSON.stringify({
          citizen_name: document.getElementById("inp-name").value.trim(),
          citizen_contact: document.getElementById("inp-contact").value.trim(),
          submitted_location: document.getElementById("inp-location").value.trim(),
          title: document.getElementById("inp-title").value.trim(),
          description: document.getElementById("inp-description").value.trim(),
          gps_latitude: state.gps ? state.gps.lat : null,
          gps_longitude: state.gps ? state.gps.lon : null,
          gps_accuracy_m: state.gps ? state.gps.accuracy : null,
          attachments: state.uploadedAttachments,
        }),
      });
      const previewShape = {
        language: created.language_info,
        classification: {
          category: created.category,
          confidence: created.classification_confidence,
          department_office: created.department_office,
          department_desk: created.department_desk,
          helpline: "1902",
        },
        sentiment_urgency: {
          urgency_level: created.urgency_level,
          urgency_score: created.urgency_score,
          sla_hours: created.sla_hours,
          urgency_drivers: created.urgency_drivers,
        },
        topic: { topic_label: created.topic_label },
        entities: created.entities,
        duplicates: {
          is_duplicate: created.is_duplicate,
          matches: created.duplicate_matches,
        },
      };
      document.getElementById("intake-preview-body").innerHTML = renderIntakePreviewHtml(
        previewShape,
        created.reference_id,
        created.attachments,
        created
      );
      const viewBtn = document.getElementById("btn-view-created-docket");
      if (viewBtn) {
        viewBtn.addEventListener("click", async () => {
          state.selectedId = created.id;
          switchTab("queue");
        });
      }
      state.uploadedAttachments = [];
      renderUploadedAttachmentPreviews();
      clearGpsLocation();
      state.selectedId = created.id;
      await Promise.all([loadAnalytics(), loadNotifications()]);
    } catch (err) {
      alertBox.innerHTML = `<div class="callout callout-critical">Submission error: ${escapeHtml(err.message)}</div>`;
    }
  }

  /* ---------------- Quick Reference Tracker ---------------- */
  async function handleQuickTrack(e) {
    e.preventDefault();
    const refInput = document.getElementById("quick-track-input").value.trim();
    if (!refInput) return;
    try {
      const rec = await apiJson(`/api/grievances/track/${encodeURIComponent(refInput)}`);
      state.selectedId = rec.id;
      switchTab("queue");
    } catch (err) {
      toggleHelpdesk(true);
      sendHelpdeskQuery(refInput);
    }
  }

  /* ---------------- Stateful Citizen Helpdesk Chatbot ---------------- */
  function appendHelpdeskMsg(role, text, actions, prefill) {
    const box = document.getElementById("helpdesk-messages");
    const msgEl = document.createElement("div");
    msgEl.className = `chat-msg ${role}`;
    msgEl.textContent = text;

    if (actions && actions.length) {
      const actionWrap = document.createElement("div");
      actionWrap.className = "chat-actions";
      actions.forEach((act) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "btn btn-secondary btn-sm";
        btn.textContent = act.label;
        btn.addEventListener("click", () => {
          if (act.type === "switch_tab") {
            switchTab(act.tab);
          } else if (act.type === "select_record" && act.record_id) {
            state.selectedId = act.record_id;
            switchTab("queue");
          } else if (act.type === "chat_command" && act.command) {
            sendHelpdeskQuery(act.command);
          } else if (act.type === "prefill_intake" && prefill) {
            switchTab("intake");
            document.getElementById("inp-description").value = prefill.description || "";
            if (prefill.submitted_location) {
              document.getElementById("inp-location").value = prefill.submitted_location;
            }
            runIntakePreview();
          }
        });
        actionWrap.appendChild(btn);
      });
      msgEl.appendChild(actionWrap);
    }

    box.appendChild(msgEl);
    box.scrollTop = box.scrollHeight;
  }

  async function sendHelpdeskQuery(queryText) {
    const clean = (queryText || "").trim();
    if (!clean) return;
    appendHelpdeskMsg("user", clean);
    try {
      const res = await apiJson("/api/helpdesk/chat", {
        method: "POST",
        body: JSON.stringify({
          message: clean,
          ui_language: state.uiLang,
          last_reference_id: state.lastChatRefId,
        }),
      });
      if (res.active_reference_id) {
        state.lastChatRefId = res.active_reference_id;
      }
      if (res.intent === "escalated") {
        Promise.all([loadAnalytics(), loadNotifications(), loadQueue()]).catch(() => {});
      }
      appendHelpdeskMsg("bot", res.reply, res.actions || [], res.prefill || null);
    } catch (err) {
      appendHelpdeskMsg("bot", `Helpdesk service error: ${err.message}`);
    }
  }

  function toggleHelpdesk(open) {
    const drawer = document.getElementById("helpdesk-drawer");
    const launcher = document.getElementById("helpdesk-launcher");
    const shouldOpen = open !== undefined ? open : !drawer.classList.contains("open");
    drawer.classList.toggle("open", shouldOpen);
    launcher.setAttribute("aria-expanded", String(shouldOpen));
    if (shouldOpen && document.getElementById("helpdesk-messages").children.length === 0) {
      apiJson("/api/helpdesk/chat", {
        method: "POST",
        body: JSON.stringify({ message: "hello", ui_language: state.uiLang }),
      })
        .then((res) => appendHelpdeskMsg("bot", res.reply, res.actions || [], null))
        .catch(() => {});
    }
  }

  /* ---------------- Sober Official Summary Cards & Analytics ---------------- */
  function renderStatusDonutSvg(statusDist, total) {
    const segments = [
      { label: "Open", count: statusDist.Open || 0, color: "#7aa1c7" },
      { label: "Assigned", count: statusDist.Assigned || 0, color: "#1d3557" },
      { label: "In Progress", count: statusDist["In Progress"] || 0, color: "#457b9d" },
      { label: "Resolved", count: statusDist.Resolved || 0, color: "#2e6f40" },
    ];
    const r = 56;
    const c = 2 * Math.PI * r;
    let offset = 0;

    const circles = segments
      .map((seg) => {
        if (!total || seg.count === 0) return "";
        const len = (seg.count / total) * c;
        const dash = `${len.toFixed(2)} ${(c - len).toFixed(2)}`;
        const segOffset = (-offset).toFixed(2);
        offset += len;
        return `<circle cx="75" cy="75" r="${r}" fill="none" stroke="${seg.color}" stroke-width="20" stroke-dasharray="${dash}" stroke-dashoffset="${segOffset}" />`;
      })
      .join("");

    const svg = `
      <svg width="150" height="150" viewBox="0 0 150 150" aria-label="Status distribution chart">
        <circle cx="75" cy="75" r="${r}" fill="none" stroke="#e9f0f8" stroke-width="20" />
        <g transform="rotate(-90 75 75)">${circles}</g>
        <text x="75" y="72" text-anchor="middle" font-size="22" font-weight="700" fill="#162436">${total}</text>
        <text x="75" y="90" text-anchor="middle" font-size="10.5" font-weight="600" fill="#5a6577">RECORDS</text>
      </svg>
    `;

    const legend = segments
      .map((seg) => {
        const pct = total ? Math.round((seg.count / total) * 100) : 0;
        return `
          <div class="legend-item">
            <span><span class="legend-dot" style="background:${seg.color};"></span>${seg.label}</span>
            <span class="tabular"><strong>${seg.count}</strong> (${pct}%)</span>
          </div>
        `;
      })
      .join("");

    return `<div class="donut-wrap">${svg}<div class="donut-legend">${legend}</div></div>`;
  }

  function drillIntoRegister(filters) {
    document.getElementById("filter-dept").value = filters.category || "All";
    document.getElementById("filter-status").value = filters.status || "All";
    document.getElementById("filter-urgency").value = filters.urgency || "All";
    document.getElementById("filter-dups").checked = Boolean(filters.dups);
    document.getElementById("filter-breached").checked = Boolean(filters.breached);
    switchTab("queue");
  }

  function urgencyHexColor(level, status) {
    if (status === "Resolved") return "#15803d";
    if (level === "Critical") return "#991b1b";
    if (level === "High") return "#b45309";
    if (level === "Medium") return "#1d4ed8";
    return "#334155";
  }

  function filterHeatmapPoints(points) {
    return (points || []).filter((p) => {
      if (state.mapUrgencyFilter === "urgent") return p.urgency_level === "Critical" || p.urgency_level === "High";
      if (state.mapUrgencyFilter === "active") return p.status !== "Resolved";
      if (state.mapUrgencyFilter === "overdue") return Boolean(p.is_sla_breached);
      return true;
    });
  }

  function computeFilteredZones(points) {
    const map = {};
    let maxScore = 1;
    points.forEach((p) => {
      const key = `${p.area}::${p.city}`;
      if (!map[key]) {
        map[key] = {
          key,
          zone_name: p.area || p.location,
          city: p.city || "Municipal Region",
          latSum: 0,
          lngSum: 0,
          total: 0,
          open_active: 0,
          critical_high: 0,
          sla_overdue: 0,
          deptCounts: {},
          reference_ids: [],
        };
      }
      const z = map[key];
      z.latSum += Number(p.lat);
      z.lngSum += Number(p.lng);
      z.total += 1;
      if (p.status !== "Resolved") {
        z.open_active += 1;
        if (p.urgency_level === "Critical" || p.urgency_level === "High") z.critical_high += 1;
      }
      if (p.is_sla_breached) z.sla_overdue += 1;
      z.deptCounts[p.category] = (z.deptCounts[p.category] || 0) + 1;
      z.reference_ids.push(p.reference_id);
    });

    const zones = Object.values(map).map((z) => {
      const topDept = Object.entries(z.deptCounts).sort((a, b) => b[1] - a[1])[0]?.[0] || "";
      const score = z.total + z.critical_high * 0.6 + z.sla_overdue * 0.5;
      if (score > maxScore) maxScore = score;
      return {
        key: z.key,
        zone_name: z.zone_name,
        city: z.city,
        lat: z.latSum / z.total,
        lng: z.lngSum / z.total,
        total: z.total,
        open_active: z.open_active,
        critical_high: z.critical_high,
        sla_overdue: z.sla_overdue,
        top_department: topDept,
        score,
        reference_ids: z.reference_ids,
      };
    });
    zones.forEach((z) => {
      z.heat_intensity = Math.min(1, z.score / Math.max(1, maxScore));
    });
    zones.sort((a, b) => b.score - a.score || b.total - a.total);
    return zones;
  }

  function renderFallbackZoneView(points, zones) {
    const mapDiv = document.getElementById("grievance-map");
    const fbDiv = document.getElementById("grievance-map-fallback");
    if (mapDiv) mapDiv.style.display = "none";
    if (!fbDiv) return;
    fbDiv.style.display = "block";
    fbDiv.innerHTML = `
      <div style="font-size:12.5px;font-weight:700;color:var(--gov-dark);margin-bottom:10px;">
        Regional Complaint Density Overview (${points.length} grievances mapped across ${zones.length} wards)
      </div>
      <div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(190px,1fr));gap:10px;max-height:375px;overflow-y:auto;">
        ${zones
          .map(
            (z) => `
            <div style="background:#ffffff;border:1px solid var(--border);border-left:4px solid ${
              z.critical_high > 0 ? "#991b1b" : "#1d3557"
            };padding:9px 11px;border-radius:2px;">
              <div style="font-weight:700;font-size:13px;color:var(--gov-dark);">${escapeHtml(z.zone_name)}</div>
              <div class="row-meta">${escapeHtml(z.city)}</div>
              <div style="margin-top:6px;font-size:12px;" class="tabular">
                <strong>${z.total}</strong> total &bull; ${z.open_active} active &bull; ${z.critical_high} urgent
              </div>
              <div class="row-meta" style="margin-top:3px;">${escapeHtml(z.top_department)}</div>
            </div>
          `
          )
          .join("")}
      </div>
    `;
  }

  function focusHeatmapOnCoords(lat, lng, zoom) {
    if (!grievanceMap) return;
    grievanceMap.flyTo([lat, lng], zoom || 13, { duration: 0.55 });
  }

  function renderGeospatialHeatmap(geo) {
    const safeGeo = geo || { points: [], focus_clusters: [], density_zones: [], center: { lat: 20.5937, lng: 78.9629, zoom: 5 } };
    const filteredPoints = filterHeatmapPoints(safeGeo.points || []);
    const zones = computeFilteredZones(filteredPoints);
    const gpsVerifiedCount = filteredPoints.filter((p) => p.geo_source === "gps").length;

    const metaEl = document.getElementById("heatmap-summary-meta");
    if (metaEl) {
      metaEl.textContent = `Mapped: ${filteredPoints.length} grievances • Hotspot Wards: ${zones.length} • GPS Verified: ${gpsVerifiedCount}`;
    }

    // Region / City Quick Focus Buttons
    const regionWrap = document.getElementById("heatmap-region-chips");
    if (regionWrap) {
      const cityGroups = {};
      filteredPoints.forEach((p) => {
        const c = p.city || "Municipal Region";
        if (!cityGroups[c]) cityGroups[c] = { name: c, count: 0, latSum: 0, lngSum: 0 };
        cityGroups[c].count += 1;
        cityGroups[c].latSum += Number(p.lat);
        cityGroups[c].lngSum += Number(p.lng);
      });
      const clusters = Object.values(cityGroups)
        .map((c) => ({ name: c.name, count: c.count, lat: c.latSum / c.count, lng: c.lngSum / c.count }))
        .sort((a, b) => b.count - a.count);

      regionWrap.innerHTML = `
        <button type="button" class="heatmap-region-btn ${state.mapRegionFilter === "ALL" ? "active" : ""}" data-region="ALL">
          All Regions (${filteredPoints.length})
        </button>
        ${clusters
          .map(
            (cl) => `
            <button type="button" class="heatmap-region-btn ${state.mapRegionFilter === cl.name ? "active" : ""}"
              data-region="${escapeHtml(cl.name)}" data-lat="${cl.lat}" data-lng="${cl.lng}">
              ${escapeHtml(cl.name)} (${cl.count})
            </button>
          `
          )
          .join("")}
      `;

      regionWrap.querySelectorAll(".heatmap-region-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          state.mapRegionFilter = btn.dataset.region;
          regionWrap.querySelectorAll(".heatmap-region-btn").forEach((b) => b.classList.toggle("active", b === btn));
          if (btn.dataset.region === "ALL") {
            if (grievanceMap && filteredPoints.length) {
              const latLngs = filteredPoints.map((p) => [p.lat, p.lng]);
              grievanceMap.fitBounds(window.L.latLngBounds(latLngs).pad(0.18), { maxZoom: 12 });
            }
          } else {
            focusHeatmapOnCoords(Number(btn.dataset.lat), Number(btn.dataset.lng), 12);
          }
        });
      });
    }

    // Sidebar Ranked Zone Hotspots
    const zoneListEl = document.getElementById("heatmap-zone-list");
    if (zoneListEl) {
      if (!zones.length) {
        zoneListEl.innerHTML = '<div class="empty-state" style="padding:18px;">No mapped grievances match the current map filter.</div>';
      } else {
        zoneListEl.innerHTML = zones
          .map((z) => {
            const pct = Math.max(10, Math.round(z.heat_intensity * 100));
            const barColor = z.critical_high > 0 ? "#c53030" : z.open_active > 0 ? "#d69e2e" : "#2e6f40";
            return `
              <div class="heatmap-zone-card ${state.selectedZoneKey === z.key ? "active" : ""}"
                data-zone-key="${escapeHtml(z.key)}" data-lat="${z.lat}" data-lng="${z.lng}">
                <div class="heatmap-zone-top">
                  <span class="heatmap-zone-name">${escapeHtml(z.zone_name)}</span>
                  <span class="badge ${z.critical_high > 0 ? "badge-critical" : "badge-neutral"} tabular">${z.total} ${z.total === 1 ? "report" : "reports"}</span>
                </div>
                <div class="row-meta">${escapeHtml(z.city)} &bull; ${z.open_active} pending${z.sla_overdue > 0 ? ` &bull; ${z.sla_overdue} SLA overdue` : ""}</div>
                <div class="row-meta" style="margin-top:2px;">Lead Dept: ${escapeHtml(z.top_department)}</div>
                <div class="heatmap-zone-bar-track">
                  <div class="heatmap-zone-bar-fill" style="width:${pct}%;background:${barColor};"></div>
                </div>
              </div>
            `;
          })
          .join("");

        zoneListEl.querySelectorAll(".heatmap-zone-card").forEach((card) => {
          card.addEventListener("click", () => {
            state.selectedZoneKey = card.dataset.zoneKey;
            zoneListEl.querySelectorAll(".heatmap-zone-card").forEach((c) => c.classList.toggle("active", c === card));
            focusHeatmapOnCoords(Number(card.dataset.lat), Number(card.dataset.lng), 14);
          });
        });
      }
    }

    // Leaflet Interactive Heatmap Rendering
    if (typeof window.L === "undefined") {
      renderFallbackZoneView(filteredPoints, zones);
      return;
    }

    const mapEl = document.getElementById("grievance-map");
    if (!mapEl) return;
    mapEl.style.display = "block";
    const fbDiv = document.getElementById("grievance-map-fallback");
    if (fbDiv) fbDiv.style.display = "none";

    if (!grievanceMap) {
      grievanceMap = window.L.map("grievance-map", {
        center: [safeGeo.center?.lat || 20.5937, safeGeo.center?.lng || 78.9629],
        zoom: safeGeo.center?.zoom || 5,
        scrollWheelZoom: true,
      });

      const cartoTiles = window.L.tileLayer("https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png", {
        attribution: "&copy; OpenStreetMap contributors &copy; CARTO",
        subdomains: "abcd",
        maxZoom: 19,
      });
      let tileLoadedOnce = false;
      let tileErrors = 0;
      cartoTiles.on("tileload", () => {
        tileLoadedOnce = true;
      });
      cartoTiles.on("tileerror", () => {
        tileErrors += 1;
        if (!tileLoadedOnce && tileErrors >= 4 && metaEl && !metaEl.textContent.includes("Offline Grid")) {
          metaEl.textContent += " • Map Vector Overlay Mode";
        }
      });
      cartoTiles.addTo(grievanceMap);

      grievanceZoneLayer = window.L.layerGroup().addTo(grievanceMap);
      grievancePinLayer = window.L.layerGroup().addTo(grievanceMap);

      grievanceMap.on("popupopen", (ev) => {
        const node = ev.popup.getElement();
        if (!node) return;
        const btn = node.querySelector("button[data-map-docket]");
        if (btn) {
          btn.addEventListener("click", () => {
            state.selectedId = Number(btn.dataset.mapDocket);
            switchTab("queue");
          });
        }
      });
    }

    if (grievanceHeatLayer) {
      grievanceMap.removeLayer(grievanceHeatLayer);
      grievanceHeatLayer = null;
    }
    grievanceZoneLayer.clearLayers();
    grievancePinLayer.clearLayers();

    const showHeat = state.mapMode === "both" || state.mapMode === "heat";
    const showPins = state.mapMode === "both" || state.mapMode === "pins";

    if (showHeat && filteredPoints.length) {
      // Soft halo circles ensure hotspots stay clearly visible at national & city zoom levels
      zones.forEach((z) => {
        const radiusMeters = 900 + z.total * 420 + z.critical_high * 320;
        const zoneColor = z.critical_high > 0 ? "#dc2626" : z.open_active > 0 ? "#d97706" : "#2563eb";
        window.L.circle([z.lat, z.lng], {
          radius: radiusMeters,
          color: zoneColor,
          weight: 1,
          opacity: 0.35,
          fillColor: zoneColor,
          fillOpacity: 0.16,
          interactive: false,
        }).addTo(grievanceZoneLayer);
      });

      if (typeof window.L.heatLayer === "function") {
        const heatTuples = filteredPoints.map((p) => [p.lat, p.lng, p.weight]);
        grievanceHeatLayer = window.L.heatLayer(heatTuples, {
          radius: 30,
          blur: 22,
          maxZoom: 15,
          minOpacity: 0.4,
          max: 1.0,
          gradient: {
            0.2: "#2b6cb0",
            0.45: "#38a169",
            0.72: "#d69e2e",
            1.0: "#c53030",
          },
        }).addTo(grievanceMap);
      }
    }

    if (showPins && filteredPoints.length) {
      filteredPoints.forEach((p) => {
        const color = urgencyHexColor(p.urgency_level, p.status);
        const marker = window.L.circleMarker([p.lat, p.lng], {
          radius: p.urgency_level === "Critical" ? 8 : 6.5,
          fillColor: color,
          color: "#ffffff",
          weight: 2,
          opacity: 1,
          fillOpacity: 0.94,
        });
        const srcBadge = p.geo_source === "gps" ? "GPS Verified" : "Ward Geocoded";
        marker.bindTooltip(`${p.reference_id} — ${p.area} (${p.urgency_level})`, { direction: "top" });
        marker.bindPopup(`
          <div class="heatmap-popup">
            <div style="display:flex;justify-content:space-between;gap:6px;align-items:center;">
              <strong class="tabular" style="color:var(--gov-navy);">${escapeHtml(p.reference_id)}</strong>
              <span class="badge ${urgencyBadgeClass(p.urgency_level)}">${escapeHtml(p.urgency_level)}</span>
            </div>
            <div class="heatmap-popup-title">${escapeHtml(p.title)}</div>
            <div><strong>Department:</strong> ${escapeHtml(p.category)}</div>
            <div><strong>Location:</strong> ${escapeHtml(p.location)} (${escapeHtml(p.city)})</div>
            <div><strong>Status:</strong> ${escapeHtml(p.status)} &bull; <span class="row-meta">${srcBadge}</span></div>
            <div style="margin-top:8px;">
              <button type="button" class="btn btn-primary btn-sm" data-map-docket="${p.id}">Inspect Official Docket</button>
            </div>
          </div>
        `);
        marker.addTo(grievancePinLayer);
      });
    }

    if (!mapHasInitialBounds && filteredPoints.length) {
      mapHasInitialBounds = true;
      const latLngs = filteredPoints.map((p) => [p.lat, p.lng]);
      grievanceMap.fitBounds(window.L.latLngBounds(latLngs).pad(0.18), { maxZoom: 12 });
    }
    setTimeout(() => grievanceMap && grievanceMap.invalidateSize(), 50);
  }

  async function loadAnalytics() {
    const deptFilter = document.getElementById("stats-filter-dept")?.value || "All";
    const tfFilter = document.getElementById("stats-filter-tf")?.value || "all";
    const params = new URLSearchParams();
    if (deptFilter !== "All") params.set("department", deptFilter);
    if (tfFilter !== "all") params.set("timeframe", tfFilter);

    const data = await apiJson(`/api/analytics?${params.toString()}`);
    state.analytics = data;
    const s = data.summary;

    ["filter-dept", "stats-filter-dept"].forEach((selId) => {
      const sel = document.getElementById(selId);
      if (sel && sel.options.length <= 1) {
        data.department_breakdown.forEach((d) => {
          const opt = document.createElement("option");
          opt.value = d.department;
          opt.textContent = d.department;
          sel.appendChild(opt);
        });
      }
    });

    // Sober Official White Summary Cards with thin top accent borders
    document.getElementById("analytics-kpis").innerHTML = `
      <div class="stat-card" data-drill="all">
        <div class="stat-label">Total Received</div>
        <div class="stat-value tabular">${s.total}</div>
        <div class="stat-meta"><span>${s.regional_language_count} regional lang</span><span>View &rarr;</span></div>
      </div>

      <div class="stat-card resolved" data-drill="resolved">
        <div class="stat-label">Redressed / Closed</div>
        <div class="stat-value tabular">${s.resolved_count}</div>
        <div class="stat-meta"><span>${s.resolution_rate_pct}% rate</span><span>View &rarr;</span></div>
      </div>

      <div class="stat-card pending" data-drill="pending">
        <div class="stat-label">Active / Pending</div>
        <div class="stat-value tabular">${s.open_active}</div>
        <div class="stat-meta"><span>${s.critical_count + s.high_count} urgent</span><span>View &rarr;</span></div>
      </div>

      <div class="stat-card overdue" data-drill="overdue">
        <div class="stat-label">SLA Overdue</div>
        <div class="stat-value tabular">${s.sla_breached_count}</div>
        <div class="stat-meta"><span>${s.escalated_count} escalated</span><span>Inspect &rarr;</span></div>
      </div>

      <div class="stat-card consolidated" data-drill="dups">
        <div class="stat-label">Consolidated Reports</div>
        <div class="stat-value tabular">${s.duplicates_detected}</div>
        <div class="stat-meta"><span>SLA Compliance ${s.sla_compliance_pct}%</span><span>Inspect &rarr;</span></div>
      </div>
    `;

    document.querySelectorAll(".stat-card[data-drill]").forEach((tile) => {
      tile.addEventListener("click", () => {
        const mode = tile.dataset.drill;
        if (mode === "all") drillIntoRegister({});
        else if (mode === "resolved") drillIntoRegister({ status: "Resolved" });
        else if (mode === "pending") drillIntoRegister({ status: "All" });
        else if (mode === "overdue") drillIntoRegister({ breached: true });
        else if (mode === "dups") drillIntoRegister({ dups: true });
      });
    });

    document.getElementById("chart-status-donut").innerHTML = renderStatusDonutSvg(
      data.status_distribution || {},
      s.total
    );

    renderGeospatialHeatmap(data.geospatial);

    const maxDept = Math.max(1, ...data.department_breakdown.map((d) => d.total));
    document.getElementById("chart-departments").innerHTML = data.department_breakdown
      .map((d) => {
        const resPct = Math.round((d.resolved / maxDept) * 100);
        const penPct = Math.round((d.open_active / maxDept) * 100);
        return `
          <div class="bar-row">
            <div class="bar-row-top">
              <span><strong>${escapeHtml(d.department)}</strong></span>
              <span class="tabular">${d.resolved} closed / ${d.open_active} pending</span>
            </div>
            <div class="bar-track">
              <div class="bar-fill resolved" style="width:${resPct}%" title="Resolved: ${d.resolved}"></div>
              <div class="bar-fill pending" style="width:${penPct}%" title="Pending: ${d.open_active}"></div>
            </div>
          </div>
        `;
      })
      .join("");

    document.getElementById("dept-scorecard-table").innerHTML = `
      <table class="data-table">
        <thead>
          <tr>
            <th>Code</th>
            <th>Department</th>
            <th>Received</th>
            <th>Redressed</th>
            <th>Pending</th>
            <th>SLA Overdue</th>
            <th>Redressal %</th>
            <th>Helpline</th>
          </tr>
        </thead>
        <tbody>
          ${data.department_breakdown
            .map(
              (d) => `
              <tr data-scorecard-dept="${escapeHtml(d.department)}">
                <td class="tabular"><strong>${escapeHtml(d.code)}</strong></td>
                <td><strong>${escapeHtml(d.department)}</strong><div class="row-meta">${escapeHtml(d.office)}</div></td>
                <td class="tabular">${d.total}</td>
                <td class="tabular" style="color:var(--low-text);font-weight:700;">${d.resolved}</td>
                <td class="tabular" style="color:var(--high-text);font-weight:700;">${d.open_active}</td>
                <td class="tabular" style="color:${d.sla_overdue > 0 ? "var(--critical-text)" : "var(--text-muted)"};font-weight:700;">${d.sla_overdue}</td>
                <td class="tabular">${d.resolution_rate_pct}%</td>
                <td class="tabular">${escapeHtml(d.helpline)}</td>
              </tr>
            `
            )
            .join("")}
        </tbody>
      </table>
    `;

    document.querySelectorAll("tr[data-scorecard-dept]").forEach((row) => {
      row.addEventListener("click", () => {
        drillIntoRegister({ category: row.dataset.scorecardDept });
      });
    });

    const topicsHtml = (data.topics || [])
      .map(
        (t, idx) => `
        <div class="topic-card">
          <div class="topic-card-head">
            <span class="topic-title">Cluster ${idx + 1}: ${escapeHtml(t.label)}</span>
            <span class="badge badge-neutral tabular">${t.document_count} cases (${t.share_pct}%)</span>
          </div>
          <div class="row-meta" style="margin-bottom:6px;">Lead Department: ${escapeHtml(t.dominant_department || "Multi-department")}</div>
          <div class="tag-list">${(t.keywords || []).map((k) => `<span class="tag">${escapeHtml(k)}</span>`).join("")}</div>
        </div>
      `
      )
      .join("");

    const langHtml = `
      <h4 class="kv-heading" style="margin-top:14px;">Submissions by Citizen Language</h4>
      <div class="tag-list">
        ${data.language_distribution
          .map((l) => `<span class="tag">${escapeHtml(l.language)}: <strong class="tabular">${l.count}</strong></span>`)
          .join("")}
      </div>
    `;
    document.getElementById("topics-list").innerHTML = topicsHtml + langHtml;

    const hotspotsHtml = `
      <h4 class="kv-heading">Top Ward / Locality Hotspots</h4>
      <div class="tag-list" style="margin-bottom:14px;">
        ${(data.hotspots || [])
          .map((h) => `<span class="tag">${escapeHtml(h.location)} (<strong class="tabular">${h.count}</strong>)</span>`)
          .join("")}
      </div>
      <h4 class="kv-heading">Consolidated Duplicate &amp; Related Reports</h4>
      ${
        data.duplicate_links.length
          ? data.duplicate_links
              .map(
                (dl) => `
                <div style="padding:8px 0;border-bottom:1px solid var(--border);font-size:12.5px;">
                  <strong class="tabular">${escapeHtml(dl.reference_id)}</strong> (${escapeHtml(dl.language_name)})
                  &rarr; <span class="badge badge-duplicate">${escapeHtml(dl.match_status)} ${Math.round(dl.best_similarity * 100)}%</span>
                  of <strong class="tabular">${escapeHtml(dl.parent_reference_id || "")}</strong>
                  <div class="row-meta">${escapeHtml(dl.title)}</div>
                </div>
              `
              )
              .join("")
          : '<div class="row-meta">No duplicates currently flagged.</div>'
      }
    `;
    document.getElementById("hotspots-dups").innerHTML = hotspotsHtml;
  }

  /* ---------------- Citizen Charter & Directory ---------------- */
  async function loadCharter() {
    const data = await apiJson("/api/charter");
    state.charter = data;

    document.getElementById("charter-sla-body").innerHTML = `
      <div class="kv-section">
        <h4 class="kv-heading">Service Level Agreement (SLA) &amp; Appellate Escalation</h4>
        ${data.sla_tiers
          .map(
            (tier) => `
            <div class="topic-card">
              <div class="topic-card-head">
                <span class="badge ${urgencyBadgeClass(tier.tier)}">${escapeHtml(tier.tier)} Priority</span>
                <span class="tabular" style="font-weight:700;">${tier.target_hours} Hours SLA</span>
              </div>
              <div style="font-size:13px;color:var(--text-primary);margin-bottom:4px;">${escapeHtml(tier.scope)}</div>
              <div class="row-meta">${escapeHtml(tier.escalation)}</div>
            </div>
          `
          )
          .join("")}
      </div>

      <div class="kv-section">
        <h4 class="kv-heading">Supported Citizen Portal Languages</h4>
        <div class="tag-list">
          ${data.supported_languages.map((l) => `<span class="tag">${escapeHtml(l.name)}</span>`).join("")}
        </div>
      </div>
    `;

    document.getElementById("charter-dept-body").innerHTML = `
      <div class="table-wrap">
        <table class="data-table">
          <thead>
            <tr><th>Code</th><th>Department &amp; Appellate Authority</th><th>SLA Standard</th><th>Helpline</th></tr>
          </thead>
          <tbody>
            ${data.departments
              .map(
                (d) => `
                <tr>
                  <td class="tabular"><strong>${escapeHtml(d.code)}</strong></td>
                  <td>
                    <div style="font-weight:600;">${escapeHtml(d.name)}</div>
                    <div class="row-meta">${escapeHtml(d.office)} &bull; ${escapeHtml(d.desk)}</div>
                    <div class="row-meta">Appellate Officer: ${escapeHtml(d.escalation_officer)}</div>
                  </td>
                  <td style="font-size:12px;">${escapeHtml(d.sla_standard)}</td>
                  <td class="tabular"><strong>${escapeHtml(d.helpline)}</strong></td>
                </tr>
              `
              )
              .join("")}
          </tbody>
        </table>
      </div>
    `;
  }

  /* ---------------- Init ---------------- */
  async function init() {
    document.querySelectorAll(".nav-tab").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });

    document.getElementById("btn-hero-lodge").addEventListener("click", () => switchTab("intake"));
    document.getElementById("btn-go-intake").addEventListener("click", () => switchTab("intake"));
    document.getElementById("btn-open-updates").addEventListener("click", () => switchTab("updates"));
    document.getElementById("ui-lang-select").addEventListener("change", (e) => applyUiLanguage(e.target.value));

    document.getElementById("btn-tts").addEventListener("click", speakPortalSummary);
    document.getElementById("btn-font-dec").addEventListener("click", () => adjustFontSize(-1));
    document.getElementById("btn-font-reset").addEventListener("click", () => adjustFontSize(0));
    document.getElementById("btn-font-inc").addEventListener("click", () => adjustFontSize(1));
    document.getElementById("btn-print-docket").addEventListener("click", () => window.print());

    document.getElementById("quick-track-form").addEventListener("submit", handleQuickTrack);
    document.getElementById("stats-filter-dept").addEventListener("change", loadAnalytics);
    document.getElementById("stats-filter-tf").addEventListener("change", loadAnalytics);

    const mapUrgEl = document.getElementById("heatmap-urgency-filter");
    if (mapUrgEl) {
      mapUrgEl.addEventListener("change", () => {
        state.mapUrgencyFilter = mapUrgEl.value;
        if (state.analytics?.geospatial) renderGeospatialHeatmap(state.analytics.geospatial);
      });
    }
    document.querySelectorAll(".heatmap-mode-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.mapMode = btn.dataset.mapMode || "both";
        document.querySelectorAll(".heatmap-mode-btn").forEach((b) => b.classList.toggle("active", b === btn));
        if (state.analytics?.geospatial) renderGeospatialHeatmap(state.analytics.geospatial);
      });
    });

    document.getElementById("btn-sla-sweep").addEventListener("click", async () => {
      await apiJson("/api/dispatch/sla-sweep", { method: "POST" });
      await Promise.all([loadQueue(), loadAnalytics(), loadNotifications()]);
    });

    document.getElementById("batch-select-all").addEventListener("change", (e) => {
      state.selectedBatchIds.clear();
      if (e.target.checked) {
        state.grievances.forEach((g) => state.selectedBatchIds.add(g.id));
      }
      renderQueueTable();
    });

    document.getElementById("btn-batch-apply").addEventListener("click", async () => {
      const ids = Array.from(state.selectedBatchIds);
      if (!ids.length) return;
      const status = document.getElementById("batch-status-select").value || null;
      const officer = document.getElementById("batch-officer-input").value.trim() || null;
      if (!status && !officer) return;
      await apiJson("/api/grievances/batch", {
        method: "POST",
        body: JSON.stringify({ ids, status, assigned_officer: officer }),
      });
      state.selectedBatchIds.clear();
      document.getElementById("batch-select-all").checked = false;
      document.getElementById("batch-status-select").value = "";
      document.getElementById("batch-officer-input").value = "";
      await Promise.all([loadQueue(), loadAnalytics(), loadNotifications()]);
    });

    document.getElementById("btn-notif-filter").addEventListener("click", loadNotifications);
    document.getElementById("btn-notif-mark-all").addEventListener("click", async () => {
      await apiJson("/api/notifications/read-all", { method: "POST" });
      loadNotifications();
    });

    ["filter-dept", "filter-urgency", "filter-status", "filter-lang", "filter-dups", "filter-breached"].forEach((id) => {
      document.getElementById(id).addEventListener("change", loadQueue);
    });
    let searchTimer = null;
    document.getElementById("filter-search").addEventListener("input", () => {
      clearTimeout(searchTimer);
      searchTimer = setTimeout(loadQueue, 220);
    });

    // Live real-time classification as user types complaint details
    let intakePreviewTimer = null;
    ["inp-title", "inp-description", "inp-location"].forEach((id) => {
      document.getElementById(id).addEventListener("input", () => {
        clearTimeout(intakePreviewTimer);
        intakePreviewTimer = setTimeout(runIntakePreview, 420);
      });
    });

    document.getElementById("btn-capture-gps").addEventListener("click", captureGpsLocation);
    document.getElementById("btn-clear-gps").addEventListener("click", clearGpsLocation);
    document.getElementById("btn-voice-desc").addEventListener("click", () => startSpeechDictation("desc"));
    document.getElementById("btn-voice-chat").addEventListener("click", () => startSpeechDictation("chat"));
    document.getElementById("inp-images").addEventListener("change", handleImageSelection);
    document.getElementById("btn-preview-intake").addEventListener("click", runIntakePreview);
    document.getElementById("intake-form").addEventListener("submit", handleIntakeSubmit);

    // Helpdesk Chatbot Events
    document.getElementById("helpdesk-launcher").addEventListener("click", () => toggleHelpdesk());
    document.getElementById("helpdesk-close").addEventListener("click", () => toggleHelpdesk(false));
    document.querySelectorAll(".helpdesk-quick-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const key = btn.dataset.qKey;
        const langMap = LOCALIZED_QUICK_QUERIES[state.uiLang] || LOCALIZED_QUICK_QUERIES.en;
        sendHelpdeskQuery(langMap[key] || btn.textContent);
      });
    });
    document.getElementById("helpdesk-form").addEventListener("submit", (e) => {
      e.preventDefault();
      const inp = document.getElementById("helpdesk-input");
      const q = inp.value;
      inp.value = "";
      sendHelpdeskQuery(q);
    });

    // Image Lightbox Modal Events
    document.getElementById("image-modal-close").addEventListener("click", closeImageModal);
    document.getElementById("image-modal").addEventListener("click", (e) => {
      if (e.target.id === "image-modal") closeImageModal();
    });

    renderSampleChips();
    await Promise.all([loadAnalytics(), loadCharter(), loadQueue(), loadNotifications()]);
  }

  document.addEventListener("DOMContentLoaded", init);
})();

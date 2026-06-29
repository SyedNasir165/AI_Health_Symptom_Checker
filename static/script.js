/* ============================================================
   HealthAI — Main JavaScript
   Handles: dark mode, voice input, password toggle, UX helpers.
   ============================================================ */

// ── Dark Mode ─────────────────────────────────────────────────
(function () {
  const btn = document.getElementById("themeToggle");
  const saved = localStorage.getItem("theme");
  if (saved === "dark") applyDark();

  function applyDark() {
    document.documentElement.setAttribute("data-theme", "dark");
    if (btn) btn.textContent = "☀";
  }
  function applyLight() {
    document.documentElement.removeAttribute("data-theme");
    if (btn) btn.textContent = "🌙";
  }

  if (btn) {
    btn.addEventListener("click", function () {
      const isDark = document.documentElement.getAttribute("data-theme") === "dark";
      if (isDark) {
        applyLight();
        localStorage.setItem("theme", "light");
      } else {
        applyDark();
        localStorage.setItem("theme", "dark");
      }
    });
  }
})();

// ── Password toggle ───────────────────────────────────────────
function togglePassword(inputId, btn) {
  const input = document.getElementById(inputId);
  if (!input) return;
  if (input.type === "password") {
    input.type = "text";
    btn.textContent = "🙈";
  } else {
    input.type = "password";
    btn.textContent = "👁";
  }
}

// ── Voice symptom input (Web Speech API) ─────────────────────
(function () {
  const voiceBtn   = document.getElementById("voiceBtn");
  const textArea   = document.getElementById("symptomsInput");
  const statusDiv  = document.getElementById("voiceStatus");

  if (!voiceBtn || !textArea) return;

  const SpeechRecognition =
    window.SpeechRecognition || window.webkitSpeechRecognition;

  if (!SpeechRecognition) {
    voiceBtn.title   = "Voice input not supported in this browser (try Chrome)";
    voiceBtn.opacity = "0.4";
    voiceBtn.addEventListener("click", function () {
      alert("Voice input requires Google Chrome or a compatible browser.");
    });
    return;
  }

  const recognition = new SpeechRecognition();
  recognition.lang = "en-US";
  recognition.interimResults = false;
  recognition.maxAlternatives = 1;

  let isListening = false;

  voiceBtn.addEventListener("click", function () {
    if (isListening) {
      recognition.stop();
      return;
    }
    recognition.start();
  });

  recognition.onstart = function () {
    isListening = true;
    voiceBtn.textContent = "🔴";
    voiceBtn.title = "Listening… click to stop";
    if (statusDiv) {
      statusDiv.style.display = "block";
      statusDiv.textContent = "🎙 Listening for symptoms… speak now.";
    }
  };

  recognition.onresult = function (event) {
    const transcript = event.results[0][0].transcript;
    textArea.value = transcript;
    if (statusDiv) statusDiv.textContent = `✓ Heard: "${transcript}"`;
  };

  recognition.onerror = function (event) {
    if (statusDiv) statusDiv.textContent = `⚠ Voice error: ${event.error}. Please type your symptoms.`;
  };

  recognition.onend = function () {
    isListening = false;
    voiceBtn.textContent = "🎤";
    voiceBtn.title = "Click to speak symptoms";
    setTimeout(() => {
      if (statusDiv && statusDiv.style.display !== "none") {
        statusDiv.style.display = "none";
      }
    }, 4000);
  };
})();

// ── Flash message auto-dismiss ────────────────────────────────
(function () {
  const flashes = document.querySelectorAll(".flash");
  flashes.forEach(function (el) {
    setTimeout(function () {
      el.style.transition = "opacity .5s";
      el.style.opacity = "0";
      setTimeout(() => el.remove(), 500);
    }, 4500);
  });
})();

// ── Smooth confidence bar animation on load ───────────────────
(function () {
  const fills = document.querySelectorAll(".conf-fill-lg");
  fills.forEach(function (el) {
    const target = el.style.width;
    el.style.width = "0%";
    requestAnimationFrame(function () {
      requestAnimationFrame(function () {
        el.style.width = target;
      });
    });
  });
})();

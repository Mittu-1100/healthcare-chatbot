// Load saved theme
const savedTheme = localStorage.getItem("theme") || "light";
document.body.className = savedTheme;
document.getElementById("theme-selector").value = savedTheme;

// Handle theme change
document.getElementById("theme-selector").addEventListener("change", function () {
  const theme = this.value;
  document.body.className = theme;
  localStorage.setItem("theme", theme);
});

// Handle chat submit
document.getElementById("chat-form").addEventListener("submit", async function (e) {
  e.preventDefault();
  const input = document.getElementById("query");
  const query = input.value.trim();
  if (!query) return;

  const output = document.getElementById("chat-output");
  output.innerHTML += `<div class="message user"><div class="message-content">${query}</div></div>`;
  input.value = "";
  output.scrollTop = output.scrollHeight;

  // Typing animation
  output.innerHTML += `<div class="message bot" id="typing"><div class="message-content">Typing...</div></div>`;

  try {
    const res = await fetch("/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query })
    });

    const data = await res.json();
    document.getElementById("typing").remove();

    output.innerHTML += `
      <div class="message bot">
        <img src="/static/nurse.png" class="icon" />
        <div class="message-content">${data.answer || "Sorry, I couldn't understand that."}</div>
      </div>`;

    output.scrollTop = output.scrollHeight;
  } catch (err) {
    document.getElementById("typing").remove();
    output.innerHTML += `<div class="message bot"><div class="message-content">⚠️ Error: ${err.message}</div></div>`;
  }
});

// Submit on Enter key
document.getElementById("query").addEventListener("keypress", function (e) {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    document.getElementById("chat-form").dispatchEvent(new Event("submit"));
  }
});

// About Modal
const aboutBtn = document.getElementById("about-toggle");
const aboutModal = document.getElementById("about-modal");
const closeAbout = document.getElementById("close-about");

aboutBtn.addEventListener("click", () => aboutModal.classList.remove("hidden"));
closeAbout.addEventListener("click", () => aboutModal.classList.add("hidden"));
window.addEventListener("click", (e) => {
  if (e.target === aboutModal) aboutModal.classList.add("hidden");
});

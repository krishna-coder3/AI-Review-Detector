// Menu (accessible: aria-expanded, outside click, Escape key)
const menuBtn = document.getElementById("menuBtn"), menu = document.getElementById("menu");
if (menuBtn && menu) {
  const setMenu = open => {
    menu.classList.toggle("open", open);
    menuBtn.setAttribute("aria-expanded", String(open));
  };
  menuBtn.addEventListener("click", e => { e.stopPropagation(); setMenu(!menu.classList.contains("open")); });
  document.addEventListener("click", e => { if (!menu.contains(e.target)) setMenu(false); });
  document.addEventListener("keydown", e => { if (e.key === "Escape") setMenu(false); });
}

// Show / hide password
document.querySelectorAll("[data-toggle]").forEach(btn => {
  btn.addEventListener("click", () => {
    const input = document.getElementById(btn.dataset.toggle);
    const show = input.type === "password";
    input.type = show ? "text" : "password";
    btn.innerHTML = `<i class="fa-regular ${show ? "fa-eye-slash" : "fa-eye"}"></i>`;
  });
});

// Password strength
const pw = document.getElementById("password"), bar = document.getElementById("strengthBar");
if (pw && bar) {
  const text = document.getElementById("strengthText");
  pw.addEventListener("input", () => {
    const v = pw.value;
    let s = 0;
    if (v.length >= 8) s += 30;
    if (v.length >= 12) s += 20;
    if (/[A-Z]/.test(v) && /[a-z]/.test(v)) s += 20;
    if (/\d/.test(v)) s += 15;
    if (/[^A-Za-z0-9]/.test(v)) s += 15;
    bar.style.width = s + "%";
    bar.style.background = s < 40 ? "#f87171" : s < 70 ? "#fbbf24" : "#34d399";
    if (text) text.textContent = s < 40 ? "Weak password" : s < 70 ? "Okay, can be stronger" : "Strong password";
  });
}

// Animated score counter + scroll to result
const num = document.querySelector(".score-number[data-target]");
if (num) {
  const target = +num.dataset.target; let n = 0;
  const t = setInterval(() => { n += Math.max(1, Math.round(target / 40)); if (n >= target) { n = target; clearInterval(t); } num.textContent = n + "%"; }, 20);
  document.getElementById("result").scrollIntoView({ behavior: "smooth", block: "start" });
}

// Auto-dismiss flash messages
document.querySelectorAll(".flash").forEach(f => setTimeout(() => f.classList.add("hide"), 5000));

// Image upload preview
const imgInput = document.getElementById("image"), preview = document.getElementById("preview");
if (imgInput && preview) {
  imgInput.addEventListener("change", () => {
    const f = imgInput.files[0];
    if (!f) return;
    document.getElementById("dropText").textContent = f.name;
    preview.src = URL.createObjectURL(f);
    preview.hidden = false;
  });
}

// The title in the top bar links back to the website.
document.addEventListener("DOMContentLoaded", () => {
  const title = document.querySelector(".menu-title");
  if (!title || title.closest("a")) return;
  const a = document.createElement("a");
  a.href = "/"; a.className = "home-link"; a.title = "ironrook.dev";
  title.replaceWith(a); a.appendChild(title);
});

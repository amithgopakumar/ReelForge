({ page, style, icon }) => {
  // Keep the context menu on editable controls; hide the browser menu everywhere else.
  document.addEventListener("contextmenu", (event) => {
    const target = event.composedPath()[0];
    const textInput = target instanceof HTMLInputElement &&
      ["text", "search", "tel", "url", "email", "password", "number"].includes(target.type);
    if (!textInput && !(target instanceof HTMLTextAreaElement) && !target?.isContentEditable) {
      event.preventDefault();
    }
  }, { capture: true });

  if (location.protocol !== "http:" || location.hostname !== "127.0.0.1") {
    return;
  }

  let cover;
  let status;
  const observer = new MutationObserver(update);
  const timeout = setTimeout(showRetry, 45_000);
  observer.observe(document, { childList: true, subtree: true });
  update();

  function update() {
    if (!document.body) {
      return;
    }
    if (!cover) {
      const template = document.createElement("template");
      template.innerHTML = page;
      const content = template.content.querySelector("main");
      content.querySelector("img").src = icon;
      status = content.querySelector("#status");
      status.textContent = "Loading your workspace…";

      cover = document.createElement("div");
      const shadow = cover.attachShadow({ mode: "open" });
      const stylesheet = document.createElement("style");
      stylesheet.textContent = style;
      shadow.append(stylesheet, content);
      document.body.append(cover);
    }
    if (document.querySelector('#reelforge-desktop-ready, [data-testid="stException"]')) {
      observer.disconnect();
      // Give the interface underneath a chance to paint before removing the overlay.
      requestAnimationFrame(() => requestAnimationFrame(finish));
    }
  }

  function showRetry() {
    if (!status) {
      return;
    }
    status.textContent = "Loading is taking longer than expected. You can wait or reload.";
    const retry = document.createElement("button");
    retry.type = "button";
    retry.textContent = "Reload";
    retry.addEventListener("click", () => location.reload());
    status.parentElement.after(retry);
  }

  function finish() {
    clearTimeout(timeout);
    observer.disconnect();
    cover?.remove();
  }
}

document.addEventListener("DOMContentLoaded", function () {
    const form = document.getElementById("predict-form");
    const btn = document.getElementById("predict-btn");

    if (!form) return;

    form.addEventListener("submit", function () {
        // Simple UX touch: disable button and show a loading state
        // while the prediction request is processing.
        btn.disabled = true;
        btn.textContent = "Predicting...";
    });

    // If a result exists on page load, scroll to it smoothly
    const result = document.querySelector(".result");
    if (result) {
        result.scrollIntoView({ behavior: "smooth", block: "center" });
    }
});
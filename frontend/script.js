document.addEventListener('DOMContentLoaded', () => {
  const input = document.getElementById('imageInput');
  const btn = document.getElementById('predictBtn');
  const result = document.getElementById('result');
  const BACKEND = 'http://127.0.0.1:5000';

  btn.addEventListener('click', async () => {
    if (!input.files || input.files.length === 0) {
      result.textContent = 'Please choose an image first.';
      return;
    }

    const fd = new FormData();
    fd.append('file', input.files[0]); // FIX: use "file" instead of "image"
    result.textContent = 'Predicting...';

    try {
      const res = await fetch(`${BACKEND}/predict`, {
        method: 'POST',
        body: fd
      });

      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.error || `HTTP ${res.status}`);
      }

      const data = await res.json();

      // if backend returns { result: "BreedName" }
      if (data.result) {
        result.innerHTML = `Predicted Breed: ${data.result}`;
        return;
      }

      // if backend returns { predictions: [...] }
      if (data.predictions) {
        const lines = data.predictions.map(
          (p, i) => `${i + 1}. ${p.breed} — ${(p.probability * 100).toFixed(2)}%`
        );
        result.innerHTML = lines.join('<br/>');
        return;
      }

      result.textContent = 'Unexpected response from server.';

    } catch (e) {
      result.textContent = `Error: ${e.message}`;
      console.error(e);
    }
  });
});

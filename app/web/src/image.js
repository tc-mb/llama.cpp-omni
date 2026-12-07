// Pictures: what the model is shown, and what the history keeps.
//
// The model gets the picture scaled down to the setting (448 px by default), which
// is what the vision encoder actually consumes. The history keeps a much smaller
// thumbnail so a drawer full of conversations still fits in localStorage.

export async function prepareImage(file, maxSide) {
  const bitmap = await createImageBitmap(file);

  const scale = maxSide ? Math.min(1, maxSide / Math.max(bitmap.width, bitmap.height)) : 1;
  const width = Math.max(1, Math.round(bitmap.width * scale));
  const height = Math.max(1, Math.round(bitmap.height * scale));

  // Keep the original bytes when no resize was needed and the format is one the
  // encoder accepts; re-encoding a JPEG that is already small only loses detail.
  let blob = file;
  if (scale < 1 || !['image/png', 'image/jpeg'].includes(file.type)) {
    const canvas = new OffscreenCanvas(width, height);
    canvas.getContext('2d').drawImage(bitmap, 0, 0, width, height);
    blob = await canvas.convertToBlob({ type: 'image/jpeg', quality: 0.9 });
  }

  const thumb = await thumbnail(bitmap, 224);
  const data = await blob.arrayBuffer();
  bitmap.close();

  return { blob, data, thumb, type: blob.type, url: URL.createObjectURL(blob) };
}

async function thumbnail(bitmap, maxSide) {
  const scale = Math.min(1, maxSide / Math.max(bitmap.width, bitmap.height));
  const canvas = new OffscreenCanvas(
    Math.max(1, Math.round(bitmap.width * scale)),
    Math.max(1, Math.round(bitmap.height * scale))
  );
  canvas.getContext('2d').drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  const blob = await canvas.convertToBlob({ type: 'image/jpeg', quality: 0.72 });
  return await new Promise(resolve => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => resolve('');
    reader.readAsDataURL(blob);
  });
}

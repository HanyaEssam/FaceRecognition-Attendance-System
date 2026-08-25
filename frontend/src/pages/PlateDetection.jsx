import { useEffect, useState } from "react";
import { ImageUp, LoaderCircle, ScanLine } from "lucide-react";
import { detectLicensePlates, getPlateDetectorStatus } from "../api";

function errorMessage(error) {
  return error?.response?.data?.detail || error?.message || "Plate detection failed.";
}

function PlateDetection() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState("");
  const [result, setResult] = useState(null);
  const [status, setStatus] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    getPlateDetectorStatus().then(setStatus).catch(() => setStatus(null));
  }, []);

  function chooseFile(event) {
    const selected = event.target.files?.[0] || null;
    if (preview) URL.revokeObjectURL(preview);
    setFile(selected);
    setPreview(selected ? URL.createObjectURL(selected) : "");
    setResult(null);
    setError("");
  }

  async function submit(event) {
    event.preventDefault();
    if (!file) return;
    setLoading(true);
    setError("");
    try {
      setResult(await detectLicensePlates(file));
      // A successful inference proves that the backend found and loaded YOLO,
      // even if an earlier status response was cached by the browser or host.
      setStatus((current) => ({
        ...current,
        model_found: true,
        detector_loaded: true,
      }));
    } catch (requestError) {
      setError(errorMessage(requestError));
    } finally {
      setLoading(false);
    }
  }

  const displayedImage = result?.annotated_image
    ? `data:image/jpeg;base64,${result.annotated_image}`
    : preview;
  const detectorReady = status?.detector_loaded ?? status?.model_found;

  return (
    <section className="plate-page">
      <div className="plate-heading">
        <div>
          <p className="app-eyebrow">Vehicle access</p>
          <h2>License plate detection</h2>
          <p>Upload a gate-camera image to detect plates and read Arabic characters.</p>
        </div>
        {status && (
          <span className={detectorReady ? "model-status ready" : "model-status missing"}>
            {detectorReady ? "YOLO model ready" : "YOLO model missing"}
          </span>
        )}
      </div>

      <div className="plate-grid">
        <form className="plate-card plate-upload" onSubmit={submit}>
          <ImageUp size={34} />
          <h3>Choose a vehicle image</h3>
          <p>JPEG or PNG. Clear, front-facing plates produce the best OCR results.</p>
          <label className="plate-file-button">
            Browse image
            <input type="file" accept="image/jpeg,image/png" onChange={chooseFile} />
          </label>
          {file && <span className="plate-filename">{file.name}</span>}
          <button className="plate-detect-button" type="submit" disabled={!file || loading}>
            {loading ? <LoaderCircle className="spin" size={18} /> : <ScanLine size={18} />}
            {loading ? "Detecting…" : "Detect plates"}
          </button>
          {error && <p className="plate-error">{error}</p>}
        </form>

        <div className="plate-card plate-preview">
          {displayedImage ? (
            <img src={displayedImage} alt="Vehicle plate detection result" />
          ) : (
            <div className="plate-empty"><ScanLine size={42} /><span>Image preview</span></div>
          )}
        </div>
      </div>

      {result && (
        <div className="plate-card plate-results">
          <h3>Detected plates ({result.plates.length})</h3>
          {result.plates.length === 0 ? <p>No license plates were detected.</p> : (
            <div className="plate-result-list">
              {result.plates.map((plate, index) => (
                <article key={`${plate.bbox.join("-")}-${index}`}>
                  <strong>Plate {index + 1}</strong>
                  <span className="plate-text" dir="rtl">{plate.text || "Text not recognized"}</span>
                  <span>Detection: {Math.round(plate.det_confidence * 100)}%</span>
                  <span>OCR: {Math.round(plate.ocr_confidence * 100)}%</span>
                  <code>[{plate.bbox.join(", ")}]</code>
                </article>
              ))}
            </div>
          )}
        </div>
      )}
    </section>
  );
}

export default PlateDetection;

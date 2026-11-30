import { useRef, useState } from "react";
import { useOutletContext } from "react-router-dom";
import WebcamCapture from "../components/WebcamCapture";
import { checkIn } from "../api";
import { describeScanResult } from "../utils/scanResults";

function CheckInOut() {
  // The camera bar in Layout picks the gate, and with it check in vs out.
  const { selectedCamera } = useOutletContext();
  const camRef = useRef(null);
  const fileInputRef = useRef(null);
  const [response, setResponse] = useState(null);
  const [busy, setBusy] = useState(false);

  const action = selectedCamera.direction === "out" ? "check_out" : "check_in";

  const submitImage = async (image) => {
    setBusy(true);
    setResponse(null);
    try {
      const data = await checkIn({ image, action, camera: selectedCamera.name });
      setResponse(data);
    } catch (err) {
      setResponse({ faces_detected: 0, results: [
        { result: "error", message: err.response?.data?.detail || err.message }
      ]});
    } finally {
      setBusy(false);
    }
  };

  const handleCapture = () => {
    const image = camRef.current?.capture();
    if (!image) return;
    submitImage(image);
  };

  const handleFileButtonClick = () => {
    fileInputRef.current?.click();
  };

  const handleFileChange = (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => submitImage(reader.result);
    reader.onerror = () => {
      setResponse({ faces_detected: 0, results: [
        { result: "error", message: "Could not read the selected image file." }
      ]});
    };
    reader.readAsDataURL(file);
    e.target.value = ""; // allow re-selecting the same file later
  };

  return (
    <div className="checkin-layout">
      <div>
        <WebcamCapture ref={camRef} />
        <p className="hint">
          Camera: <strong>{selectedCamera.name}</strong> · Action:{" "}
          <strong>{action === "check_in" ? "Check In" : "Check Out"}</strong>{" "}
          (change it in the camera bar above)
        </p>
        <div className="action-row">
          <button className="btn-primary" onClick={handleCapture} disabled={busy}>
            {busy ? "Processing…" : "Capture & Submit"}
          </button>
          <button className="btn-secondary" onClick={handleFileButtonClick} disabled={busy}>
            Upload Image
          </button>
          <input
            ref={fileInputRef}
            type="file"
            accept="image/*"
            style={{ display: "none" }}
            onChange={handleFileChange}
          />
        </div>
        <p className="hint">
          A single photo can include more than one person — everyone detected in frame
          is checked in or out individually.
        </p>
      </div>

      <div>
        {response && (
          <>
            {response.faces_detected > 1 && (
              <p className="hint">{response.faces_detected} people detected in this photo.</p>
            )}
            {response.results.map((result, i) => {
              const { text, tone } = describeScanResult(result);
              return (
                <div key={i} className={`alert ${tone}`}>
                  {response.faces_detected > 1 && <strong>Person {i + 1}: </strong>}
                  {text}
                </div>
              );
            })}
          </>
        )}
      </div>
    </div>
  );
}

export default CheckInOut;

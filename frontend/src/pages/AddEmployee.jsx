import { useRef, useState } from "react";
import WebcamCapture from "../components/WebcamCapture";
import { createEmployee } from "../api";
import { Camera, ImageUp, Info, RotateCcw, Save } from "lucide-react";

const NUM_CAPTURES_NEEDED = 3;
const CAMERA_MODE = "camera";
const UPLOAD_MODE = "upload";
const ALLOWED_UPLOAD_TYPES = new Set(["image/jpeg", "image/png"]);

const DEPARTMENTS = [
  "Ai and Software",
  "Human Resources",
  "Finance",
  "Sales",
  "Marketing",
  "Operations",
  "IT Support",
  "Customer Service",
];

function AddEmployee() {
  const camRef = useRef(null);
  const [form, setForm] = useState({
    name: "", department: "", shift_start: "09:00", shift_end: "17:00",
    national_id: "", job_title: "", gender: "", marital_status: "", birth_date: "", address: "",
  });
  const [enrollmentMode, setEnrollmentMode] = useState(CAMERA_MODE);
  const [captures, setCaptures] = useState([]);
  const [uploadedFileName, setUploadedFileName] = useState("");
  const [message, setMessage] = useState(null);
  const [busy, setBusy] = useState(false);

  const set = (key) => (e) => setForm({ ...form, [key]: e.target.value });

  const captureOne = () => {
    const image = camRef.current?.capture();
    if (!image) return;
    if (captures.length < NUM_CAPTURES_NEEDED) {
      setCaptures([...captures, image]);
      setMessage(`Captured photo ${captures.length + 1} of ${NUM_CAPTURES_NEEDED}.`);
    }
  };

  const resetImages = () => {
    setCaptures([]);
    setUploadedFileName("");
    setMessage(null);
  };

  const chooseEnrollmentMode = (mode) => {
    if (mode === enrollmentMode) return;
    setEnrollmentMode(mode);
    resetImages();
  };

  const uploadPhoto = (event) => {
    const file = event.target.files?.[0];
    event.target.value = "";

    if (!file) return;

    if (!ALLOWED_UPLOAD_TYPES.has(file.type)) {
      setMessage("Please upload a JPEG or PNG employee photo.");
      return;
    }

    const reader = new FileReader();

    reader.onload = () => {
      setCaptures([reader.result]);
      setUploadedFileName(file.name);
      setMessage("Employee photo uploaded successfully.");
    };

    reader.onerror = () => {
      setMessage("Could not read the selected employee photo.");
    };

    reader.readAsDataURL(file);
  };

  const save = async () => {
    if (!form.name.trim()) { setMessage("Please enter a name before saving."); return; }
    if (!form.department) { setMessage("Please select a department before saving."); return; }
    setBusy(true);
    try {
      const payload = { ...form, images: captures };
      const data = await createEmployee(payload);
      setMessage(`'${form.name}' enrolled successfully (${data.captures_used} usable captures).`);
      setCaptures([]);
      setUploadedFileName("");
      setForm({ name: "", department: "", shift_start: "09:00",shift_end: "17:00", national_id: "", job_title: "",
                gender: "", marital_status: "", birth_date: "", address: "" });
    } catch (err) {
      setMessage(err.response?.data?.detail || err.message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div>
      <p className="hint">
        <Info size={15} />
        Fill in their details, then enroll their face using three camera photos
        or one uploaded photo. No training is involved.
      </p>

      <div className="profile-grid">
        <label>Full name <input value={form.name} onChange={set("name")} /></label>
        <label>Department
          <select value={form.department} onChange={set("department")}>
            <option value="">— Select department —</option>
            {DEPARTMENTS.map((dept) => (
              <option key={dept} value={dept}>{dept}</option>
            ))}
          </select>
        </label>
        <label>Shift start (HH:MM) <input value={form.shift_start} onChange={set("shift_start")} /></label>
        <label>Shift end (HH:MM) <input value={form.shift_end} onChange={set("shift_end")} /></label>
      </div>

      <details>
        <summary>Additional profile details (optional — may later sync from HR system)</summary>
        <div className="profile-grid">
          <label>National ID <input value={form.national_id} onChange={set("national_id")} /></label>
          <label>Job Title <input value={form.job_title} onChange={set("job_title")} /></label>
          <label>Gender
            <select value={form.gender} onChange={set("gender")}>
              <option value="">—</option><option value="Male">Male</option><option value="Female">Female</option>
            </select>
          </label>
          <label>Marital Status <input value={form.marital_status} onChange={set("marital_status")} /></label>
          <label>Birth Date <input value={form.birth_date} onChange={set("birth_date")} placeholder="YYYY-MM-DD" /></label>
          <label>Address <input value={form.address} onChange={set("address")} /></label>
        </div>
      </details>

      <div className="enrollment-methods" aria-label="Employee photo method">
        <button
          className={`enrollment-method-option ${enrollmentMode === CAMERA_MODE ? "active" : ""}`}
          type="button"
          aria-pressed={enrollmentMode === CAMERA_MODE}
          disabled={busy}
          onClick={() => chooseEnrollmentMode(CAMERA_MODE)}
        >
          <Camera size={20} />
          <span><strong>Use camera</strong><small>Capture 3 photos</small></span>
        </button>
        <button
          className={`enrollment-method-option ${enrollmentMode === UPLOAD_MODE ? "active" : ""}`}
          type="button"
          aria-pressed={enrollmentMode === UPLOAD_MODE}
          disabled={busy}
          onClick={() => chooseEnrollmentMode(UPLOAD_MODE)}
        >
          <ImageUp size={20} />
          <span><strong>Upload photo</strong><small>Choose 1 JPEG or PNG</small></span>
        </button>
      </div>

      {enrollmentMode === CAMERA_MODE ? (
        <div className="employee-enrollment-panel">
          <p>Captures so far: <strong>{captures.length} / {NUM_CAPTURES_NEEDED}</strong></p>
          <WebcamCapture ref={camRef} />
          <div className="action-row">
            <button
              className="btn-primary"
              type="button"
              onClick={captureOne}
              disabled={busy || captures.length >= NUM_CAPTURES_NEEDED}
            >
              <Camera size={16} /> Capture photo
            </button>
            <button className="btn-secondary" type="button" onClick={resetImages} disabled={busy}>
              <RotateCcw size={16} /> Reset captures
            </button>
          </div>
        </div>
      ) : (
        <div className="employee-enrollment-panel employee-upload-panel">
          <label className="employee-photo-picker">
            <ImageUp size={30} />
            <span>
              <strong>{uploadedFileName || "Choose an employee photo"}</strong>
              <small>Use a clear, front-facing JPEG or PNG with one person.</small>
            </span>
            <input
              type="file"
              accept="image/jpeg,image/png"
              onChange={uploadPhoto}
              disabled={busy}
            />
          </label>
          {captures[0] && (
            <img
              className="employee-upload-preview"
              src={captures[0]}
              alt="Uploaded employee enrollment"
            />
          )}
          {captures.length > 0 && (
            <button className="btn-secondary" type="button" onClick={resetImages} disabled={busy}>
              <RotateCcw size={16} /> Remove photo
            </button>
          )}
        </div>
      )}

      {captures.length >= (enrollmentMode === CAMERA_MODE ? NUM_CAPTURES_NEEDED : 1) && (
        <button className="btn-primary" onClick={save} disabled={busy}>
          <Save size={16} /> {busy ? "Saving…" : "Save employee"}
        </button>
      )}

      {message && <div className="alert alert-info" style={{ marginTop: 12 }}>{message}</div>}
    </div>
  );
}

export default AddEmployee;

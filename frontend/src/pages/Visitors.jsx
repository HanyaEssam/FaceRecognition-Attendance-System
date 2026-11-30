import { useEffect, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Download,
  Eye,
  EyeOff,
  RotateCcw,
  ScanLine,
  Search,
  X,
} from "lucide-react";
import {
  exportVisitorsCsvUrl,
  exportVisitorsXlsxUrl,
  getVisitor,
  getVisitorNationalIdPhotoUrl,
  getVisitors,
  getVisitorPhotoUrl,
  scanVisitorNationalId,
  updateVisitorIdentity,
} from "../api";
import { formatDurationMinutes, formatDurationSeconds } from "../utils/duration";
import { localDateString } from "../utils/dates";

const EMPTY_IDENTITY = {
  full_name: "",
  national_id: "",
  address: "",
};

const normalizeNationalId = (value) => {
  const arabicDigits = "٠١٢٣٤٥٦٧٨٩";
  const persianDigits = "۰۱۲۳۴۵۶۷۸۹";

  return value.replace(/[٠-٩۰-۹]/g, (digit) => {
    const arabicIndex = arabicDigits.indexOf(digit);
    return String(arabicIndex >= 0 ? arabicIndex : persianDigits.indexOf(digit));
  });
};

const isValidEgyptianNationalId = (value) => {
  const nationalId = normalizeNationalId(value.trim());

  if (!/^[23]\d{13}$/.test(nationalId)) return false;

  const century = nationalId[0] === "2" ? 1900 : 2000;
  const year = century + Number(nationalId.slice(1, 3));
  const month = Number(nationalId.slice(3, 5));
  const day = Number(nationalId.slice(5, 7));
  const parsed = new Date(Date.UTC(year, month - 1, day));

  return (
    parsed.getUTCFullYear() === year &&
    parsed.getUTCMonth() === month - 1 &&
    parsed.getUTCDate() === day
  );
};

const confidencePercent = (value) =>
  `${Math.round((Number(value) || 0) * 100)}%`;

function Visitors() {
  const [data, setData] = useState(null);
  const [loadingPhotoId, setLoadingPhotoId] = useState(null);
  const [loadingIdPhotoId, setLoadingIdPhotoId] = useState(null);
  const [loadingIdentityId, setLoadingIdentityId] = useState(null);
  const [revealedNationalIds, setRevealedNationalIds] = useState({});
  const [selectedVisitor, setSelectedVisitor] = useState(null);
  const [scanResult, setScanResult] = useState(null);
  const [identity, setIdentity] = useState(EMPTY_IDENTITY);
  const [scanning, setScanning] = useState(false);
  const [savingIdentity, setSavingIdentity] = useState(false);
  const [modalError, setModalError] = useState("");
  const [successMessage, setSuccessMessage] = useState("");
  // Computed on mount (local date), not once at module load: a tab left
  // open overnight must not keep yesterday's date.
  const [startDate, setStartDate] = useState(localDateString);
  const [endDate, setEndDate] = useState(localDateString);
  const [loadError, setLoadError] = useState("");

  const fetchVisitors = (params = {}) => {
    setLoadError("");
    return getVisitors(params)
      .then(setData)
      .catch((error) => {
        setLoadError(
          error.response?.data?.detail || error.message || "Could not load visitors."
        );
      });
  };

  const load = () =>
    fetchVisitors({
      start_date: startDate || undefined,
      end_date: endDate || undefined,
    });

  const clearFilters = () => {
    setStartDate("");
    setEndDate("");
    fetchVisitors();
  };

  useEffect(() => {
    const today = localDateString();
    fetchVisitors({ start_date: today, end_date: today });
    // eslint-disable-next-line react-hooks/exhaustive-deps -- initial load only
  }, []);

  const handleViewPhoto = async (visitorId) => {
    setLoadingPhotoId(visitorId);
    try {
      const { url } = await getVisitorPhotoUrl(visitorId);
      window.open(url, "_blank", "noopener,noreferrer");
    } catch (error) {
      alert(error.response?.data?.detail || "Could not load photo.");
    } finally {
      setLoadingPhotoId(null);
    }
  };

  const handleViewId = async (visitorId) => {
    setLoadingIdPhotoId(visitorId);
    try {
      const { url } = await getVisitorNationalIdPhotoUrl(visitorId);
      window.open(url, "_blank", "noopener,noreferrer");
    } catch (error) {
      alert(error.response?.data?.detail || "Could not load the National ID image.");
    } finally {
      setLoadingIdPhotoId(null);
    }
  };

  const toggleNationalId = async (visitorId) => {
    if (revealedNationalIds[visitorId]) {
      setRevealedNationalIds((current) => {
        const next = { ...current };
        delete next[visitorId];
        return next;
      });
      return;
    }

    setLoadingIdentityId(visitorId);
    try {
      const visitor = await getVisitor(visitorId);
      if (!visitor.national_id) {
        alert("No National ID is stored for this visitor.");
        return;
      }
      setRevealedNationalIds((current) => ({
        ...current,
        [visitorId]: visitor.national_id,
      }));
    } catch (error) {
      alert(error.response?.data?.detail || "Could not load the National ID.");
    } finally {
      setLoadingIdentityId(null);
    }
  };

  const openIdentityScan = (visitor) => {
    setSelectedVisitor(visitor);
    setScanResult(null);
    setIdentity(EMPTY_IDENTITY);
    setModalError("");
  };

  const closeIdentityScan = () => {
    if (scanning || savingIdentity) return;
    setSelectedVisitor(null);
    setScanResult(null);
    setIdentity(EMPTY_IDENTITY);
    setModalError("");
  };

  const handleIdImage = async (event) => {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file) return;

    setScanning(true);
    setModalError("");
    setScanResult(null);

    const formData = new FormData();
    formData.append("file", file);
    formData.append("visitor_id", String(selectedVisitor.id));

    try {
      const response = await scanVisitorNationalId(formData);
      const result = response.data;
      setScanResult(result);
      setIdentity({
        full_name: result.name || "",
        national_id: result.national_id || "",
        address: result.address || "",
      });
      setSelectedVisitor((current) => ({
        ...current,
        national_id_photo_path: response.national_id_photo_path,
      }));
      setData((current) => ({
        ...current,
        records: current.records.map((visitor) =>
          visitor.id === selectedVisitor.id
            ? {
                ...visitor,
                national_id_photo_path: response.national_id_photo_path,
              }
            : visitor
        ),
      }));
    } catch (error) {
      setModalError(
        error.response?.data?.detail ||
          "Could not scan this National ID image. Please try another image."
      );
    } finally {
      setScanning(false);
    }
  };

  const handleIdentityChange = (event) => {
    const { name, value } = event.target;
    setIdentity((current) => ({ ...current, [name]: value }));
  };

  const confirmIdentity = async () => {
    const normalizedId = normalizeNationalId(identity.national_id.trim());

    if (!identity.full_name.trim()) {
      setModalError("Visitor name is required.");
      return;
    }

    if (!isValidEgyptianNationalId(normalizedId)) {
      setModalError("Invalid Egyptian National ID.");
      return;
    }

    setSavingIdentity(true);
    setModalError("");

    try {
      await updateVisitorIdentity(selectedVisitor.id, {
        full_name: identity.full_name.trim(),
        national_id: normalizedId,
        address: identity.address.trim() || null,
      });
      await load();
      setSelectedVisitor(null);
      setScanResult(null);
      setSuccessMessage("Visitor identity verified successfully.");
    } catch (error) {
      setModalError(
        error.response?.data?.detail || "Could not save the visitor identity."
      );
    } finally {
      setSavingIdentity(false);
    }
  };

  const editedNationalIdValid = isValidEgyptianNationalId(
    identity.national_id
  );

  if (!data) {
    return loadError ? (
      <div className="alert alert-danger">
        <AlertTriangle size={16} /> Could not load visitors: {loadError}{" "}
        <button className="btn-secondary" type="button" onClick={load}>
          Retry
        </button>
      </div>
    ) : (
      <p>Loading…</p>
    );
  }

  return (
    <div>
      {successMessage && (
        <div className="alert alert-success visitor-success" role="status">
          <CheckCircle2 size={18} />
          <span>{successMessage}</span>
          <button
            className="icon-button"
            type="button"
            aria-label="Dismiss notification"
            onClick={() => setSuccessMessage("")}
          >
            <X size={17} />
          </button>
        </div>
      )}

      <div className="visitor-toolbar">
        <div className="filter-row">
          <label>
            Start
            <input
              type="date"
              value={startDate}
              onChange={(event) => setStartDate(event.target.value)}
            />
          </label>
          <label>
            End
            <input
              type="date"
              value={endDate}
              onChange={(event) => setEndDate(event.target.value)}
            />
          </label>
          <button className="btn-primary" onClick={load}>
            <Search size={16} /> Search
          </button>
          <button className="btn-secondary" onClick={clearFilters}>
            <RotateCcw size={16} /> Clear filters
          </button>
        </div>

        <div className="action-row visitor-export-actions">
          <a
            className="btn-secondary"
            href={exportVisitorsCsvUrl({
              start_date: startDate,
              end_date: endDate,
            })}
          >
            <Download size={16} /> Download CSV
          </a>
          <a
            className="btn-secondary"
            href={exportVisitorsXlsxUrl({
              start_date: startDate,
              end_date: endDate,
            })}
          >
            <Download size={16} /> Download XLSX
          </a>
        </div>
      </div>

      {loadError && (
        <div className="alert alert-danger" role="alert">
          <AlertTriangle size={16} /> Could not load visitors: {loadError}
        </div>
      )}

      <div className="stat-grid">
        <div className="stat-card tone-info">
          <div className="stat-label">VISITORS TODAY</div>
          <div className="stat-value">{data.count_today}</div>
        </div>
        <div className="stat-card tone-accent">
          <div className="stat-label">TOTAL VISITORS (ALL-TIME)</div>
          <div className="stat-value">{data.total_all_time}</div>
        </div>
      </div>

      <div className="table-scroll visitor-table-wrap">
        <table className="data-table visitor-table">
          <colgroup>
            <col className="visitor-col-visit" />
            <col className="visitor-col-identity" />
            <col className="visitor-col-cameras" />
            <col className="visitor-col-duration" />
            <col className="visitor-col-actions" />
          </colgroup>
          <thead>
            <tr>
              <th>Visit</th>
              <th>Visitor identity</th>
              <th>Cameras</th>
              <th>Duration</th>
              <th>Actions</th>
            </tr>
          </thead>
          <tbody>
            {data.records.map((visitor) => (
              <tr key={visitor.id}>
                <td data-label="Visit">
                  <div className="visitor-cell-stack">
                    <strong>{visitor.date}</strong>
                    <span>
                      <small>In</small> {visitor.check_in || "—"}
                    </span>
                    <span>
                      <small>Out</small>{" "}
                      {visitor.check_out || (
                        <span className="visitor-onsite">Still on-site</span>
                      )}
                    </span>
                  </div>
                </td>
                <td data-label="Visitor identity">
                  <div className="visitor-cell-stack visitor-identity-cell">
                    <strong className="visitor-name">
                      {visitor.full_name || "Not identified"}
                    </strong>
                    <span className="visitor-national-id-row">
                      <span className="national-id-cell">
                        {revealedNationalIds[visitor.id] ||
                          visitor.national_id_masked ||
                          "No National ID"}
                      </span>
                      {visitor.identity_verified && (
                        <button
                          className="btn-link visitor-id-reveal"
                          type="button"
                          onClick={() => toggleNationalId(visitor.id)}
                          disabled={loadingIdentityId === visitor.id}
                          aria-label={
                            revealedNationalIds[visitor.id]
                              ? "Hide National ID number"
                              : "Show National ID number"
                          }
                        >
                          {revealedNationalIds[visitor.id] ? (
                            <EyeOff size={14} />
                          ) : (
                            <Eye size={14} />
                          )}
                          {loadingIdentityId === visitor.id
                            ? "Loading…"
                            : revealedNationalIds[visitor.id]
                              ? "Hide number"
                              : "Show number"}
                        </button>
                      )}
                    </span>
                    <span
                      className={`status-badge ${
                        visitor.identity_verified
                          ? "status-success"
                          : "status-neutral"
                      }`}
                    >
                      {visitor.identity_verified ? "Verified" : "Pending"}
                    </span>
                  </div>
                </td>
                <td data-label="Cameras">
                  <div className="visitor-cell-stack">
                    <span><small>Entry</small> {visitor.camera_in || "—"}</span>
                    <span><small>Exit</small> {visitor.camera_out || "—"}</span>
                  </div>
                </td>
                <td data-label="Duration">
                  <strong>
                    {visitor.duration_minutes != null
                      ? visitor.duration_seconds != null
                        ? formatDurationSeconds(visitor.duration_seconds)
                        : formatDurationMinutes(visitor.duration_minutes)
                      : "—"}
                  </strong>
                </td>
                <td data-label="Actions">
                  <div className="visitor-row-actions">
                    {visitor.photo_path && (
                      <button
                        className="btn-link"
                        type="button"
                        onClick={() => handleViewPhoto(visitor.id)}
                        disabled={loadingPhotoId === visitor.id}
                      >
                        {loadingPhotoId === visitor.id
                          ? "Loading…"
                          : "View photo"}
                      </button>
                    )}
                    {visitor.national_id_photo_path && (
                      <button
                        className="btn-link"
                        type="button"
                        onClick={() => handleViewId(visitor.id)}
                        disabled={loadingIdPhotoId === visitor.id}
                      >
                        {loadingIdPhotoId === visitor.id
                          ? "Loading…"
                          : "View ID"}
                      </button>
                    )}
                    <button
                      className="btn-secondary visitor-scan-button"
                      type="button"
                      onClick={() => openIdentityScan(visitor)}
                    >
                      <ScanLine size={15} />
                      {visitor.identity_verified ? "Rescan ID" : "Scan ID"}
                    </button>
                  </div>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {data.records.length === 0 && <p>No visitors logged yet.</p>}

      {selectedVisitor && (
        <div className="modal-backdrop" role="presentation">
          <section
            className="modal-card identity-scan-modal"
            role="dialog"
            aria-modal="true"
            aria-labelledby="identity-scan-title"
          >
            <div className="identity-modal-heading">
              <div>
                <h2 id="identity-scan-title">National ID Scan</h2>
                <p>
                  Visitor session #{selectedVisitor.id} · {selectedVisitor.date}
                </p>
              </div>
              <button
                className="icon-button"
                type="button"
                aria-label="Close"
                onClick={closeIdentityScan}
                disabled={scanning || savingIdentity}
              >
                <X size={21} />
              </button>
            </div>

            <label className="identity-file-picker">
              <ScanLine size={22} />
              <span>
                {scanning
                  ? "Scanning National ID..."
                  : "Take a photo or choose an ID image"}
              </span>
              <input
                type="file"
                accept="image/jpeg,image/png"
                capture="environment"
                onChange={handleIdImage}
                disabled={scanning || savingIdentity}
              />
            </label>

            {scanning && (
              <div
                className="identity-scan-progress"
                aria-label="Scanning National ID"
              />
            )}

            {modalError && (
              <div className="alert alert-danger identity-alert" role="alert">
                <AlertTriangle size={18} /> {modalError}
              </div>
            )}

            {scanResult && (
              <>
                <div className="identity-scan-summary">
                  <span>
                    Overall confidence:{" "}
                    <strong>{confidencePercent(scanResult.confidence)}</strong>
                  </span>
                  <span>
                    OCR result:{" "}
                    <strong>
                      {scanResult.national_id_valid ? "Valid" : "Invalid"}
                    </strong>
                  </span>
                  <span
                    className={
                      editedNationalIdValid
                        ? "identity-valid"
                        : "identity-invalid"
                    }
                  >
                    {editedNationalIdValid ? (
                      <CheckCircle2 size={17} />
                    ) : (
                      <AlertTriangle size={17} />
                    )}
                    Current ID: {editedNationalIdValid ? "Valid" : "Invalid"}
                  </span>
                </div>

                {!editedNationalIdValid && (
                  <div className="alert alert-warning identity-alert" role="alert">
                    <AlertTriangle size={18} />
                    OCR could not confirm a valid Egyptian National ID. Correct
                    it before saving.
                  </div>
                )}

                <div className="identity-fields">
                  <label>
                    Name
                    <input
                      name="full_name"
                      value={identity.full_name}
                      onChange={handleIdentityChange}
                      autoComplete="off"
                    />
                    <small>
                      OCR confidence:{" "}
                      {confidencePercent(scanResult.field_confidence?.name)}
                    </small>
                  </label>

                  <label>
                    National ID
                    <input
                      name="national_id"
                      value={identity.national_id}
                      onChange={handleIdentityChange}
                      inputMode="numeric"
                      autoComplete="off"
                      dir="ltr"
                      maxLength={14}
                    />
                    <small>
                      OCR confidence:{" "}
                      {confidencePercent(
                        scanResult.field_confidence?.national_id
                      )}
                    </small>
                  </label>

                  <label>
                    Address
                    <textarea
                      name="address"
                      value={identity.address}
                      onChange={handleIdentityChange}
                      rows={3}
                    />
                    <small>
                      OCR confidence:{" "}
                      {confidencePercent(scanResult.field_confidence?.address)}
                    </small>
                  </label>
                </div>

                <div className="identity-modal-actions">
                  <button
                    className="btn-secondary"
                    type="button"
                    onClick={closeIdentityScan}
                    disabled={savingIdentity}
                  >
                    Cancel
                  </button>
                  <button
                    className="btn-primary"
                    type="button"
                    onClick={confirmIdentity}
                    disabled={
                      savingIdentity ||
                      !editedNationalIdValid ||
                      !identity.full_name.trim()
                    }
                  >
                    <CheckCircle2 size={16} />
                    {savingIdentity ? "Saving..." : "Confirm identity"}
                  </button>
                </div>
              </>
            )}
          </section>
        </div>
      )}
    </div>
  );
}

export default Visitors;

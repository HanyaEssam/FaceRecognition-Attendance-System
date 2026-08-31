import { useEffect, useState } from "react";
import { Download, Eye, Printer, RotateCcw, Search, X } from "lucide-react";
import { getPlateLogImageUrl, getPlateLogs, plateLogsExportUrl } from "../api";

function PlateLogs() {
  const [records, setRecords] = useState([]);
  const [search, setSearch] = useState("");
  const [startDate, setStartDate] = useState("");
  const [endDate, setEndDate] = useState("");
  const [vehicleType, setVehicleType] = useState("");
  const [plateType, setPlateType] = useState("");
  const [selected, setSelected] = useState(null);
  const [error, setError] = useState("");

  const params = () => ({ start_date: startDate || undefined, end_date: endDate || undefined, search: search || undefined, vehicle_type: vehicleType || undefined, plate_type: plateType || undefined });
  const load = async () => {
    try { setError(""); setRecords(await getPlateLogs(params())); }
    catch (requestError) { setError(requestError?.response?.data?.detail || "Could not load plate logs."); }
  };
  const clear = async () => {
    setSearch(""); setStartDate(""); setEndDate(""); setVehicleType(""); setPlateType("");
    try { setRecords(await getPlateLogs()); } catch { setError("Could not load plate logs."); }
  };
  useEffect(() => {
    getPlateLogs()
      .then(setRecords)
      .catch(() => setError("Could not load plate logs."));
  }, []);

  return (
    <section className="plate-page">
      <div className="plate-heading"><div><p className="app-eyebrow">Vehicle access</p><h2>Plates logs</h2><p>Search, filter, export, and review every detected vehicle plate.</p></div></div>
      <div className="plate-log-toolbar">
        <div>
          <div className="filter-row">
            <label>Start <input type="date" value={startDate} onChange={(e) => setStartDate(e.target.value)} /></label>
            <label>End <input type="date" value={endDate} onChange={(e) => setEndDate(e.target.value)} /></label>
            <button className="btn-primary" onClick={load}><Search size={16} /> Search</button>
            <button className="btn-secondary" onClick={clear}><RotateCcw size={16} /> Clear filters</button>
          </div>
          <div className="filter-row"><div className="search-field"><Search size={15} /><input placeholder="Search by car ID or plate" value={search} onChange={(e) => setSearch(e.target.value)} onKeyDown={(e) => e.key === "Enter" && load()} /></div><select value={vehicleType} onChange={(e) => setVehicleType(e.target.value)}><option value="">All vehicle types</option><option value="car">Car</option><option value="motorcycle">Motorcycle</option><option value="unknown">Unknown</option></select><select value={plateType} onChange={(e) => setPlateType(e.target.value)} dir="rtl"><option value=""> All plate types</option><option value="ملاكي">ملاكي</option><option value="جمرك">جمرك</option><option value="أجرة">أجرة</option><option value="نقل">نقل</option><option value="أتوبيس عام">أتوبيس عام</option><option value="شرطة">شرطة</option><option value="تجارية">تجارية</option><option value="هيئة دبلوماسية">هيئة دبلوماسية</option><option value="غير معروف">غير معروف</option></select></div>
        </div>
        <div className="action-row">
          <a className="btn-secondary" href={plateLogsExportUrl("csv", params())}><Download size={16} /> Download CSV</a>
          <a className="btn-secondary" href={plateLogsExportUrl("xlsx", params())}><Download size={16} /> Download XLSX</a>
          <button className="btn-secondary" onClick={() => window.print()}><Printer size={16} /> Print</button>
        </div>
      </div>
      {error && <p className="plate-error">{error}</p>}
      <div className="table-wrap"><table className="data-table"><thead><tr><th>Car ID</th><th>Plate</th><th>Vehicle type</th><th>Plate type</th><th>Confidence</th><th>Date</th><th>Entry time</th><th>View image</th></tr></thead>
        <tbody>{records.map((record) => <tr key={record.car_id}><td>{record.car_id}</td><td><strong className="plate-log-number" dir="rtl">{record.plate || "Text not recognized"}</strong></td><td>{record.vehicle_type === "motorcycle" ? "Motorcycle" : record.vehicle_type === "car" ? "Car" : "Unknown"}</td><td dir="rtl">{record.plate_type || "غير معروف"}</td><td>{Math.round((record.plate_type_confidence || 0) * 100)}%</td><td>{record.date}</td><td>{record.entry_time}</td><td><button className="btn-secondary" onClick={() => setSelected(record)}><Eye size={16} /> View image</button></td></tr>)}</tbody>
      </table></div>
      {!error && records.length === 0 && <p className="empty-state">No detected plates match this filter.</p>}
      {selected && <div className="image-modal" role="dialog" aria-modal="true" aria-label={`Image for plate ${selected.plate}`} onClick={() => setSelected(null)}><div className="image-modal-card" onClick={(e) => e.stopPropagation()}><button className="image-modal-close" onClick={() => setSelected(null)} aria-label="Close"><X /></button><h3 dir="rtl">{selected.plate}</h3><img src={getPlateLogImageUrl(selected.car_id)} alt={`Vehicle with plate ${selected.plate}`} /></div></div>}
    </section>
  );
}

export default PlateLogs;

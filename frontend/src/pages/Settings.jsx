import { Info } from "lucide-react";

function Settings() {
  return (
    <div>
      <p className="hint">
        <Info size={15} />
        Placeholder page — settings cannot be changed from the dashboard yet.
      </p>
      <p>
        Recognition and attendance settings (cooldown, blur threshold, visitor
        matching, timezone, camera options) are environment variables in{" "}
        <code>backend/.env</code>. The project README lists all of them with
        their defaults. Restart the backend after changing them.
      </p>
    </div>
  );
}

export default Settings;

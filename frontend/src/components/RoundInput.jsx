import { useState } from "react";

const SITE_STYLES = {
  A: { active: "bg-red-500 text-white border-red-500", idle: "border-red-500/30 text-red-400 hover:bg-red-500/20" },
  B: { active: "bg-yellow-400 text-gray-900 border-yellow-400", idle: "border-yellow-400/30 text-yellow-400 hover:bg-yellow-400/20" },
  C: { active: "bg-blue-400 text-gray-900 border-blue-400", idle: "border-blue-400/30 text-blue-400 hover:bg-blue-400/20" },
};

export default function RoundInput({ validSites, onConfirm, loading, tLoadout, onLoadoutChange }) {
  const [site, setSite] = useState(null);
  const [outcome, setOutcome] = useState(null);
  const [hadPlant, setHadPlant] = useState(true);

  const canConfirm = site !== null && outcome !== null && !loading;

  function handleConfirm() {
    if (!canConfirm) return;
    onConfirm({ site, outcome, had_plant: hadPlant, first_kill_time_ms: null });
    setSite(null);
    setOutcome(null);
    setHadPlant(true);
  }

  return (
    <div className="bg-gray-800 rounded-xl p-5 border border-gray-700 space-y-4">
      <span className="text-xs text-gray-400 uppercase tracking-widest">This round</span>

      {/* Site selection */}
      <div>
        <p className="text-xs text-gray-500 mb-2">Site executed</p>
        <div className="flex gap-2">
          {validSites.map((s) => (
            <button
              key={s}
              onClick={() => setSite(s)}
              className={`flex-1 py-2.5 rounded-lg border text-sm font-bold transition-all duration-100 ${
                site === s ? SITE_STYLES[s].active : SITE_STYLES[s].idle
              }`}
            >
              {s}
            </button>
          ))}
        </div>
      </div>

      {/* Plant toggle */}
      {site && (
        <div className="flex items-center gap-2">
          <button
            onClick={() => setHadPlant(!hadPlant)}
            className={`text-xs px-2.5 py-1 rounded border transition-all ${
              hadPlant
                ? "bg-green-500/20 border-green-500/40 text-green-400"
                : "bg-gray-700 border-gray-600 text-gray-500"
            }`}
          >
            {hadPlant ? "Planted" : "No plant"}
          </button>
          <span className="text-xs text-gray-600">toggle if they didn't plant</span>
        </div>
      )}

      {/* Outcome selection */}
      <div>
        <p className="text-xs text-gray-500 mb-2">Round result</p>
        <div className="flex gap-2">
          <button
            onClick={() => setOutcome("T")}
            className={`flex-1 py-2.5 rounded-lg border text-sm font-semibold transition-all duration-100 ${
              outcome === "T"
                ? "bg-green-500 text-white border-green-500"
                : "border-green-500/30 text-green-400 hover:bg-green-500/20"
            }`}
          >
            Win
          </button>
          <button
            onClick={() => setOutcome("CT")}
            className={`flex-1 py-2.5 rounded-lg border text-sm font-semibold transition-all duration-100 ${
              outcome === "CT"
                ? "bg-gray-500 text-white border-gray-500"
                : "border-gray-600 text-gray-400 hover:bg-gray-700"
            }`}
          >
            Loss
          </button>
        </div>
      </div>

      {/* Economy input */}
      <div>
        <p className="text-xs text-gray-500 mb-2">T-side total loadout value</p>
        <input
          type="number"
          value={tLoadout}
          onChange={(e) => onLoadoutChange(Number(e.target.value))}
          placeholder="e.g. 22500"
          className="w-full bg-gray-700 border border-gray-600 rounded-lg px-3 py-2 text-sm text-gray-200 focus:outline-none focus:border-gray-400"
        />
        <p className="text-xs text-gray-600 mt-1">
          eco &lt;10k · force 10–20k · full &gt;20k (sum of all 5 players)
        </p>
      </div>

      {/* Confirm */}
      <button
        onClick={handleConfirm}
        disabled={!canConfirm}
        className={`w-full py-3 rounded-lg text-sm font-bold transition-all duration-150 ${
          canConfirm
            ? "bg-red-600 hover:bg-red-500 text-white"
            : "bg-gray-700 text-gray-600 cursor-not-allowed"
        }`}
      >
        {loading ? "Predicting..." : "Confirm Round"}
      </button>
    </div>
  );
}

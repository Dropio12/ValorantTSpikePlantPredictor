const SITE_COLORS = {
  A: "bg-red-500",
  B: "bg-yellow-400",
  C: "bg-blue-400",
};

export default function ProbabilityBars({ prediction, validSites, loading }) {
  if (!prediction) {
    return (
      <div className="bg-gray-800 rounded-xl p-5 border border-gray-700">
        <p className="text-xs text-gray-500 text-center">
          {loading ? "Calculating..." : "Confirm round 3 to see predictions"}
        </p>
      </div>
    );
  }

  const maxSite = validSites.reduce((a, b) => (prediction[a] >= prediction[b] ? a : b));

  return (
    <div className="bg-gray-800 rounded-xl p-5 border border-gray-700 space-y-3">
      <div className="flex items-center justify-between mb-1">
        <span className="text-xs text-gray-400 uppercase tracking-widest">Next site</span>
        {prediction.is_prior && (
          <span className="text-xs text-yellow-500 bg-yellow-500/10 px-2 py-0.5 rounded">prior</span>
        )}
        {loading && (
          <span className="text-xs text-gray-500">updating...</span>
        )}
      </div>

      {validSites.map((site) => {
        const pct = ((prediction[site] ?? 0) * 100).toFixed(1);
        const isMax = site === maxSite;
        return (
          <div key={site} className="flex items-center gap-3">
            <span className={`w-5 text-sm font-bold ${isMax ? "text-white" : "text-gray-400"}`}>
              {site}
            </span>
            <div className="flex-1 h-6 bg-gray-700 rounded overflow-hidden">
              <div
                className={`h-full rounded transition-all duration-300 ease-out ${SITE_COLORS[site]} ${isMax ? "opacity-100" : "opacity-50"}`}
                style={{ width: `${pct}%` }}
              />
            </div>
            <span className={`w-12 text-right text-sm font-mono ${isMax ? "text-white font-bold" : "text-gray-400"}`}>
              {pct}%
            </span>
          </div>
        );
      })}
    </div>
  );
}

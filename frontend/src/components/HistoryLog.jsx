const SITE_COLORS = {
  A: "bg-red-500/20 text-red-400 border-red-500/30",
  B: "bg-yellow-500/20 text-yellow-400 border-yellow-500/30",
  C: "bg-blue-500/20 text-blue-400 border-blue-500/30",
  NONE: "bg-gray-700 text-gray-500 border-gray-600",
};

export default function HistoryLog({ rounds }) {
  const recent = rounds.slice(-3).reverse();

  if (rounds.length === 0) {
    return (
      <div className="text-xs text-gray-600 text-center py-2">No rounds yet</div>
    );
  }

  return (
    <div className="space-y-1.5">
      <span className="text-xs text-gray-500 uppercase tracking-widest">Last rounds</span>
      {recent.map((r, i) => (
        <div key={i} className="flex items-center gap-2">
          <span className="text-xs text-gray-600 w-4">{rounds.length - i}</span>
          <span className={`text-xs font-bold px-2 py-0.5 rounded border ${SITE_COLORS[r.site]}`}>
            {r.site === "NONE" ? "—" : r.site}
          </span>
          <span className={`text-xs font-semibold ${r.outcome === "T" ? "text-green-400" : "text-gray-500"}`}>
            {r.outcome === "T" ? "WIN" : "LOSS"}
          </span>
          {!r.had_plant && r.site !== "NONE" && (
            <span className="text-xs text-gray-600">no plant</span>
          )}
        </div>
      ))}
    </div>
  );
}

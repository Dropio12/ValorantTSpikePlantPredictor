const MAPS = [
  { name: "Ascent",   sites: ["A", "B"] },
  { name: "Bind",     sites: ["A", "B"] },
  { name: "Breeze",   sites: ["A", "B"] },
  { name: "Fracture", sites: ["A", "B"] },
  { name: "Haven",    sites: ["A", "B", "C"] },
  { name: "Icebox",   sites: ["A", "B"] },
  { name: "Lotus",    sites: ["A", "B", "C"] },
  { name: "Pearl",    sites: ["A", "B"] },
  { name: "Split",    sites: ["A", "B"] },
  { name: "Sunset",   sites: ["A", "B"] },
  { name: "Abyss",    sites: ["A", "B", "C"] },
];

export default function MapSelector({ onSelect }) {
  return (
    <div className="min-h-screen flex flex-col items-center justify-center px-4">
      <h1 className="text-3xl font-bold tracking-tight mb-2 text-white">ValoT</h1>
      <p className="text-gray-400 mb-10 text-sm">T-side site predictor · Select a map to start</p>
      <div className="grid grid-cols-3 gap-3 w-full max-w-sm">
        {MAPS.map((m) => (
          <button
            key={m.name}
            onClick={() => onSelect(m.name.toLowerCase(), m.sites)}
            className="bg-gray-800 hover:bg-gray-700 border border-gray-700 hover:border-red-500 rounded-lg py-4 text-sm font-medium text-gray-200 hover:text-white transition-all duration-150"
          >
            {m.name}
            <span className="block text-xs text-gray-500 mt-0.5">{m.sites.join(" / ")}</span>
          </button>
        ))}
      </div>
    </div>
  );
}
